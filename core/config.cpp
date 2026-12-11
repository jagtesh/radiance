/* config.cpp -- the command line. Every pool is budgeted explicitly, with no profiling pass,
 * utilisation fraction or workload inference. The KV-versus-weights trade is workload-dependent
 * and the operator's to make; re-optimising it quietly would make benchmarks irreproducible
 * (spec §6).
 */
#include "rad_core.h"
#include "kld.h"
#include "format/rope_override.h"
#include "sample/host_ref.h"
#include "server/oai.h"
#include "server/http.h"
#include "diag/diag.h"
#include "util/kernel_list.h"
#include "place/planner.h"
#include "gen/stage_spec.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <sys/stat.h>

namespace rad {

struct Flag {
    const char* name;
    const char* arg;     /* null for a boolean */
    const char* help;
};

/* Built from kDraftWindowDefault so the default is stated once. Defined before the table that
 * points at it, which fixes their initialisation order. */
static const std::string g_draft_window_help =
    std::string("fixed | adaptive: how many drafts each sequence carries. fixed drafts\n"
                "                                    --num-speculative-tokens every step; adaptive makes that\n"
                "                                    the ceiling and follows each sequence's acceptance and the\n"
                "                                    measured step cost (a draft head, or prompt lookup alone). Default ") +
    draft_window_name(kDraftWindowDefault);

static const Flag g_flags[] = {
    { "--model",              "PATH",   "the .rad container, a checkpoint served as it stands, or a\n"
                                        "Hugging Face repo id (owner/name), fetched before startup" },
    { "--esrgan-host",        "",       "serve the original 4x-ESRGAN checkpoint on the host (experimental)" },
    { "--config",             "PATH",   "a settings file (radiance.conf: [global], [model:NAME] chosen by\n"
                                        "--served-model-name, and the section its `use =` names); the\n"
                                        "command line wins over it. Default radiance.conf two directories\n"
                                        "above the executable, when it exists" },
    { "--no-config",          "",       "read no settings file" },
    { "--log-level",          "LEVEL",  "error | warn | info | debug | trace (default info, or RADIANCE_LOG);\n"
                                        "-v and -vv are debug and trace" },
    { "--print-config",       "",       "print every option, the value in force and where it came from\n"
                                        "(default, settings file section, environment, command line), and\n"
                                        "exit without loading anything" },
    { "--download-dir",       "DIR",    "where a repo id is fetched to; default\n"
                                        "$XDG_CACHE_HOME/radiance/hf, else ~/.cache/radiance/hf" },
    { "--model-revision",     "REV",    "the hub revision -- a branch, tag, full commit sha or refs/pr/N --\n"
                                        "a repo id is fetched at; default the repo's moving main branch" },
    { "--radiance-home",      "DIRS",   "where kernels/, architectures/ and quantizers/ live; several\n"
                                        "homes separated by ':' are searched in order, the first winning" },
    { "--kernels",            "LIST",   "the kernel libraries to use, separated by ',' or ':', first wins; unnamed ones are not loaded. Default: every library found" },

    { "--tp",                 "N",      "tensor-parallel ranks" },
    { "--tp-wire",            "MODE",   "cross-rank all-reduce payload: exact (default) or wht6, a\n"
                                        "lossy wire: rotated 6-bit at 2 ranks, tiered int8 at 3\n"
                                        "and 4, none at 8" },
    { "--tp-wire-min-kb",     "N",      "smallest all-reduce, in KiB, the lossy wire is used for" },
    { "--tp-attn-split",      "MODE",   "heads (default) | rows -- how a prefill-sized step's\n"
                                        "attention splits over the ranks: rows gives each rank all\n"
                                        "heads of its rows, a faster prefill for the projections at\n"
                                        "full width on every card; not bit-identical to heads" },
    { "--weight-prefetch",    "MODE",   "on (default) | off -- read a GEMM's weight into the cache\n"
                                        "beside the collective before it; off for an engine that\n"
                                        "shares its cards with another server" },
    { "--chain-launches",     "MODE",   "auto (default) | on | off -- chained launches on the AQL\n"
                                        "backend (a dependent kernel waits in its prologue): auto\n"
                                        "where the model's plugin measured a gain with its\n"
                                        "speculative drafter, on for any model. Same bytes" },
    { "--p2p",               "MODE",   "how the collectives reach the other cards: auto (default)\n"
                                        "asks the driver, on requires peer access and stops without\n"
                                        "it, off exchanges through pinned host memory" },
    { "--max-num-batched-tokens", "N",  "the largest token count one step may carry" },
    { "--busy-prefill-chunk", "MODE",   "a prefill chunk's share of a step that has other work: auto\n"
                                        "(default) leaves decode rows and new requests their room,\n"
                                        "off takes the whole step, N holds the chunk to N tokens" },
    { "--prefill-interleave", "N",      "decode-only steps after each prefill chunk while other\n"
                                        "sequences decode, at most 64; auto fits them in a quarter\n"
                                        "of the chunk step's time, auto:SHARE in SHARE of it (0-4];\n"
                                        "0 lets every step carry a chunk; served default auto:1\n"
                                        "(0 under --deterministic, KL mode, generators)" },
    { "--preempt-wait-ms",    "N",      "how long a preempted prefill may wait for the whole-\n"
                                        "recompute gate before reclaiming cache blocks and\n"
                                        "preempting the lowest-priority running request; 0\n"
                                        "(default 5000) falls back on the next step" },
    { "--max-num-seqs",       "N",      "the largest number of sequences one step may carry" },
    { "--critic-concurrency", "N",      "additional reserved critic slots; 0 disables the lane (default)" },
    { "--critic-queue-depth", "N",      "critic requests admitted including running requests (default 8)" },
    { "--max-model-len",      "N",      "context bound; 0 takes the model's training context" },
    { "--rope-scaling",       "SPEC",   "yarn:FACTOR[:ORIG]: static YaRN over the container's own rotary\n"
                                        "keys, no reconvert (docs/YARN.md); none: off" },

    { "--vram-reserve-mib",   "N",      "VRAM this engine leaves unclaimed on every card when it sizes\n"
                                        "itself (default 96). radiance manager writes its [manager]\n"
                                        "mem-vram-reserve-mib here for every worker it starts" },
    { "--kv-cache-dtype",     "T",      "bf16 | fp8 | fp8_v4 | k6_v4 -- fp8 halves what a token of\n"
                                        "context costs; fp8_v4 keeps V in 4 bits (0.78 of fp8), k6_v4\n"
                                        "also K in 6 (0.69); both Qwen3.8-27B and -Flash-Next" },
    { "--state-cache-dtype",  "T",      "f32 (default) | f16 -- the recurrent state cache (delta net):\n"
                                        "f16 halves the state pool, its checkpoints and its traffic,\n"
                                        "and is lossy; the qwen35 plugins serve it" },
    { "--attn-prefill-fp8",   "MODE",   "off (default) | qk | pv | both -- the prefill attention's\n"
                                        "Q.K^T, P.V or both as e4m3 WMMA over an fp8, fp8_v4 or\n"
                                        "k6_v4 cache: faster at long context, and lossy" },
    { "--kv-resident",        "N",      "stream the sparse attention group's KV from host memory,\n"
    "                                    keeping N tokens of it in a VRAM ring (0, the default, is\n"
    "                                    off). Raised to 32768 and to what one decode step selects;\n"
    "                                    a ring that covers the context (sequences x\n"
    "                                    --max-model-len) streams nothing" },
    { "--host-pool-mib",      "N",      "pinned host tier" },
    { "--embedding-placement", "WHERE", "ram (default) | vram: where the token embedding lives. ram\n"
    "                                    pins it in host memory beside --host-pool-mib, read over the\n"
    "                                    link in place; by default a model whose output head reads the\n"
    "                                    table, or a host without the memory, keeps it on the card" },
    { "--vision-tower-placement", "WHERE", "vram (default) | ram: where the encoder towers live (the\n"
    "                                    vision tower; the audio encoder too). ram pins them in host\n"
    "                                    memory beside --host-pool-mib, read over the link once an\n"
    "                                    image, and gives their VRAM to the KV cache" },
    { "--ngram-placement",    "WHERE",  "disk (default) | auto | vram | ram: where an n-gram\n"
    "                                    embedding table lives (Qwen3.8-Flash-Next: 47.7 GiB).\n"
    "                                    disk reads its rows from the container on the host;\n"
    "                                    vram puts all of it on every card; ram copies it into\n"
    "                                    host memory at load, pinned for the cards to read\n"
    "                                    (locked, where only a host kernel reads it); auto takes\n"
    "                                    the first of vram, ram, disk that holds it. ram=DIR makes\n"
    "                                    the pinned copy a file in DIR (a tmpfs) mapped shared, so\n"
    "                                    two engines on separate cards hold one table: the\n"
    "                                    first fills it, the last to exit deletes it" },
    { "--layout-cache",       "WHERE",  "disk (default) | disk=DIR | ram | ram=DIR | off: keep the\n"
    "                                    weights the loader rearranges for their kernels, in their\n"
    "                                    stored form, so a later load of the same container uploads\n"
    "                                    them instead of rearranging them again. disk is\n"
    "                                    $RADIANCE_HOME/cache/layout and outlives a reboot; it\n"
    "                                    deletes its least recently used files rather than leave\n"
    "                                    the filesystem under 4 GiB free. ram is a tmpfs\n"
    "                                    (/dev/shm/radiance-layout-cache): faster to load from, at\n"
    "                                    the cost of host memory, and gone at a reboot" },
    { "--layout-cache-max-gib", "N",    "delete least recently used cache files to keep the\n"
    "                                    directory under N GiB; a model over N is not cached. 0: no\n"
    "                                    cap. Default: none for disk, a quarter of host memory for\n"
    "                                    ram" },
    { "--weights-disk-tier",  nullptr,  "read weights that fit neither VRAM nor the host pool from the\n"
    "                                    container, or a checkpoint's safetensors shards, on disk\n"
    "                                    (O_DIRECT) -- the file tier, units on Tier::SSD; read a layer\n"
    "                                    at a time, so a step is paced by the drive" },
    { "--prefix-cache-ttl",   "S",      "seconds a cached conversation no request uses is kept, in VRAM\n"
    "                                    or host memory (default 3600). 0 keeps it until the memory\n"
    "                                    is wanted" },

    { "--lora",               "ADAPTER", "NAME=PATH: serve a LoRA adapter beside the base model\n"
    "                                    (repeatable). A text model takes a PEFT directory and\n"
    "                                    serves it as model NAME; an image or video generator takes\n"
    "                                    a .safetensors file (kohya, ComfyUI, PEFT, LyCORIS) that\n"
    "                                    a request names in `loras`. The base stays as it is"},
    { "--lora-dir",           "DIR",    "image and video generators: a request may name any\n"
    "                                    NAME.safetensors under DIR in `loras`, opened when first\n"
    "                                    asked for"},
    { "--lora-conf",          "PATH",   "image generators: lora.conf, the LoRAs a request may name\n"
    "                                    ([lora:NAME] file = ...) and this model's named stacks\n"
    "                                    ([MODEL:PROFILE], picked with lora_profile); re-read when\n"
    "                                    it changes"},
    { "--lora-conf-model",    "NAME",   "the model whose lora.conf sections ([NAME], [NAME:PROFILE])\n"
    "                                    this one serves, as a second container of a model does\n"
    "                                    (its high-quality variant); default: the served model name"},
    { "--lora-conf-errors",   "WHAT",   "exit (default) | keep -- when an edited lora.conf cannot be\n"
    "                                    served (a LoRA's file is missing, a line does not parse):\n"
    "                                    exit stops the engine, and its next start reports the error;\n"
    "                                    keep warns and serves the last good set until it is fixed" },
    { "--max-loras",          "N",      "adapter slots resident at once (default: the number of\n"
    "                                    --lora, 2 with --lora-dir alone). A text model's slot holds\n"
    "                                    one adapter, a generator's one request's combination"},
    { "--max-lora-rank",      "R",      "the rank each slot is sized for (default 16 for a text\n"
    "                                    model, 64 for a generator); a text model's larger adapter is\n"
    "                                    refused, a generator's larger combination truncated"},
    { "--lora-fast",          "MODE",   "on (default) | off -- a generator's adapters take the\n"
    "                                    model-tuned fast paths where one fits (today Krea2's:\n"
    "                                    krea2_lora_gemm, LoRA through the tuned fp8/bf16 GEMMs, and\n"
    "                                    krea2_lokr_mx, LoKr through the MXFP4 GEMM). Not libref's\n"
    "                                    exact answer: compare\n"
    "                                    a whole stack against the reference with off" },
    { "--resize-fma",         "MODE",   "on (default) | off -- the float image resize (ATen's\n"
    "                                    antialiased bicubic: edit reference images, the vision\n"
    "                                    preprocessor) fuses each tap's multiply and add and the\n"
    "                                    weights' polynomial, rounding once instead of twice. off\n"
    "                                    reproduces ATen's bits (the\n"
    "                                    golden tests' reference pixels)" },
    { "--lora-target-modules", "LIST",  "comma-separated HF module leaf names adapters may\n"
    "                                    target (q_proj,k_proj,...). Default: what the --lora\n"
    "                                    adapters target. Needed with --max-loras and no --lora"},

    { "--placement",          "MODE",   "all_vram | layer_offload | expert_tiered | auto" },
    { "--control-vector",     "MODE",   "off | on | disabled: load the control-vector file found\n"
    "                                    for this model and start requests off (off) or on (on).\n"
    "                                    disabled -- the default, also with no flag at all -- loads\n"
    "                                    nothing: no projection op is declared, and a request that\n"
    "                                    asks for the vector is refused" },
    { "--deterministic",      nullptr,  "pin placement to the plan the loader made, so the resident\n"
    "                                    set cannot change under the heat engine. The sampler is\n"
    "                                    already order-independent and needs no pinning; note that\n"
    "                                    this does NOT make the engine bit-reproducible across\n"
    "                                    batch positions -- see spec §19" },
    { "--checkpoint-interval","N",      "linear-attention state checkpoint interval, in tokens" },
    { "--prefill-span",       "N",      "checkpoint intervals one step may carry of a prefill alone\n"
    "                                    in its step, from the prompt's second interval on (default\n"
    "                                    1); needs --max-num-batched-tokens of N intervals. Every\n"
    "                                    other step is planned at the budget less the extra\n"
    "                                    intervals, and the checkpoints inside a span are not\n"
    "                                    written" },
    /* A total, not per sequence: the snapshot store is one pool of N slots
     * (KVManager::set_checkpoint_store). */
    { "--checkpoint-slots",   "N",      "linear-state or sliding-window snapshots the server holds in\n"
    "                                    total, in pinned host memory. Default `auto`: what\n"
    "                                    --checkpoint-policy keeps for a --max-model-len session, plus\n"
    "                                    one, for each of --max-num-seqs, within an eighth of host\n"
    "                                    memory. N fixes the total; 0 keeps none" },
    { "--no-prefix-cache",    nullptr,  "disable prefix caching" },
    { "--prefix-resume",      "MODE",   "where a prefix hit resumes: exact (default) only where\n"
    "                                    an idle server's cold prefill of the prompt starts a\n"
    "                                    chunk, so the hit answers bit-identically to a cold run;\n"
    "                                    nearest at the deepest snapshot, up to a chunk less to\n"
    "                                    re-prefill" },
    { "--checkpoint-policy",  "NAME",   "which snapshots a session retains: geometric-backoff "
                                        "(default), tip-only, keep-all" },
    { "--checkpoint-turn-ring", "N",    "turn snapshots a conversation keeps (default 3; 0: none). Every prompt\n"
    "                                    takes a linear-state snapshot at its tail, a block short of its\n"
    "                                    end, so the conversation's next turn resumes there even when the\n"
    "                                    conversation is shorter than --checkpoint-interval; the newest N\n"
    "                                    stay, the newest replacing the oldest, beside what\n"
    "                                    --checkpoint-policy keeps. Under --prefix-resume exact a repeat of\n"
    "                                    a prompt still answers bit-identically, but a later turn resumed\n"
    "                                    from a turn snapshot is cut from there, not on the cold run's grid" },

    { "--num-speculative-tokens", "N",  "speculative window; 0 disables. Default `auto`: the drafter's\n"
    "                                    own operating point, which the plugin states. A container\n"
    "                                    with no draft head is unaffected -- auto resolves to 0." },
    { "--spec-ngram",         "K",      "speculate by prompt lookup alone: up to K drafts a step\n"
    "                                    copied from what followed the latest earlier occurrence of\n"
    "                                    the sequence's last n tokens (no weights, no draft pass).\n"
    "                                    Sets the window to K; a draft head the container carries is\n"
    "                                    not loaded. A proposal is verified only when its record\n"
    "                                    says it pays at the measured step cost. 0 (default) off" },
    { "--spec-ngram-min",     "N",      "shortest pattern prompt lookup matches (default 2)" },
    { "--spec-ngram-max",     "N",      "longest pattern prompt lookup matches, tried first\n"
                                        "(default 4, at most 15)" },
    { "--draft-window",       "MODE",   g_draft_window_help.c_str() },
    { "--draft-ngram-first",  "MODE",   "CPU prompt lookup before the block drafter (chain or tree): on | off (default);\n"
                                         "                                    serializes commit, lookup and drafting; experimental" },
    { "--draft-ngram-max",    "N",      "CPU-first draft capacity (3..63); 0 follows neural depth.\n"
                                         "                                    Target history grows; the neural query length stays unchanged" },
    { "--draft-short-from",   "N",      "a block drafter that also serves a shorter block runs it\n"
                                        "from N decoding sequences on (0 never): the long block pays\n"
                                        "at one sequence, the short one at many. auto (the default):\n"
                                        "never for a chain, from 2 for a tree drafter" },
    { "--draft-coupling",     "MODE",   "off (default) | on -- a linear MTP drafter or DFlash2's walk\n"
    "                                    samples each proposal from its own shortlist and the sampler\n"
    "                                    couples the target's draw to it: more accepted drafts on sampled\n"
    "                                    requests, the same output law, other tokens than off for a fixed\n"
    "                                    seed" },
    { "--draft-leniency",     "L",      "1 (default, exact) .. 1e6 -- with --draft-coupling on, a sampled\n"
    "                                    request keeps a draft with probability min(1, L*P/Q). Above 1 more\n"
    "                                    drafts are accepted and the output is no longer an exact sample;\n"
    "                                    tokens outside the request's top_k/top_p are still never emitted" },
    { "--draft-tree",         "MODE",   "auto (default) | on | off -- verify a block drafter's proposals\n"
    "                                    as a tree: auto where the model's plugin measured a gain, on\n"
    "                                    wherever it can grow one. Exact either way; not with\n"
    "                                    --draft-coupling on" },
    { "--draft-tree-floor",   "P",      "0 (default, off) .. below 1 -- a tree drafter proposes, past its\n"
    "                                    first node, only nodes whose path probability under its own\n"
    "                                    softmax is at least P: an unsure step verifies fewer rows.\n"
    "                                    Needs --draft-ngram-first on; Inkling's DSpark tree only" },
    { "--draft-tree-temp",    "T",      "temperature of a DFlash2 tree's edge softmax, which orders its\n"
    "                                    growth (default: the drafter's own, 1.0 for Qwen and Inkling,\n"
    "                                    1.25 for Gemma 4); up to 10. Exact either way" },
    { "--loop-guard",         "MODE",   "off | escape | end_thinking (default) -- when a reply repeats\n"
    "                                    itself: escape samples the next stretch exactly under DRY;\n"
    "                                    end_thinking closes a reasoning block instead (escape outside one)" },
    { "--draft-q-temp",       "T",      "temperature of the coupled walk's proposal law (default: the\n"
    "                                    plugin's own, 0.6 for DFlash2); lower suits a high leniency" },
    { "--draft-model",        "PATH",   "NOT IMPLEMENTED -- merge the drafter at convert time" },

    { "--host",               "ADDR",   "listen address" },
    { "--port",               "N",      "listen port" },
    { "--api-key",            "KEY",    "require `Authorization: Bearer KEY` or `X-Api-Key: KEY` on every request but /health,\n"
    "                                    /v1/health, /ping and the dashboard page" },
    { "--api-key-env",        "NAME",   "read the API key from the named environment variable; keeps it off the\n"
    "                                    command line, where every process on the machine can read it" },
    { "--model-meta",         "KEY=VALUE", "replace or add one metadata value of the container, so one\n"
    "                                    weights file serves variants that differ only in metadata; `name`\n"
    "                                    is the model's name; repeatable" },
    { "--allow-host",         "NAME",   "a Host name the keyless loopback-only routes (/diagnostics,\n"
    "                                    /admin/control-vector, the LoRA and session admin) accept besides\n"
    "                                    localhost; repeatable" },
    { "--trusted-proxy",      "CIDR",   "a network whose sockets may name the client behind them via\n"
    "                                    X-Forwarded-For, for the log; vouching changes attribution,\n"
    "                                    never access; repeatable" },
    { "--disabled-model-reason", "TEXT", "serve explicit model_disabled API errors without loading a model; requires --served-model-name" },
    { "--served-model-name",  "NAME",   "the model id /v1/models lists and responses carry; default the container's name" },
    { "--mm-max-patches",     "N",      "patches one encoder pass carries, and so the largest image (a patch is 16x16\n"
                                        "pixels). Default `auto`: 16384 when the container carries a vision tower. 0\n"
                                        "serves text only and keeps the tower off the card" },
    { "--image-gen-max-pixels", "N",    "an image generator's largest image, in pixels (1048576: 1024 x 1024).\n"
      "                              Default: the model's. Its per-image buffers, and the activation\n"
      "                              arena with them, are sized for it; larger requests are refused" },
    { "--image-gen-max-refs", "N",      "the reference pictures an image generator takes a request. Default: the\n"
      "                              model's; its conditioning buffers are sized for them" },
    { "--image-decode", "WHERE",        "remote | local: where an image model with external auxiliaries runs its\n"
      "                              VAE. remote (default) is --image-vae-url's service; local is\n"
      "                              this engine, with the VAE the container carries\n"
      "                              (scripts/add-vae-decoder.py): Krea and Kroma text to image, Qwen Image\n"
      "                              generation and, with its encoder, reference pictures" },
    { "--image-gen-stages", "SPEC",     "staged resolution for large images: SCALE:PERCENT[,...] opens on a canvas\n"
      "                              of SCALE times each side for PERCENT of the steps, then the full size\n"
      "                              (0.25:62 on 8 steps: five at a quarter side, three full). Krea text to\n"
      "                              image; a request's `stages` overrides it. Default: none" },
    { "--image-gen-stages-min-pixels", "N", "the smallest image --image-gen-stages applies to, in pixels\n"
      "                              (default 4194304: 2048 x 2048)" },
    { "--image-encoder-url", "URL",     "an image model's text encoder service, http://HOST:PORT/PATH. Giving it\n"
      "                              makes the model use external auxiliaries (with --image-vae-url and\n"
      "                              --image-vae-sha256); there is no local fallback" },
    { "--image-vae-url", "URL",         "the VAE service of a model with external auxiliaries, http://HOST:PORT/PATH" },
    { "--image-vae-sha256", "HEX",      "the SHA256 that VAE service must report for its weights (lowercase)" },
    { "--lora-profile", "NAME",         "image generators: the lora.conf stack a request that names none gets" },
    { "--image-edit-lora", "NAME",      "the identity edit: the LoRA it always applies; NAME:STRENGTH sets its\n"
      "                              strength, 1 when left out" },
    { "--image-edit-lora-profile", "NAME", "the identity edit: the lora.conf stack it serves by default" },
    { "--image-edit-reference", "WHERE", "aligned | beside: where the identity edit puts the reference picture\n"
      "                              (default aligned)" },
    { "--generation-config",  "PATH",   "a generation_config.json whose sampler settings become the default\n"
    "                                    for requests that send none. Without it a <model>.generation.json\n"
    "                                    beside the container is used, then the container's own\n"
    "                                    `generation.*` metadata, then the built-in defaults" },
    { "--override-chat-template", "PATH", "a Jinja chat template file, used in place of the one the container carries" },
    { "--temp",               "F",      "default temperature for requests that do not set one" },
    { "--top-k",              "N",      "default top_k for requests that do not set one; 0 is the 1024 most\n"
    "                                    likely tokens, the sampler's candidate width" },
    { "--top-p",              "F",      "default top_p for requests that do not set one" },
    { "--min-p",              "F",      "default min_p (0 = off) for requests that do not set one.\n"
    "                                    These four override whatever the container or its generation\n"
    "                                    config asked for; unset, they are resolved from it" },
    { "--reasoning-effort",   "S",      "default `reasoning_effort` for chat requests that do not set one.\n"
    "                                    The value goes to the model's chat template verbatim, so the legal\n"
    "                                    set is the template's: Qwen3.8 takes xhigh|medium|low and defaults\n"
    "                                    to xhigh, which on a short task can spend the whole token budget\n"
    "                                    inside <think> and answer nothing. \"none\" turns thinking off" },
    { "--reasoning-effort-map", "MAP",  "FROM=TO[,FROM=TO...]: a `reasoning_effort` a request sends, replaced before\n"
    "                                    the chat template sees it -- high=xhigh lets a client that always sends\n"
    "                                    OpenAI's top level reach Qwen3.8's. TO is checked against the template at\n"
    "                                    startup; none and minimal turn thinking off. Repeatable" },
    { "--thinking-token-budget", "N",   "default `thinking_token_budget` for chat requests that do not set one: at\n"
    "                                    N reasoning tokens the reasoning block is closed and the answer follows,\n"
    "                                    so a client's max_tokens is not spent on reasoning alone. Unset is no\n"
    "                                    limit. Needs a reasoning block that ends in one token, as </think> is" },
    { "--admission-policy", "MODE", "fair (default, alias wait) | reject: park requests while admission or GPU capacity\n"
    "                                    is temporarily unavailable, or return the legacy 429" },
    { "--thinking-wrapup", "MODE", "on | off (default): remind long reasoning once to wrap up, then\n"
    "                                    end the reasoning block if it is still open" },
    { "--thinking-wrapup-start", "N", "reasoning tokens before the reminder (default 8000)" },
    { "--thinking-wrapup-interval", "N", "reasoning tokens from the reminder to the forced end of reasoning (default 1000)" },
    { "--typical-p",          "F",      "default typical_p, (0, 1]. This flag and the eleven below set the default\n"
    "                                    for requests that do not name the field; a request that names it wins" },
    { "--presence-penalty",   "F",      "default presence_penalty, [-2, 2]" },
    { "--frequency-penalty",  "F",      "default frequency_penalty, [-2, 2]" },
    { "--repetition-penalty", "F",      "default repetition_penalty, > 0" },
    { "--repeat-last-n",      "N",      "default repeat_last_n, the tokens those penalties look back over; -1 is all" },
    { "--dry-multiplier",     "F",      "default dry_multiplier; 0 is DRY off" },
    { "--dry-base",           "F",      "default dry_base, >= 1" },
    { "--dry-allowed-length", "N",      "default dry_allowed_length, >= 1" },
    { "--dry-penalty-last-n", "N",      "default dry_penalty_last_n; -1 is the whole context" },
    { "--dry-sequence-breakers", "JSON", "default dry_sequence_breakers, a JSON array of at most 16 strings" },
    { "--xtc-probability",    "F",      "default xtc_probability, [0, 1]" },
    { "--xtc-threshold",      "F",      "default xtc_threshold, [0, 1]" },
    { "--default-max-tokens", "N",      "max_tokens for requests that do not set one: N, or `auto` (default),\n"
    "                                    whatever the context leaves after the prompt" },
    { "--max-tokens-cap",     "N",      "the most any request may generate. A larger max_tokens is cut to it rather\n"
    "                                    than refused, and the reply ends with finish_reason \"length\". 0 is none\n"
    "                                    (default)" },
    { "--max-n",              "N",      "the largest `n` a request may ask for (default: the larger of 8 and\n"
    "                                    --max-num-seqs)" },
    { "--max-queued-requests", "N",     "requests admitted and unfinished at once, past which the answer is 429\n"
    "                                    (default 8 x --max-num-seqs)" },
    { "--max-waiting-requests", "N",    "requests that may wait, in arrival order, for an admission place once\n"
    "                                    --max-queued-requests are admitted; past it the answer is 429 with\n"
    "                                    Retry-After. 0..48: each waiter holds one of the HTTP pool's spare\n"
    "                                    workers (default 32)" },
    { "--max-stop-strings",   "N",      "stop strings one request may send (default 64)" },
    { "--max-stop-bytes",     "N",      "bytes in one stop string (default 4096)" },
    { "--tool-strict-level", "LEVEL", "off | function (default) | parameter: tool-call grammar policy;\n"
    "                                    parameter enforces supported argument schemas; function.strict=true\n"
    "                                    requests schema enforcement for one tool at any level" },
    { "--chat-template-kwargs", "JSON", "variables handed to the chat template on every chat request: a JSON object,\n"
    "                                    or @FILE to read one. Repeatable, a later key replacing an earlier one.\n"
    "                                    A key the request's own chat_template_kwargs names is the request's, and a\n"
    "                                    request that says anything about thinking replaces enable_thinking and\n"
    "                                    reasoning_effort here" },
    { "--reasoning-format",   "MODE",   "auto (default): a reasoning block comes back as reasoning_content.\n"
    "                                    none: it stays inline in content" },

    { "--http-threads",       "N",      "HTTP workers kept while idle (default: one per core, at least 4)" },
    { "--read-timeout",       "S",      "seconds a client may go silent while sending a request (default 30)" },
    { "--write-timeout",      "S",      "seconds one write to a client may block (default 600)" },
    { "--keep-alive-timeout", "S",      "seconds an idle connection is held open between requests (default 5)" },
    { "--max-body-mib",       "N",      "the largest request body; images and video arrive base64 inside it\n"
    "                                    (default 512)" },
    { "--retry-after",        "S",      "the Retry-After a 429 carries, in seconds (default 1)" },
    { "--no-cors",            nullptr,  "send no CORS headers, so a page on another origin cannot read the API" },

    { "--image-min-pixels",   "N",      "an image is resized to at least N pixels (default: the container's)" },
    { "--image-max-pixels",   "N",      "and to at most N; one encoder pass (--mm-max-patches) still bounds it" },
    { "--video-min-pixels",   "N",      "a video's sampled frames together resize to at least N pixels" },
    { "--video-max-pixels",   "N",      "and to at most N" },
    { "--video-fps",          "F",      "frames sampled per second of video" },
    { "--video-min-frames",   "N",      "the fewest frames sampled from a video" },
    { "--video-max-frames",   "N",      "the most frames sampled from a video" },
    { "--video-max-frame-tokens", "N",  "the most prompt tokens one video frame may become; 0 is no cap (a token\n"
    "                                    budget processor -- Gemma 4's -- takes 70, 140, 280, 560 or 1120)" },
    { "--image-tokens",       "N",      "a token-budget processor's image budget (Gemma 4: 70, 140, 280, 560, 1120,\n"
    "                                    which a request's `image_tokens` overrides; GLM-5.3: the most tokens an\n"
    "                                    image becomes, at most --mm-max-patches / 4; default the container's)" },
    { "--max-source-pixels",  "N",      "the largest image or video frame the decoder accepts, before any resize\n"
    "                                    (default 67108864). The media flags above default to what the container\n"
    "                                    states, and do nothing for a model that takes no media" },

    { "--kld-record",         "DIR",    "instead of serving, run --kld-corpus through prefill and write this\n"
    "                                    model's log-probabilities at every scored position to DIR: the\n"
    "                                    reference a quantised model is measured against" },
    { "--kld-ref",            "DIR",    "instead of serving, score this model against the reference in DIR:\n"
    "                                    mean, median, 99/99.9/99.99th percentile KL divergence and top-1\n"
    "                                    agreement, over the positions and tokens DIR was recorded at" },
    { "--kld-corpus",         "FILE",   "JSONL, one {\"prompt\", \"score_from\"?, \"source\"?} a line; --kld-record only" },
    { "--calib-corpus",       "FILE",   "instead of serving, run a JSONL corpus ({\"prompt\"} a line) through\n"
    "                                    prefill once, every token, and record the calibration statistics\n"
    "                                    the model keeps (each linear's input Gram, GPTQ's Hessian)" },
    { "--calib-dir",          "DIR",    "where --calib-corpus writes the statistics; beside --kld-record, the\n"
    "                                    reference's run records them over the KL corpus too" },
    { "--calib-layers",       "RANGE",  "LO:HI, record layers LO..HI-1 only (default every layer), for a model\n"
    "                                    whose statistics do not fit in memory in one run" },
    { "--kld-top",            "N",      "--kld-record keeps each position's N most likely tokens exactly and the\n"
    "                                    mass of the rest, not the whole vocabulary (a corpus too large for\n"
    "                                    full rows); 0 (default) keeps the whole vocabulary" },
    { "--kld-out",            "FILE",   "the --kld-ref report as JSON, and every position's numbers in FILE.rows" },
    { "--kld-lora",           "NAME",   "run --kld-record / --kld-ref through the --lora adapter NAME" },
    { "--kld-lora-sources",   "PREFIX", "--kld-lora only for documents whose source starts with PREFIX; the\n"
    "                                    rest run as the base, in the same steps (a mixed batch)" },

    { "--debug-graph",        nullptr,  "print the entire declared graph and exit-quality detail" },
    { "--debug-selection",    nullptr,  "print the selection table" },
    { "--debug-placement",    nullptr,  "print the placement plan" },
    { "--debug-draft-oracle", "FILE",   "a verify-path test, not a drafter: with --spec-ngram, prompt\n"
    "                                    lookup proposes from the token ids in FILE (a plain greedy\n"
    "                                    run's continuation of the one prompt the test sends), 30% of\n"
    "                                    the drafts corrupted; the text must stay the plain run's" },
    { "--debug-accept-reference-kernels", nullptr,
      "serve even when ops resolve only to a reference library. NOT a production configuration: the reference\n"
      "                              implementation is an oracle and a last resort, and falling back\n"
      "                              to it is orders of magnitude of speed with nothing to say so." },
    { "--proceed-with-incompatible-configuration", nullptr,
      "start on a machine configuration radiance refuses (amdgpu CWSR off where cards serve).\n"
      "                              UNSUPPORTED: all guarantees are off, and the log and the startup\n"
      "                              report say so." },
    { "--profile-ops",        nullptr,  "per-op device timing (see the caveat it prints)" },
    { "--expert-stats",       "FILE",   "count the routed experts every layer selects, apart for prefill, decode,\n"
    "                                    mixed steps and draft-head passes, and write the counts to FILE as\n"
    "                                    JSON every 30 s and at shutdown. From the routing histograms the core\n"
    "                                    already copies back: no device work, no synchronisation" },
    { "--expert-profile",     "FILE",   "rank the expert plane by this radiance-expert-stats JSON's `decode`\n"
    "                                    counts instead of the container's activation profile, which is\n"
    "                                    prefill-heavy: decode-hot experts differ. The planner keeps the\n"
    "                                    hottest resident; --expert-pin-top makes a chosen slice unmovable" },
    { "--expert-pin-top",     "F",      "pin the hottest fraction F of the routed experts (0 < F <= 1) by\n"
    "                                    --expert-profile's share: heat never demotes them, so the decode-hot\n"
    "                                    set stays resident while the rest streams. 0 is off" },
    { "--draft-expert-placement", "PLACEMENT", "where a draft head's (MTP/DSpark) routed experts live.\n"
    "                                    `host` pins them in the host pool before any strategy runs, read in\n"
    "                                    place like a pooled expert: the drafter's experts fit beside a trunk\n"
    "                                    that already fills the card, instead of the strategy having to make\n"
    "                                    room on the card. `auto` (the default) leaves them to the strategy" },
    /* The memory pressure manager (docs/MEMORY_PRESSURE.md §9): every tunable it uses. */
    { "--mem-calib", "PATH", "the calibration file Stage 0 measured: bandwidths and latencies of this machine\n"
    "                                    (default runtime/mem/calib.json, kept off tmpfs so it survives a reboot)" },
    { "--mem-device", "DIR", "the card's sysfs directory the manager measures (default: the first card)" },
    { "--mem-host-reserve-mib", "MIB", "host RAM the manager never pins or fills (default 4096)" },
    { "--mem-spill-dir", "DIR", "the disk tier for parked KV and snapshots; must not be tmpfs (default runtime/mem-spill)" },
    { "--mem-disk-reserve-gib", "GIB", "free space the spill directory keeps; below it spills are refused (default 4)" },
    { "--mem-claim-timeout", "S", "seconds a request waits for memory before it is refused with 503 (default 120)" },
    { "--mem-kv-shadow", "MODE", "pressure (default) | always: when idle KV gets a host copy ahead of a park" },
    { "--mem-slack-idle-ms", "MS", "free KV chunks stay committed this long at LOW pressure or higher (default 30000)" },
    { "--mem-store-idle-ms", "MS", "a fully free host-store segment stays pinned this long (default 5000)" },
    { "--mem-host-segment-mib", "MIB", "the host store pins memory in segments of this size (default 64)" },
    { "--mem-claim-retry-ms", "MS", "how long this engine waits before it asks again for a claim the manager refused (default 250)" },
    { "--mem-host-claim-reply-ms", "MS", "maximum wait for each pinned host allocation claim reply (default 3000)" },
    { "--mem-host-store-reply-ms", "MS", "maximum wait for a manager host-store chunk reply (default 1000)" },
    { "--mem-kv-park-grow-host", "MODE", "allow KV parking to grow the host store (default on); off uses existing slots only" },
    { "--mem-publish-ms", "MS", "this engine pushes its unchanged extents to radiance manager at most this often (default 500)" },
    { "--mem-reclaim-deadline-ms", "MS", "a park of this engine's own idle KV for its own use stops after this long and is\n"
    "                                    asked again; a park radiance manager orders carries the manager's deadline (default 4000)" },
    { "--mem-report-timeout-ms", "MS", "how long GET /admin/mem and an order without a deadline wait for the engine loop (default 750)" },
    { "--mem-kv-commit-ahead-chunks", "N", "KV chunks committed ahead of each running sequence (default 1)" },
    { "--mem-order-history", "N", "park orders whose replies an engine keeps, so a repeated order gets the same answer (default 64)" },
    { "--mem-max-body-kib", "KIB", "largest body on the manager's loopback endpoints (default 64)" },
    { "--mem-account-ms", "MS", "how often the engine loop refreshes its extent table between steps (default 1000)" },
    { "--mem-probe-ms", "MS", "how often the agent measures the tiers: sysfs, fdinfo, meminfo, statvfs (default 1000)" },
    { "--mem-job-queue", "N", "jobs that may wait at once for the engine loop; a post beyond it is refused (default 64)" },
    { "--mem-report-conversations", "N", "conversations /admin/mem lists, the most recently used first (default 64)" },
    { "--mem-activate-hold-ms", "MS", "a parsed request line keeps the engine active this long before it is admitted (default 2000)" },
    { "--mem-weights-park", "MODE", "off (default) | on: a dense text engine's weights pool is a VMem range in 2 MiB-aligned\n"
                                    "layer groups, which park (decommit) deepest first under another engine's claim and are\n"
                                    "read back from the layout cache or the container on the next request (rung 3a)" },
    { "--mem-weights-restore-threads", "N", "reader threads restoring parked layers through pinned windows, O_DIRECT (default 4)" },
    { "--mem-weights-window-mib", "N", "each restore reader's pinned window; two per thread, pinned at the first park and kept (default 16)" },
    { "--mem-weights-spill-max-gib", "N", "transient parked-weight disk fallback budget in GiB (default 15; 0 disables); RAM first" },
    { "--mem-weights-ram", "MODE", "off (default) | on: a parked layer keeps a copy in host RAM from radiance manager's pool\n"
                                   "(docs/MANAGER.md §7.2), pinned once; its restore copies it back to the card instead of reading\n"
                                   "the file, which stays the source of a layer without a copy. Needs the manager (--mem-kv-hot-cache on)" },
    { "--mem-host-claim-min-mib", "MIB", "minimum host reservation in MiB; smaller pinned allocations share a grant, larger ones\n"
                                         "claim their own room before allocation (default 64)" },
    { "--mem-weights-ram-streams", "N", "1 (default) | 2: a RAM copy-back runs on the SDMA engine alone (~40 GiB/s from the pool's\n"
                                        "chunks, the link's rate), or split evenly between it and a blit on a second stream,\n"
                                        "which is slower (~25 GiB/s) on a card whose engine has its own DMA queue" },
    { "--mem-weights-check-ms", "MS", "a restore reads back 64 bytes every 256 KiB of the restored layers this long after\n"
                                      "writing them and compares them with what was parked (default 100)" },
    { "--mem-weights-check-rounds", "N", "how often a restored group that differs is read again before the restore fails\n"
                                         "(default 3; 0: no check)" },
    { "--mem-arena-park", "MODE", "off (default) | on: the activation arena is a VMem range; while the engine is idle its\n"
                                  "transient region and scratch go back to the card under another engine's claim (rung 0a)\n"
                                  "and are committed again, with no copy, before the next step or generator pass" },
    { "--mem-vram-blocks", "MODE", "off (default) | on: with radiance manager's vram-blocks, the weights pool is backed by VRAM\n"
                                   "blocks the manager owns, so a restarted engine finds its weights already on the card\n"
                                   "(phase 3e); without them, committed as before" },
    { "--mem-host-store-pool", "MODE", "off (default) | on: with radiance manager, the host store's segments (parked KV, snapshots)\n"
                                       "are slices of the manager's pre-faulted pool chunks, handed back once free (phase 3d)" },
    { "--mem-gen-park-state", "MODE", "off (default) | on: with its arena, an idle generator (no request in flight) also gives\n"
                                      "back its arena's fixed region but its adapters: the latents, the conditioning store\n"
                                      "and the references each request writes before it reads them (rung 0a)" },
    { "--mem-cond-park", "MODE", "off (default) | on: a generator's KV pool, request-scoped conditioning (qwen's kv_cond),\n"
                                 "is dropped (decommitted, never copied) while the engine is idle (rung 2) and committed again\n"
                                 "before the next request" },
    { "--mem-gen-weights-park", "MODE", "off (default) | on: an image generator's weights pool is laid out in layer groups that\n"
                                        "park like a text engine's (rung 3a); needs --mem-weights-park on" },
    { "--mem-arena-gen-levels", "MODE", "off (default) | on: an image generator's elastic arena (--mem-arena-park on) is committed\n"
                                        "per request: only the level for its largest pass (the pixel buckets below), not the whole\n"
                                        "transient region for --image-gen-max-pixels; needs a plugin that declares at fewer rows" },
    { "--mem-arena-gen-buckets", "LIST", "the pixel counts the image arena levels are planned for, comma-separated, ascending\n"
                                         "(default 262144,589824,1048576,1572864,2359296: 512, 768, 1024, ~1254 and 1536 squared);\n"
                                         "a request runs at the smallest level that holds its largest pass" },
    { "--mem-vram-flush", "MODE", "on (default) | off: after every VMem decommit, flush the card's stale translations\n"
                                  "before the pages go back (an ordinary 2 MiB allocation mapped and freed). off only\n"
                                  "to reproduce the aliasing it prevents on gfx1201 / kernel 7.0.14" },
    { "--mem-vram-decommit", "MODE", "on (default) | off: off gives no VRAM back by decommitting (free KV chunks, state slots,\n"
                                     "parked layers, the legacy resize) and reports nothing reclaimable, so another engine's\n"
                                     "claim stops an idle engine instead (rung 4). A safety switch for drivers whose unmapped\n"
                                     "ranges still reach their old pages" },
    { "--mem-kv-save", "MODE", "off (default) | on | always: an engine that exits with nothing in flight (an exit order,\n"
                               "SIGTERM) saves its idle KV and linear-state snapshots, most recently used first, and the\n"
                               "next start of the same model adopts them, restoring each conversation on its next turn\n"
                               "(docs/MEMORY_PRESSURE.md O-9). on: only an engine whose claims radiance manager\n"
                               "decides; always: any engine with a prefix cache and a host tier" },
    { "--mem-kv-save-budget-ms", "MS", "how long the save at exit may take; what is left (the least recently used) is not\n"
                                       "saved. Keep it well inside the manager's mem-exit-wait-ms (default 8000)" },
    { "--mem-kv-save-dir", "DIR", "the tmpfs directory saves go to while host RAM allows (default /dev/shm/radiance-mem/kv);\n"
                                  "otherwise <--mem-spill-dir>/kv on disk" },
    { "--mem-kv-save-shm-cap-mib", "MIB", "the most every model's saves together may take in --mem-kv-save-dir (default 8192)" },
    { "--mem-kv-save-max-age-s", "S", "a save older than this is removed at any engine's start (default 86400; 0: no limit)" },
    { "--manager-link", nullptr, "set by radiance manager on every worker it starts: descriptor 5 is its control socket,\n"
    "                                    this engine's claims and orders are the manager's (docs/MANAGER.md §14). Without it the\n"
    "                                    engine was started by hand and runs alone as a single engine" },
    { "--mem-kv-hot-cache", "MODE", "off (default) | on: radiance manager keeps this engine's saved KV in its host-RAM pool\n"
                                    "(docs/MANAGER.md §7): the save at exit asks the manager for chunks on the control socket\n"
                                    "(descriptor 5) and writes into them; no room or no answer: the directories. Set by the manager" },
    { "--mem-kv-adopt-chunks", "N", "the manager's chunks holding this model's last save, inherited from descriptor 10 on,\n"
                                    "adopted at start before the directories' (default 0: none). Set by the manager" },
    { "--mem-kv-chunk-mib", "MIB", "the size of one manager chunk (default 256). Set by the manager" },
    { "--mem-commit-settle-ms", "MS", "a VMem commit waits this long after this engine's last release before memory is\n"
                                      "written: the driver wipes a released block about 1-2 ms after the release and may\n"
                                      "hand it out before (default 20; 0 turns it off). The manager's wait after the parks\n"
                                      "it ordered is its own [manager] mem-grant-settle-ms" },
    { "--live",               nullptr,  "the live view: cards, throughput, draft acceptance, the expert plane.\n"
    "                                    Redirected it prints one greppable key=value line instead" },
    { "-v",                   nullptr,  "verbose" },
    { "-vv",                  nullptr,  "very verbose" },
    { "--help",               nullptr,  "this" },
};

void config_usage(const char* argv0) {
    fprintf(stderr, "usage: %s --model FILE [options]\n\n", argv0);
    /* Align help continuation lines under the first, whatever indentation the string carries. */
    for (const Flag& f : g_flags) {
        char left[64];
        snprintf(left, sizeof left, "%s%s%s", f.name, f.arg ? " " : "", f.arg ? f.arg : "");
        std::string help;
        for (const char* p = f.help; *p; ++p) {
            help += *p;
            if (*p != '\n') continue;
            help.append(35, ' ');
            while (p[1] == ' ') ++p;
        }
        fprintf(stderr, "  %-32s %s\n", left, help.c_str());
    }
    fprintf(stderr,
        "\nEvery pool is budgeted explicitly: the split between KV blocks and resident weights\n"
        "is the operator's to set.\n");
}

/* The four names exactly, lower case; anything else is refused rather than mapped to a tier. */
static bool parse_table_placement(const char* v, TablePlacement* out) {
    if      (!std::strcmp(v, "auto")) *out = TablePlacement::Auto;
    else if (!std::strcmp(v, "vram")) *out = TablePlacement::Vram;
    else if (!std::strcmp(v, "ram"))  *out = TablePlacement::Ram;
    else if (!std::strcmp(v, "disk")) *out = TablePlacement::Disk;
    else return false;
    return true;
}

/* The whole argument must be a number: atof reads "high" as 0, which for --temp silently means
 * greedy decoding. */
static bool parse_num(const char* flag, const char* v, double* out) {
    char* end = nullptr;
    errno = 0;
    const double d = std::strtod(v, &end);
    if (!*v || !end || *end || errno == ERANGE || !std::isfinite(d)) {
        RAD_ERR("%s takes a number, not '%s'", flag, v);
        return false;
    }
    *out = d;
    return true;
}

int parse_pixel_buckets(const std::string& list, std::vector<int64_t>* out) {
    std::vector<int64_t> v;
    size_t at = 0;
    while (at <= list.size()) {
        const size_t comma = list.find(',', at);
        const std::string item = list.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        char* end = nullptr;
        const long long x = std::strtoll(item.c_str(), &end, 10);
        if (item.empty() || !end || *end || x < 256 || (!v.empty() && x <= v.back())) return RAD_E_INVAL;
        v.push_back(x);
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    if (v.empty()) return RAD_E_INVAL;
    if (out) *out = std::move(v);
    return RAD_OK;
}

static bool parse_int(const char* flag, const char* v, int64_t lo, int64_t hi, int64_t* out) {
    char* end = nullptr;
    errno = 0;
    const long long n = std::strtoll(v, &end, 10);
    if (!*v || !end || *end || errno == ERANGE) {
        RAD_ERR("%s takes a whole number, not '%s'", flag, v);
        return false;
    }
    if (n < lo || n > hi) {
        if (lo > INT32_MIN && (hi == INT32_MAX || hi == INT64_MAX))
            RAD_ERR("%s must be >= %lld, not %lld", flag, (long long)lo, n);
        else
            RAD_ERR("%s must be in [%lld, %lld], not %lld", flag, (long long)lo, (long long)hi, n);
        return false;
    }
    *out = n;
    return true;
}

/* Sampler defaults are checked against the request range (server::sampler_value_ok) at startup;
 * an out-of-range default would 400 every request that omits the field. */
static bool sampler_num(const char* flag, const char* field, const char* v, double* out) {
    if (!parse_num(flag, v, out)) return false;
    std::string why;
    if (!server::sampler_value_ok(field, *out, &why)) {
        RAD_ERR("%s %s: %s %s", flag, v, field, why.c_str());
        return false;
    }
    return true;
}
static bool sampler_int(const char* flag, const char* field, const char* v, int* out) {
    int64_t n = 0;
    double d = 0;
    if (!parse_int(flag, v, INT32_MIN, INT32_MAX, &n) || !sampler_num(flag, field, v, &d))
        return false;
    *out = (int)n;
    return true;
}

/* Names the renderer sets itself. Kwargs are written over the template context
 * (common_chat_template_direct_apply_impl), so a kwarg with one of these names would replace every
 * request's messages, tools or special tokens. */
static const char* const kTemplateOwnNames[] = {
    "messages", "tools", "bos_token", "eos_token", "add_generation_prompt",
};

/* --chat-template-kwargs: a JSON object, or @FILE holding one, merged key by key into `out`. */
static bool parse_template_kwargs(const char* v, std::map<std::string, std::string>* out) {
    std::string text = v;
    std::string src = "--chat-template-kwargs";
    if (!text.empty() && text[0] == '@') {
        std::ifstream f(text.substr(1), std::ios::binary);
        if (!f) {
            RAD_ERR("--chat-template-kwargs %s: cannot read %s", v, text.c_str() + 1);
            return false;
        }
        std::ostringstream ss;
        ss << f.rdbuf();
        src += " " + text.substr(1);
        text = ss.str();
    }
    const nlohmann::json j = nlohmann::json::parse(text, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        RAD_ERR("%s takes a JSON object, such as '{\"enable_thinking\": false}'", src.c_str());
        return false;
    }
    for (auto it = j.begin(); it != j.end(); ++it) {
        for (const char* own : kTemplateOwnNames)
            if (it.key() == own) {
                RAD_ERR("%s: '%s' is set by the server for every request and cannot be a template "
                        "variable", src.c_str(), own);
                return false;
            }
        if (it.key() == "enable_thinking" && !it.value().is_boolean()) {
            RAD_ERR("%s: enable_thinking takes true or false", src.c_str());
            return false;
        }
        /* The template context takes JSON text, so strings stay quoted. */
        (*out)[it.key()] = it.value().dump();
    }
    return true;
}

/* ------------------------------------------------------------------ the settings file
 *
 * radiance.conf: INI sections whose keys are the option names without "--". [global] applies to
 * every engine; [model:NAME] to the engine started with --served-model-name NAME, and its `use =`
 * names one more section ([text], [image], ...) applied between the two. Values become option
 * tokens placed ahead of the command line, so the parser below validates them exactly as typed
 * options and the command line, parsed after, wins. A switch takes on/off (true/false, yes/no,
 * 1/0). A PATH, DIR or FILE value that names something relative to the file's directory is
 * resolved there. */
namespace {

std::string g_default_config_file;

struct FileOpt {
    std::string token;   /* "--name" or a value */
    std::string source;  /* for the startup report, set on the option token */
};

std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r");
    if (a == std::string::npos) return "";
    const size_t b = s.find_last_not_of(" \t\r");
    return s.substr(a, b - a + 1);
}

const Flag* find_flag(const std::string& name) {
    for (const Flag& f : g_flags)
        if (name == f.name) return &f;
    return nullptr;
}

/* Reads `path` and appends the selected sections' options to `out`. Returns false (with the
 * reason logged) on an unreadable file, a malformed line or an unknown option. */
bool load_config_file(const std::string& path, const std::string& model_name,
                      std::vector<FileOpt>* out) {
    std::ifstream in(path);
    if (!in) { RAD_ERR("--config %s: cannot read the file", path.c_str()); return false; }
    struct Line { std::string key, value; int line; };
    std::map<std::string, std::vector<Line>> sections;
    std::string section, raw;
    for (int n = 1; std::getline(in, raw); ++n) {
        /* A comment starts a line with '#' or ';', or follows whitespace. */
        std::string s = raw;
        for (size_t k = 0; k < s.size(); ++k)
            if ((s[k] == '#' || s[k] == ';') && (k == 0 || s[k - 1] == ' ' || s[k - 1] == '\t')) {
                s.resize(k);
                break;
            }
        s = trim(s);
        if (s.empty()) continue;
        if (s.front() == '[') {
            if (s.back() != ']') { RAD_ERR("%s:%d: a section header ends with ']'", path.c_str(), n); return false; }
            section = trim(s.substr(1, s.size() - 2));
            sections[section];
            continue;
        }
        const size_t eq = s.find('=');
        if (eq == std::string::npos || section.empty()) {
            RAD_ERR("%s:%d: expected 'name = value' inside a [section]", path.c_str(), n);
            return false;
        }
        sections[section].push_back({trim(s.substr(0, eq)), trim(s.substr(eq + 1)), n});
    }

    std::vector<std::string> order = {"global"};
    const std::string model_sec = "model:" + model_name;
    if (!model_name.empty() && sections.count(model_sec)) {
        for (const Line& l : sections[model_sec])
            if (l.key == "use") order.push_back(l.value);
        order.push_back(model_sec);
    }
    const std::string dir = path.find('/') == std::string::npos ? "." : path.substr(0, path.rfind('/'));
    const std::string base = path.substr(path.rfind('/') + 1);

    for (const std::string& sec : order) {
        auto it = sections.find(sec);
        if (it == sections.end()) {
            if (sec != "global") {
                RAD_ERR("%s: [%s] names `use = %s`, and there is no [%s]", path.c_str(),
                        model_sec.c_str(), sec.c_str(), sec.c_str());
                return false;
            }
            continue;
        }
        const std::string src = base + " [" + sec + "]";
        for (const Line& l : it->second) {
            if (l.key == "use") continue;
            const std::string name = "--" + l.key;
            if (name == "--config" || name == "--no-config" || name == "--served-model-name") {
                RAD_ERR("%s:%d: %s is chosen on the command line, not in the file", path.c_str(), l.line, name.c_str());
                return false;
            }
            const Flag* f = find_flag(name);
            if (!f) { RAD_ERR("%s:%d: unknown option '%s'", path.c_str(), l.line, l.key.c_str()); return false; }
            if (!f->arg || !*f->arg) {
                const std::string& v = l.value;
                if (v == "on" || v == "true" || v == "yes" || v == "1") out->push_back({name, src});
                else if (!(v == "off" || v == "false" || v == "no" || v == "0")) {
                    RAD_ERR("%s:%d: %s is a switch: on or off", path.c_str(), l.line, l.key.c_str());
                    return false;
                }
                continue;
            }
            std::string v = l.value;
            const std::string meta = f->arg;
            if ((meta == "PATH" || meta == "DIR" || meta == "FILE") && !v.empty() && v[0] != '/') {
                struct stat st;
                const std::string joined = dir + "/" + v;
                if (::stat(joined.c_str(), &st) == 0) v = joined;
            }
            out->push_back({name, src});
            out->push_back({v, ""});
        }
    }
    return true;
}

}  /* namespace */

void config_set_default_file(const std::string& path) { g_default_config_file = path; }

/* Options that are gone. A launch line or a radiance.conf that still names one is refused by name
 * with what replaced it, never served with a setting that does nothing (tests/config_test.cpp has
 * a case for each). */
struct RemovedFlag { const char* flag; const char* now; };
static const RemovedFlag g_removed[] = {
    /* Stage 4b (docs/MEMORY_PRESSURE.md §9.2, docs/MANAGER.md §14): the GpuLease is gone; radiance
     * manager arbitrates the card. */
    { "--gpu-policy", "the GpuLease is gone: radiance manager arbitrates the card (docs/MANAGER.md §12), and a "
                      "model's concurrency is max-num-seqs in its [model:NAME] section" },
    { "--gpu-peak-mib", "the GpuLease is gone: radiance manager arbitrates the card from each engine's claims "
                        "(docs/MANAGER.md §12); no engine reserves an envelope" },
    { "--image-first-virtual-kv", "the GpuLease is gone: radiance manager arbitrates the card, and a text engine's KV "
                                  "cache grows by claims (docs/MANAGER.md §12)" },
    { "--shared-gpu-device", "the card an engine measures is --mem-device" },
    { "--shared-gpu-min-headroom-mib", "radiance manager arbitrates the card (docs/MANAGER.md §12); the only VRAM "
                                       "floor is the reserve" },
    { "--gpu-headroom-mib", "renamed: the VRAM an engine leaves unclaimed is --vram-reserve-mib" },
    { "--gpu-headroom", "renamed: the VRAM an engine leaves unclaimed is --vram-reserve-mib" },
    { "--gpu-memory-mib", "an engine's share of the card is decided by radiance manager from its claims "
                          "(docs/MANAGER.md §12), not fixed on its command line" },
    { "--vram-weights-mib", "the card is split between the weights and the cache by the budget resolver from what "
                            "the model needs; --max-model-len and --max-num-seqs bound the cache, and "
                            "--host-pool-mib decides which experts stay on the card" },
    { "--vram-kv-mib", "the card is split between the weights and the cache by the budget resolver from what the "
                       "model needs; --max-model-len and --max-num-seqs bound the cache" },
    { "--prefix-cache-mib", "the host tier that keeps idle conversations is always on and elastic "
                            "(--mem-host-segment-mib, --mem-host-reserve-mib), and --prefix-cache-ttl says how long" },
    { "--prefix-cache-host-mib", "the host tier that keeps idle conversations is always on and elastic "
                                 "(--mem-host-segment-mib, --mem-host-reserve-mib), and --prefix-cache-ttl says how long" },
    { "--host-headroom-mib", "the host RAM left free for the system is --mem-host-reserve-mib" },
    { "--image-min-available-ram-mib", "the host RAM left free for the system is --mem-host-reserve-mib, and pinned "
                                       "allocations that would cross it are refused" },
    /* Board retirement, steps 2 to 4 (docs/MANAGER.md §14): the board and the engines' own arbiter
     * are gone, and the arbitration's thresholds are radiance manager's. */
    { "--mem-arbiter", "radiance manager is the only arbiter (docs/MANAGER.md §14): an engine it starts is "
                       "arbitrated by it, and one started by hand runs alone as a single engine" },
    { "--mem-state-dir", "there is no board any more (docs/MANAGER.md §14); saved KV goes to --mem-kv-save-dir" },
    { "--mem-overhead-weight", "there is no board to learn a start's overhead on any more (docs/MANAGER.md §14)" },
    { "--mem-host-watermark-floor-mib", "nothing read it but a report line; the host pool's thresholds are radiance "
                                        "manager's [manager] hot-cache-pool-* keys" },
    { "--mem-disk-watermark-floor-mib", "nothing read it but a report line; the spill floor is --mem-disk-reserve-gib" },
    { "--mem-board-poll-ms", "renamed: an engine asks a refused claim again after --mem-claim-retry-ms, and the "
                             "arbiter's own wait is [manager] mem-arbiter-poll-ms" },
    { "--mem-board-update-ms", "renamed: --mem-publish-ms" },
    { "--mem-vram-reserve-mib", "moved to radiance manager: [manager] mem-vram-reserve-mib (it writes "
                                "--vram-reserve-mib on each worker's command line)" },
    { "--mem-watermark-fraction", "moved to radiance manager: [manager] mem-watermark-fraction" },
    { "--mem-vram-watermark-floor-mib", "moved to radiance manager: [manager] mem-vram-watermark-floor-mib" },
    { "--mem-slack-fraction", "moved to radiance manager: [manager] mem-slack-fraction" },
    { "--mem-slack-cap-mib", "moved to radiance manager: [manager] mem-slack-cap-mib" },
    { "--mem-hold-min-ms", "moved to radiance manager: [manager] mem-hold-min-ms" },
    { "--mem-hold-restore-multiple", "moved to radiance manager: [manager] mem-hold-restore-multiple" },
    { "--mem-score-epsilon-ms", "moved to radiance manager: [manager] mem-score-epsilon-ms" },
    { "--mem-arbitration-rounds", "moved to radiance manager: [manager] mem-arbitration-rounds" },
    { "--mem-park-deadline-ms", "moved to radiance manager: [manager] mem-park-deadline-ms (every park order carries "
                                "it); a park an engine does for itself is bounded by --mem-reclaim-deadline-ms" },
    { "--mem-credit-wait-multiple", "moved to radiance manager: [manager] mem-credit-wait-multiple" },
    { "--mem-credit-wait-extra-ms", "moved to radiance manager: [manager] mem-credit-wait-extra-ms" },
    { "--mem-exit-wait-ms", "moved to radiance manager: [manager] mem-exit-wait-ms" },
    { "--mem-yield-after-ms", "moved to radiance manager: [manager] mem-yield-after-ms" },
    { "--mem-free-poll-ms", "moved to radiance manager: [manager] mem-free-poll-ms" },
    { "--mem-manager", "the memory manager cannot be turned off: an engine started by radiance manager is "
                       "arbitrated by it, and one started by hand runs alone as a single engine "
                       "(docs/MANAGER.md §14)" },
};


/* Returns 0 on success, 1 for --help (caller exits 0), negative on a bad argument. An unknown flag
 * is an error, not a warning, since a mistyped budget flag changes the plan. */
int config_parse(int argc_in, char** argv_in, Config* c) {
    /* --help wins from anywhere on the line, even after an otherwise fatal argument. */
    for (int i = 1; i < argc_in; ++i)
        if (!std::strcmp(argv_in[i], "--help") || !std::strcmp(argv_in[i], "-h")) return 1;

    /* The settings file, chosen by the command line: --config PATH, --no-config, or the default
     * main() set (config_set_default_file) when that file exists. Its options go first. */
    std::string conf_path, model_name;
    bool no_conf = false, conf_given = false;
    for (int i = 1; i < argc_in; ++i) {
        if (!std::strcmp(argv_in[i], "--no-config")) no_conf = true;
        else if (!std::strcmp(argv_in[i], "--config") && i + 1 < argc_in) { conf_path = argv_in[++i]; conf_given = true; }
        else if (!std::strcmp(argv_in[i], "--served-model-name") && i + 1 < argc_in) model_name = argv_in[++i];
    }
    if (!conf_given && !no_conf && !g_default_config_file.empty()) {
        struct stat st;
        if (::stat(g_default_config_file.c_str(), &st) == 0) conf_path = g_default_config_file;
    }
    std::vector<FileOpt> file_opts;
    if (!no_conf && !conf_path.empty()) {
        if (!load_config_file(conf_path, model_name, &file_opts)) return RAD_E_INVAL;
        c->config_file = conf_path;
        c->given["--config"] = conf_given ? "command line" : "default (beside the executable)";
    }
    std::vector<char*> args;
    std::vector<std::string> srcs;
    args.push_back(argv_in[0]);
    srcs.push_back("");
    for (FileOpt& o : file_opts) { args.push_back(o.token.data()); srcs.push_back(o.source); }
    for (int i = 1; i < argc_in; ++i) { args.push_back(argv_in[i]); srcs.push_back("command line"); }
    const int argc = (int)args.size();
    char** argv = args.data();

    auto need = [&](int& i) -> const char* {
        if (i + 1 >= argc) { RAD_ERR("%s needs an argument", argv[i]); return nullptr; }
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        const int at = i;        /* the option's own token, whose source is recorded below */
        std::string a = argv[i];
        const char* v = nullptr;
        auto S = [&](const char* n) { return a == n; };
        /* The flag's argument as a whole number in [lo, hi], stored into *out. */
        auto num = [&](int64_t lo, int64_t hi, auto* out) {
            int64_t n = 0;
            if (!(v = need(i)) || !parse_int(a.c_str(), v, lo, hi, &n)) return false;
            *out = static_cast<std::remove_reference_t<decltype(*out)>>(n);
            return true;
        };

        for (const RemovedFlag& r : g_removed)
            if (S(r.flag)) {
                RAD_ERR("%s was removed: %s", r.flag, r.now);
                return RAD_E_INVAL;
            }

        if (S("-v"))                           log_set_level(Log::Debug);
        else if (S("-vv"))                     log_set_level(Log::Trace);
        else if (S("--esrgan-host"))           { c->esrgan_host = true; }
        /* Read before the loop (the settings file); the report row was set there. */
        else if (S("--config"))                { if (!(v = need(i))) return RAD_E_INVAL; continue; }
        else if (S("--no-config"))             { /* read before the loop */ }
        else if (S("--print-config"))          { c->print_config = true; }
        else if (S("--log-level")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            static const std::pair<const char*, Log> kLevels[] = {
                {"error", Log::Error}, {"warn", Log::Warn}, {"info", Log::Info},
                {"debug", Log::Debug}, {"trace", Log::Trace}};
            bool found = false;
            for (const auto& [name, lvl] : kLevels)
                if (!std::strcmp(v, name)) { log_set_level(lvl); found = true; }
            if (!found) {
                RAD_ERR("--log-level '%s' is not error, warn, info, debug or trace", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--model"))                 { if (!(v = need(i))) return RAD_E_INVAL; c->model = v; }
        else if (S("--download-dir"))          { if (!(v = need(i))) return RAD_E_INVAL; c->download_dir = v; }
        else if (S("--model-revision"))        { if (!(v = need(i))) return RAD_E_INVAL; c->model_revision = v; }
        else if (S("--radiance-home"))         { if (!(v = need(i))) return RAD_E_INVAL; c->radiance_home = v; }
        else if (S("--kernels"))               { if (!(v = need(i))) return RAD_E_INVAL; c->kernel_hierarchy = rad_split_kernel_list(v); }
        else if (S("--tp"))                    { if (!num(1, INT32_MAX, &c->tp)) return RAD_E_INVAL; }
        else if (S("--tp-wire")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "exact")) c->tp_wire_exact = 1;
            else if (!std::strcmp(v, "wht6"))  c->tp_wire_exact = 0;
            else { RAD_ERR("--tp-wire takes exact or wht6, not '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--tp-attn-split")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "heads")) c->tp_attn_rows = 0;
            else if (!std::strcmp(v, "rows"))  c->tp_attn_rows = 1;
            else { RAD_ERR("--tp-attn-split takes heads or rows, not '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--weight-prefetch")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "on"))  c->weight_prefetch = true;
            else if (!std::strcmp(v, "off")) c->weight_prefetch = false;
            else { RAD_ERR("--weight-prefetch takes on or off, not '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--chain-launches")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "auto")) c->chain_launches = -1;
            else if (!std::strcmp(v, "on"))   c->chain_launches = 1;
            else if (!std::strcmp(v, "off"))  c->chain_launches = 0;
            else { RAD_ERR("--chain-launches takes auto, on or off, not '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--p2p")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "auto")) c->p2p = RAD_P2P_AUTO;
            else if (!std::strcmp(v, "on"))   c->p2p = RAD_P2P_ON;
            else if (!std::strcmp(v, "off"))  c->p2p = RAD_P2P_OFF;
            else { RAD_ERR("--p2p takes auto, on or off, not '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--tp-wire-min-kb"))        { if (!num(0, INT64_MAX, &c->tp_wire_min_kb)) return RAD_E_INVAL; }
        else if (S("--max-num-batched-tokens")){ if (!num(1, INT64_MAX, &c->max_tok)) return RAD_E_INVAL; }
        else if (S("--busy-prefill-chunk")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "auto")) c->busy_prefill_chunk = -1;
            else if (!std::strcmp(v, "off"))  c->busy_prefill_chunk = 0;
            else if (!parse_int(a.c_str(), v, 1, INT64_MAX, &c->busy_prefill_chunk)) return RAD_E_INVAL;
        }
        else if (S("--prefill-interleave"))    {
            if (!(v = need(i))) return RAD_E_INVAL;
            c->prefill_interleave_set = true;
            if (!std::strcmp(v, "auto")) { c->prefill_interleave = -1; c->prefill_interleave_share = 0.25; }
            else if (!std::strncmp(v, "auto:", 5)) {
                /* auto:SHARE -- decode-only steps for up to SHARE x a chunk step's time, 0 < SHARE <= 4 */
                char* e = nullptr;
                const double sh = std::strtod(v + 5, &e);
                if (e == v + 5 || *e || !(sh > 0.0 && sh <= 4.0)) {
                    RAD_ERR("--prefill-interleave %s: auto:SHARE takes a share in (0, 4]", v);
                    return RAD_E_INVAL;
                }
                c->prefill_interleave = -1; c->prefill_interleave_share = sh;
            }
            else if (!parse_int(a.c_str(), v, 0, 64, &c->prefill_interleave)) return RAD_E_INVAL;
        }
        else if (S("--preempt-wait-ms"))       { if (!num(0, INT64_MAX, &c->preempt_wait_ms)) return RAD_E_INVAL; }
        else if (S("--max-num-seqs"))          { if (!num(1, INT64_MAX, &c->max_seqs)) return RAD_E_INVAL; }
        else if (S("--critic-concurrency"))    { if (!num(0, 64, &c->critic_concurrency)) return RAD_E_INVAL; }
        else if (S("--critic-queue-depth"))    { if (!num(1, INT32_MAX, &c->critic_queue_depth)) return RAD_E_INVAL; }
        else if (S("--max-model-len"))         { if (!num(0, INT64_MAX, &c->max_ctx)) return RAD_E_INVAL; }
        else if (S("--rope-scaling")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            /* Checked here so a typo is refused rather than served with the trained rotary. */
            RopeSpec rs;
            if (!rope_spec_parse(v, &rs) || rs.kind == RopeSpec::Keep) {
                RAD_ERR("--rope-scaling takes yarn:FACTOR (above 1) with an optional :ORIG trained "
                        "length, or none -- got '%s'", v);
                return RAD_E_INVAL;
            }
            c->rope_scaling = v;
        }
        else if (S("--vram-reserve-mib"))       { if (!num(0, INT64_MAX, &c->gpu_headroom_mib)) return RAD_E_INVAL; }
        else if (S("--kv-cache-dtype")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "bf16") && std::strcmp(v, "fp8") && std::strcmp(v, "fp8_v4") &&
                std::strcmp(v, "k6_v4")) {
                RAD_ERR("--kv-cache-dtype takes bf16, fp8, fp8_v4 or k6_v4, not '%s'", v);
                return RAD_E_INVAL;
            }
            c->kv_cache_dtype = v;
        }
        else if (S("--state-cache-dtype")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "f32") && std::strcmp(v, "f16")) {
                RAD_ERR("--state-cache-dtype takes f32 or f16, not '%s'", v);
                return RAD_E_INVAL;
            }
            c->state_cache_dtype = v;
        }
        else if (S("--attn-prefill-fp8")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "off"))  c->attn_prefill_fp8 = 0;
            else if (!std::strcmp(v, "qk"))   c->attn_prefill_fp8 = RAD_ATTN_FP8_QK;
            else if (!std::strcmp(v, "pv"))   c->attn_prefill_fp8 = RAD_ATTN_FP8_PV;
            else if (!std::strcmp(v, "both")) c->attn_prefill_fp8 = RAD_ATTN_FP8_QK | RAD_ATTN_FP8_PV;
            else {
                RAD_ERR("--attn-prefill-fp8 takes off, qk, pv or both, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--kv-resident"))           { if (!num(0, INT64_MAX, &c->kv_resident)) return RAD_E_INVAL; }
        else if (S("--host-pool-mib"))         { if (!num(0, INT64_MAX, &c->host_pool_mib)) return RAD_E_INVAL; }
        else if (S("--embedding-placement") || S("--ngram-placement")) {
            const bool emb = S("--embedding-placement");
            if (!(v = need(i))) return RAD_E_INVAL;
            TablePlacement p;
            /* The embedding has two tiers: its lookup writes device activations, so there is no
             * disk tier, and with ram the default there is nothing for auto to choose. */
            if (emb && (!parse_table_placement(v, &p) ||
                        (p != TablePlacement::Ram && p != TablePlacement::Vram))) {
                if (parse_table_placement(v, &p) && p == TablePlacement::Auto)
                    RAD_ERR("--embedding-placement auto was removed: ram, the default, holds the "
                            "table in pinned host memory, and vram keeps it on the card");
                else
                    RAD_ERR("--embedding-placement takes ram or vram, not '%s'", v);
                return RAD_E_INVAL;
            }
            std::string share_dir, disk_dir;
            if (!emb && !std::strncmp(v, "ram=", 4)) {
                share_dir = v + 4;
                if (share_dir.empty()) {
                    RAD_ERR("--ngram-placement ram= needs a directory: ram=DIR, the tmpfs that "
                            "holds the shared table");
                    return RAD_E_INVAL;
                }
                p = TablePlacement::Ram;
            } else if (!emb && !std::strncmp(v, "disk=", 5)) {
                disk_dir = v + 5;
                if (disk_dir.empty()) {
                    RAD_ERR("--ngram-placement disk= needs a directory: disk=DIR, where the table "
                            "is read from its own file");
                    return RAD_E_INVAL;
                }
                p = TablePlacement::Disk;
            } else if (!emb && !parse_table_placement(v, &p)) {
                RAD_ERR("%s takes auto, vram, ram, ram=DIR, disk or disk=DIR, not '%s'", a.c_str(),
                        v);
                return RAD_E_INVAL;
            }
            if (!emb) {
                c->ngram_share_dir = share_dir;
                c->ngram_disk_dir = disk_dir;
            }
            (emb ? c->embedding_placement : c->ngram_placement) = p;
            if (emb) c->embedding_placement_given = true;
            else     c->ngram_placement_given = true;
        }
        else if (S("--vision-tower-placement")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            TablePlacement p;
            /* Two tiers, as for the embedding: an encoder writes device activations. */
            if (!parse_table_placement(v, &p) || (p != TablePlacement::Ram && p != TablePlacement::Vram)) {
                RAD_ERR("--vision-tower-placement takes vram or ram, not '%s'", v);
                return RAD_E_INVAL;
            }
            c->tower_placement = p;
        }
        else if (S("--weights-disk-tier"))     { c->weights_disk_tier = true; }
        else if (S("--layout-cache")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            const char* eq = std::strchr(v, '=');
            const std::string where = eq ? std::string(v, (size_t)(eq - v)) : std::string(v);
            const std::string dir = eq ? eq + 1 : "";
            if ((where != "ram" && where != "disk" && where != "off") || (eq && dir.empty()) ||
                (eq && where == "off")) {
                RAD_ERR("--layout-cache takes ram, ram=DIR, disk, disk=DIR or off, not '%s'", v);
                return RAD_E_INVAL;
            }
            c->layout_cache = where;
            c->layout_cache_dir = dir;
        }
        else if (S("--layout-cache-max-gib"))  { if (!num(0, INT64_MAX >> 30, &c->layout_cache_max_gib)) return RAD_E_INVAL; }
        else if (S("--prefix-cache-ttl"))      { if (!num(0, INT32_MAX, &c->prefix_cache_ttl)) return RAD_E_INVAL; }
        else if (S("--lora")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            const char* eq = std::strchr(v, '=');
            if (!eq || eq == v || !eq[1]) {
                RAD_ERR("--lora wants NAME=PATH, got '%s'", v);
                return RAD_E_INVAL;
            }
            c->lora.adapters.emplace_back(std::string(v, eq), std::string(eq + 1));
        }
        else if (S("--lora-dir"))              { if (!(v = need(i))) return RAD_E_INVAL; c->lora.dir = v; }
        else if (S("--lora-conf"))             { if (!(v = need(i))) return RAD_E_INVAL; c->lora.conf = v; }
        else if (S("--lora-conf-model"))       { if (!(v = need(i))) return RAD_E_INVAL; c->lora_conf_model = v; }
        else if (S("--max-loras"))             { if (!num(0, 64, &c->lora.max_loras)) return RAD_E_INVAL; }
        else if (S("--max-lora-rank"))         { if (!num(1, 512, &c->lora.max_rank)) return RAD_E_INVAL; }
        else if (S("--lora-conf-errors")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "exit") && std::strcmp(v, "keep")) { RAD_ERR("--lora-conf-errors takes exit or keep, not '%s'", v); return RAD_E_INVAL; }
            c->lora.conf_exit = !std::strcmp(v, "exit");
        }
        else if (S("--lora-fast")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "on") && std::strcmp(v, "off")) { RAD_ERR("--lora-fast takes on or off, not '%s'", v); return RAD_E_INVAL; }
            c->lora.fast = !std::strcmp(v, "on");
        }
        else if (S("--resize-fma")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "on") && std::strcmp(v, "off")) { RAD_ERR("--resize-fma takes on or off, not '%s'", v); return RAD_E_INVAL; }
            c->resize_fma = !std::strcmp(v, "on");
        }
        else if (S("--lora-target-modules")) {
            /* Module leaf names, as PEFT's target_modules lists them: a dotted path or a pattern
             * would match no leaf and target nothing without a word. */
            if (!(v = need(i))) return RAD_E_INVAL;
            std::set<std::string> leaves;
            std::string cur;
            for (const char* q = v;; ++q) {
                if (*q == ',' || !*q) {
                    if (!cur.empty()) leaves.insert(cur);
                    cur.clear();
                    if (!*q) break;
                } else if (std::isalnum((unsigned char)*q) || *q == '_') {
                    cur += *q;
                } else if (*q != ' ') {
                    RAD_ERR("--lora-target-modules takes module leaf names (q_proj,k_proj,...); "
                            "'%s' holds '%c'", v, *q);
                    return RAD_E_INVAL;
                }
            }
            if (leaves.empty()) {
                RAD_ERR("--lora-target-modules names no module");
                return RAD_E_INVAL;
            }
            c->lora.targets.assign(leaves.begin(), leaves.end());
        }
        /* The prefix cache has no disk tier. */
        else if (S("--prefix-cache-dir") || S("--prefix-cache-disk-mib")) {
            RAD_ERR("%s was removed: the prefix cache is kept in VRAM and host memory only, and "
                    "--prefix-cache-ttl says how long", a.c_str());
            return RAD_E_INVAL;
        }
        else if (S("--placement")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            /* The planner's names, checked here so a typo stops the parse rather than startup
             * after the container is opened. */
            Strategy st;
            if (strategy_parse(v, &st) < 0) {
                RAD_ERR("--placement takes all_vram, layer_offload, expert_tiered or auto, not "
                        "'%s'", v);
                return RAD_E_INVAL;
            }
            c->placement = v;
        }
        else if (S("--control-vector")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "off") && std::strcmp(v, "on") && std::strcmp(v, "disabled")) {
                RAD_ERR("--control-vector takes off, on or disabled -- got '%s'", v);
                return RAD_E_INVAL;
            }
            c->control_vector = v;
        }
        else if (S("--deterministic"))         c->deterministic = true;
        else if (S("--checkpoint-interval"))   { if (!num(0, INT64_MAX, &c->checkpoint_interval)) return RAD_E_INVAL; }
        else if (S("--prefill-span"))          { if (!num(1, INT32_MAX, &c->prefill_span)) return RAD_E_INVAL; }
        else if (S("--checkpoint-slots")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "auto")) {
                c->checkpoint_slots = -1;
            } else if (!*v || std::strspn(v, "0123456789") != std::strlen(v)) {
                RAD_ERR("--checkpoint-slots takes auto or a whole number, not '%s'", v);
                return RAD_E_INVAL;
            } else if (!parse_int(a.c_str(), v, 0, INT64_MAX, &c->checkpoint_slots)) {
                return RAD_E_INVAL;
            }
        }
        else if (S("--no-prefix-cache"))       c->prefix_cache = false;
        else if (S("--prefix-resume")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "exact"))        c->prefix_exact = true;
            else if (!std::strcmp(v, "nearest")) c->prefix_exact = false;
            else {
                RAD_ERR("--prefix-resume '%s' is not one of exact, nearest", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--checkpoint-policy")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            /* Validated, so an unknown name does not silently fall back to the default. */
            if (std::strcmp(v, "geometric-backoff") && std::strcmp(v, "tip-only") &&
                std::strcmp(v, "keep-all")) {
                RAD_ERR("--checkpoint-policy '%s' is not one of geometric-backoff, tip-only, "
                        "keep-all", v);
                return RAD_E_INVAL;
            }
            c->checkpoint_policy = v;
        }
        else if (S("--checkpoint-turn-ring"))  { if (!num(0, 1024, &c->checkpoint_turn_ring)) return RAD_E_INVAL; }
        else if (S("--num-speculative-tokens")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            /* "auto" is -1, resolved once the container is open from the architecture plugin
             * (rad_arch_probe): a serial head's measured operating point, or a block drafter's
             * trained block length. Any negative depth means auto downstream, so only the word
             * is accepted. */
            int64_t n = -1;
            if (std::strcmp(v, "auto") && !parse_int(a.c_str(), v, 0, INT32_MAX, &n))
                return RAD_E_INVAL;
            c->n_spec = (int)n;
        }
        else if (S("--spec-ngram"))            { if (!num(0, 64, &c->spec_ngram)) return RAD_E_INVAL; }
        else if (S("--spec-ngram-min"))        { if (!num(1, 15, &c->spec_ngram_min)) return RAD_E_INVAL; }
        else if (S("--spec-ngram-max"))        { if (!num(1, 15, &c->spec_ngram_max)) return RAD_E_INVAL; }
        else if (S("--draft-window")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "fixed"))    c->draft_window = DraftWindow::Fixed;
            else if (!std::strcmp(v, "adaptive")) c->draft_window = DraftWindow::Adaptive;
            else {
                RAD_ERR("--draft-window takes fixed or adaptive, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--draft-ngram-first")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "on"))  c->draft_ngram_first = true;
            else if (!std::strcmp(v, "off")) c->draft_ngram_first = false;
            else { RAD_ERR("--draft-ngram-first takes on or off, not '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--draft-ngram-max")) { if (!num(0, 63, &c->draft_ngram_max)) return RAD_E_INVAL; }
        else if (S("--draft-short-from")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "auto")) c->draft_short_from = -1;
            else if (!parse_int(a.c_str(), v, 0, INT32_MAX, &c->draft_short_from)) return RAD_E_INVAL;
        }
        else if (S("--draft-coupling")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if      (!std::strcmp(v, "off")) c->draft_coupling = false;
            else if (!std::strcmp(v, "on"))  c->draft_coupling = true;
            else {
                RAD_ERR("--draft-coupling takes off or on, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--draft-leniency")) {
            if (!(v = need(i)) || !parse_num(a.c_str(), v, &c->draft_leniency)) return RAD_E_INVAL;
            if (c->draft_leniency < 1.0 || c->draft_leniency > 1e6) {
                RAD_ERR("--draft-leniency takes a number from 1 to 1e6, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--draft-tree")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "auto")) c->draft_tree = -1;
            else if (!std::strcmp(v, "off")) c->draft_tree = 0;
            else if (!std::strcmp(v, "on")) c->draft_tree = 1;
            else { RAD_ERR("--draft-tree takes auto, on or off, not '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--draft-tree-floor")) {
            if (!(v = need(i)) || !parse_num(a.c_str(), v, &c->draft_tree_floor)) return RAD_E_INVAL;
            if (!(c->draft_tree_floor >= 0.0 && c->draft_tree_floor < 1.0)) {
                RAD_ERR("--draft-tree-floor takes a probability from 0 (off) to below 1, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--draft-tree-temp")) {
            if (!(v = need(i)) || !parse_num(a.c_str(), v, &c->draft_tree_temp)) return RAD_E_INVAL;
            if (!(c->draft_tree_temp >= 0.0 && c->draft_tree_temp <= 10.0)) {
                RAD_ERR("--draft-tree-temp takes a temperature above 0 and at most 10 (0: the "
                        "drafter's own), not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--loop-guard")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "off")) c->loop_guard = 0;
            else if (!std::strcmp(v, "escape")) c->loop_guard = 1;
            else if (!std::strcmp(v, "end_thinking")) c->loop_guard = 2;
            else { RAD_ERR("--loop-guard takes off, escape or end_thinking, not '%s'", v); return RAD_E_INVAL; }
        }
        else if (S("--draft-q-temp")) {
            if (!(v = need(i)) || !parse_num(a.c_str(), v, &c->draft_q_temp)) return RAD_E_INVAL;
            if (c->draft_q_temp <= 0.0 || c->draft_q_temp > 100.0) {
                RAD_ERR("--draft-q-temp takes a number above 0 and at most 100, not '%s'", v);
                return RAD_E_INVAL;
            }
        }
        else if (S("--draft-model")) {
            /* Refused, not ignored: separate draft models are not supported (spec §10), and the
             * drafter comes from the container (rad-convert --draft-model merges one in; an MTP
             * head inside the checkpoint needs no flag). Kept so vLLM users get a message saying
             * so. */
            if (!(v = need(i))) return RAD_E_INVAL;
            RAD_ERR("--draft-model is not implemented. This engine loads its drafter from the "
                    "model container, not from a second one: merge it at conversion time with "
                    "`rad-convert --draft-model DIR` and pass the container to --model. "
                    "An MTP head that ships inside the target checkpoint needs neither flag.");
            return RAD_E_INVAL;
        }
        else if (S("--host"))                  { if (!(v = need(i))) return RAD_E_INVAL; c->host = v; }
        else if (S("--port"))                  { if (!num(0, 65535, &c->port)) return RAD_E_INVAL; }
        else if (S("--api-key")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            /* An empty key is no key: --api-key "" or --api-key "$UNSET_VAR" must not start a
             * server that looks guarded and answers everything keyless. */
            if (!*v) { RAD_ERR("--api-key takes a non-empty key; an empty value guards nothing");
                       return RAD_E_INVAL; }
            c->api_key = v;
        }
        else if (S("--api-key-env")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!*v) { RAD_ERR("--api-key-env takes the name of an environment variable");
                       return RAD_E_INVAL; }
            const char* k = std::getenv(v);
            /* The empty --api-key refusal's sibling: a unit or compose file whose variable was
             * never set must not start a server that looks guarded and answers everything
             * keyless. The name is recorded so the config report can say where the key came
             * from without showing it. */
            if (!k || !*k) {
                RAD_ERR("--api-key-env: %s is unset or empty; refusing to serve keyless under a "
                        "guarded-looking command line", v);
                return RAD_E_INVAL;
            }
            c->api_key = k;
            c->api_key_env = v;
        }
        else if (S("--model-meta")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            const char* eq = std::strchr(v, '=');
            if (!eq || eq == v) { RAD_ERR("--model-meta takes KEY=VALUE"); return RAD_E_INVAL; }
            c->model_meta.emplace_back(std::string(v, eq), std::string(eq + 1));
        }
        else if (S("--allow-host")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!*v) { RAD_ERR("--allow-host takes a non-empty name"); return RAD_E_INVAL; }
            c->allow_hosts.emplace_back(v);
        }
        else if (S("--trusted-proxy")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!server::cidr_valid(v)) {
                RAD_ERR("--trusted-proxy takes a numeric network with a prefix length, like "
                        "127.0.0.0/8 or ::1/128 (no brackets, no bare address), got '%s'", v);
                return RAD_E_INVAL;
            }
            c->trusted_proxies.emplace_back(v);
        }
        else if (S("--disabled-model-reason")) {
            if (!(v = need(i)) || !*v) { RAD_ERR("--disabled-model-reason requires non-empty text"); return RAD_E_INVAL; }
            c->disabled_model_reason = v;
        }
        else if (S("--served-model-name")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!*v) { RAD_ERR("--served-model-name takes a non-empty name"); return RAD_E_INVAL; }
            c->served_model_name = v;
        }
        else if (S("--image-gen-max-pixels")) {
            if (!(v = need(i)) || !parse_int(a.c_str(), v, 256, INT64_MAX, &c->image_gen_max_pixels))
                return RAD_E_INVAL;
        }
        else if (S("--image-encoder-url"))      { if (!(v = need(i)) || !*v) return RAD_E_INVAL; c->image_encoder_url = v; }
        else if (S("--image-vae-url"))          { if (!(v = need(i)) || !*v) return RAD_E_INVAL; c->image_vae_url = v; }
        else if (S("--image-vae-sha256"))       { if (!(v = need(i)) || !*v) return RAD_E_INVAL; c->image_vae_sha256 = v; }
        else if (S("--lora-profile"))           { if (!(v = need(i)) || !*v) return RAD_E_INVAL; c->image_lora_profile = v; }
        else if (S("--image-edit-lora"))        { if (!(v = need(i)) || !*v) return RAD_E_INVAL; c->image_edit_lora = v; }
        else if (S("--image-edit-lora-profile")) { if (!(v = need(i)) || !*v) return RAD_E_INVAL; c->image_edit_lora_profile = v; }
        else if (S("--image-edit-reference")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "beside")) c->image_edit_reference_beside = true;
            else if (!std::strcmp(v, "aligned")) c->image_edit_reference_beside = false;
            else { RAD_ERR("--image-edit-reference takes aligned or beside"); return RAD_E_INVAL; }
        }
        else if (S("--image-decode")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "local")) c->image_decode_local = true;
            else if (!std::strcmp(v, "remote")) c->image_decode_local = false;
            else { RAD_ERR("--image-decode takes remote or local"); return RAD_E_INVAL; }
        }
        else if (S("--image-gen-stages")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::vector<gen::StageDefault> parsed;
            const std::string spec = std::string(v) == "none" ? std::string() : std::string(v);
            if (!gen::parse_stage_spec(spec, &parsed)) {
                RAD_ERR("--image-gen-stages takes SCALE:PERCENT[,...]: rising scales in (0, 1), "
                        "percentages that sum to less than 100; or `none`");
                return RAD_E_INVAL;
            }
            c->image_gen_stages = spec;
        }
        else if (S("--image-gen-stages-min-pixels")) {
            if (!(v = need(i)) || !parse_int(a.c_str(), v, 0, INT64_MAX, &c->image_gen_stages_min_pixels))
                return RAD_E_INVAL;
        }
        else if (S("--image-gen-max-refs")) {
            if (!(v = need(i)) || !parse_int(a.c_str(), v, 1, INT64_MAX, &c->image_gen_max_refs))
                return RAD_E_INVAL;
        }
        else if (S("--mm-max-patches")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "auto")) c->mm_max_patches = -1;
            else if (!parse_int(a.c_str(), v, 0, INT64_MAX, &c->mm_max_patches)) return RAD_E_INVAL;
        }
        else if (S("--reasoning-effort"))      { if (!(v = need(i))) return RAD_E_INVAL;
                                                 c->reasoning_effort = v; }
        else if (S("--reasoning-effort-map"))  {
            if (!(v = need(i))) return RAD_E_INVAL;
            const std::string all = v;
            size_t at = 0;
            while (at <= all.size()) {
                const size_t end = std::min(all.find(',', at), all.size());
                const std::string pair = all.substr(at, end - at);
                const size_t eq = pair.find('=');
                if (eq == std::string::npos || eq == 0 || eq + 1 == pair.size() ||
                    pair.find('=', eq + 1) != std::string::npos) {
                    RAD_ERR("--reasoning-effort-map takes FROM=TO pairs separated by commas, "
                            "not '%s'", pair.c_str());
                    return RAD_E_INVAL;
                }
                c->reasoning_effort_map[pair.substr(0, eq)] = pair.substr(eq + 1);
                at = end + 1;
            }
        }
        else if (S("--thinking-token-budget")) { if (!num(0, INT32_MAX, &c->thinking_token_budget)) return RAD_E_INVAL; }
        else if (S("--admission-policy")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "fair") || !std::strcmp(v, "wait")) c->admission_policy = AdmissionPolicy::Fair;
            else if (!std::strcmp(v, "reject")) c->admission_policy = AdmissionPolicy::Reject;
            else { RAD_ERR("--admission-policy takes fair (alias wait) or reject"); return RAD_E_INVAL; }
        }
        else if (S("--thinking-wrapup")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "on")) c->thinking_wrapup = true;
            else if (!std::strcmp(v, "off")) c->thinking_wrapup = false;
            else { RAD_ERR("--thinking-wrapup takes on or off"); return RAD_E_INVAL; }
        }
        else if (S("--thinking-wrapup-start")) { if (!num(1, INT32_MAX, &c->thinking_wrapup_start)) return RAD_E_INVAL; }
        else if (S("--thinking-wrapup-interval")) { if (!num(1, INT32_MAX, &c->thinking_wrapup_interval)) return RAD_E_INVAL; }
        else if (S("--generation-config"))     { if (!(v = need(i))) return RAD_E_INVAL;
                                                 c->generation_config = v; }
        else if (S("--override-chat-template")) { if (!(v = need(i))) return RAD_E_INVAL;
                                                 c->override_chat_template = v; }
        /* The range check refuses negatives, which these fields use for "not set". */
        else if (S("--temp") || S("--top-p") || S("--min-p")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            const char* field = S("--temp") ? "temperature" : S("--top-p") ? "top_p" : "min_p";
            double d = 0;
            if (!sampler_num(a.c_str(), field, v, &d)) return RAD_E_INVAL;
            (S("--temp") ? c->sample_temp : S("--top-p") ? c->sample_top_p : c->sample_min_p) = (float)d;
        }
        else if (S("--top-k"))                 { if (!(v = need(i))) return RAD_E_INVAL;
                                                 if (!sampler_int("--top-k", "top_k", v, &c->sample_top_k))
                                                     return RAD_E_INVAL; }
        else if (S("--typical-p") || S("--presence-penalty") || S("--frequency-penalty") ||
                 S("--repetition-penalty") || S("--dry-multiplier") || S("--dry-base") ||
                 S("--xtc-probability") || S("--xtc-threshold")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            struct F { const char* flag; const char* field; std::optional<float> Config::* m; };
            static const F kF[] = {
                { "--typical-p",          "typical_p",          &Config::sample_typical_p },
                { "--presence-penalty",   "presence_penalty",   &Config::sample_pres_penalty },
                { "--frequency-penalty",  "frequency_penalty",  &Config::sample_freq_penalty },
                { "--repetition-penalty", "repetition_penalty", &Config::sample_rep_penalty },
                { "--dry-multiplier",     "dry_multiplier",     &Config::sample_dry_multiplier },
                { "--dry-base",           "dry_base",           &Config::sample_dry_base },
                { "--xtc-probability",    "xtc_probability",    &Config::sample_xtc_probability },
                { "--xtc-threshold",      "xtc_threshold",      &Config::sample_xtc_threshold },
            };
            for (const F& f : kF) {
                if (!S(f.flag)) continue;
                double d = 0;
                if (!sampler_num(f.flag, f.field, v, &d)) return RAD_E_INVAL;
                c->*f.m = (float)d;
            }
        }
        else if (S("--repeat-last-n") || S("--dry-allowed-length") || S("--dry-penalty-last-n")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            const char* field = S("--repeat-last-n") ? "repeat_last_n"
                              : S("--dry-allowed-length") ? "dry_allowed_length"
                                                          : "dry_penalty_last_n";
            int n = 0;
            if (!sampler_int(a.c_str(), field, v, &n)) return RAD_E_INVAL;
            /* A DRY request with an allowed length below 1 is refused at admission, so such a
             * default would refuse every request that turns DRY on without stating one. */
            if (S("--dry-allowed-length") && n < 1) {
                RAD_ERR("--dry-allowed-length must be >= 1, not %d", n);
                return RAD_E_INVAL;
            }
            (S("--repeat-last-n") ? c->sample_penalty_last_n
             : S("--dry-allowed-length") ? c->sample_dry_allowed_length
                                         : c->sample_dry_penalty_last_n) = n;
        }
        else if (S("--dry-sequence-breakers")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            const nlohmann::json j = nlohmann::json::parse(v, nullptr, false);
            bool strings = j.is_array();
            if (strings) for (const auto& e : j) strings = strings && e.is_string();
            if (!strings) {
                RAD_ERR("--dry-sequence-breakers takes a JSON array of strings, such as "
                        "'[\"\\n\", \":\"]', not '%s'", v);
                return RAD_E_INVAL;
            }
            /* The sampler refuses more (sample/host_ref.h), so the default must not exceed it. */
            if (j.size() > kDryMaxBreakers) {
                RAD_ERR("--dry-sequence-breakers holds %zu strings; the sampler takes at most %zu",
                        j.size(), kDryMaxBreakers);
                return RAD_E_INVAL;
            }
            c->sample_dry_seq_breakers = j.get<std::vector<std::string>>();
        }
        else if (S("--default-max-tokens")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "auto")) c->default_max_tokens = 0;
            else if (!parse_int(a.c_str(), v, 1, INT32_MAX, &c->default_max_tokens)) {
                RAD_ERR("--default-max-tokens takes a token count >= 1, or auto");
                return RAD_E_INVAL;
            }
        }
        else if (S("--max-tokens-cap"))        { if (!num(0, INT32_MAX, &c->max_tokens_cap)) return RAD_E_INVAL; }
        else if (S("--max-n"))                 { if (!num(1, INT32_MAX, &c->max_n)) return RAD_E_INVAL; }
        else if (S("--max-queued-requests"))   { if (!num(1, INT32_MAX, &c->max_queued_requests)) return RAD_E_INVAL; }
        else if (S("--max-waiting-requests"))  { if (!num(0, 48, &c->max_waiting_requests)) return RAD_E_INVAL; }
        else if (S("--max-stop-strings"))      { if (!num(1, INT32_MAX, &c->max_stop_strings)) return RAD_E_INVAL; }
        else if (S("--max-stop-bytes"))        { if (!num(1, INT32_MAX, &c->max_stop_bytes)) return RAD_E_INVAL; }
        else if (S("--tool-strict-level")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v,"off") && std::strcmp(v,"function") && std::strcmp(v,"parameter")) {
                RAD_ERR("--tool-strict-level takes off, function, or parameter");
                return RAD_E_INVAL;
            }
            c->tool_strict_level = v;
        }
        else if (S("--chat-template-kwargs"))  { if (!(v = need(i)) ||
                                                     !parse_template_kwargs(v, &c->chat_template_kwargs))
                                                     return RAD_E_INVAL; }
        else if (S("--reasoning-format")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            /* The reply reader only distinguishes lifting reasoning out of content or not. */
            if (std::strcmp(v, "auto") && std::strcmp(v, "none")) {
                RAD_ERR("--reasoning-format takes auto or none, not '%s'", v);
                return RAD_E_INVAL;
            }
            c->reasoning_format = v;
        }
        else if (S("--http-threads") || S("--read-timeout") || S("--write-timeout") ||
                 S("--keep-alive-timeout") || S("--retry-after")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            /* The transport keeps at least four workers (server/http.cpp), so fewer is refused. */
            const int64_t lo = S("--http-threads") ? 4 : S("--retry-after") ? 0 : 1;
            int64_t n = 0;
            if (!parse_int(a.c_str(), v, lo, INT32_MAX, &n)) return RAD_E_INVAL;
            (S("--http-threads")    ? c->http_threads
             : S("--read-timeout")  ? c->http_read_timeout_s
             : S("--write-timeout") ? c->http_write_timeout_s
             : S("--retry-after")   ? c->retry_after_s
                                    : c->http_keep_alive_timeout_s) = (int)n;
        }
        else if (S("--max-body-mib"))          { if (!num(1, (int64_t)1 << 20, &c->http_max_body_mib)) return RAD_E_INVAL; }
        else if (S("--no-cors"))               c->cors = false;
        else if (S("--image-min-pixels") || S("--image-max-pixels") || S("--video-min-pixels") ||
                 S("--video-max-pixels") || S("--max-source-pixels")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            int64_t n = 0;
            if (!parse_int(a.c_str(), v, 1, INT64_MAX, &n)) return RAD_E_INVAL;
            (S("--image-min-pixels")   ? c->image_min_pixels
             : S("--image-max-pixels") ? c->image_max_pixels
             : S("--video-min-pixels") ? c->video_min_pixels
             : S("--video-max-pixels") ? c->video_max_pixels
                                       : c->max_source_pixels) = n;
        }
        else if (S("--video-fps")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            double d = 0;
            if (!parse_num(a.c_str(), v, &d)) return RAD_E_INVAL;
            if (!(d > 0.0)) { RAD_ERR("--video-fps must be > 0, not '%s'", v); return RAD_E_INVAL; }
            c->video_fps = d;
        }
        else if (S("--image-tokens")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            int64_t n = 0;
            if (!parse_int(a.c_str(), v, 1, INT32_MAX, &n)) return RAD_E_INVAL;
            c->image_tokens = (int32_t)n;
        }
        else if (S("--video-min-frames") || S("--video-max-frames") || S("--video-max-frame-tokens")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            int64_t n = 0;
            if (!parse_int(a.c_str(), v, S("--video-max-frame-tokens") ? 0 : 1, INT32_MAX, &n))
                return RAD_E_INVAL;
            (S("--video-min-frames")   ? c->video_min_frames
             : S("--video-max-frames") ? c->video_max_frames
                                       : c->video_max_frame_tokens) = (int32_t)n;
        }
        else if (S("--kld-record"))            { if (!(v = need(i))) return RAD_E_INVAL; c->kld_record = v; }
        else if (S("--kld-ref"))               { if (!(v = need(i))) return RAD_E_INVAL; c->kld_ref = v; }
        else if (S("--kld-corpus"))            { if (!(v = need(i))) return RAD_E_INVAL; c->kld_corpus = v; }
        else if (S("--kld-top"))               { if (!num(0, kKldTopMax, &c->kld_top)) return RAD_E_INVAL; }
        else if (S("--calib-corpus"))          { if (!(v = need(i))) return RAD_E_INVAL; c->calib_corpus = v; }
        else if (S("--calib-dir"))             { if (!(v = need(i))) return RAD_E_INVAL; c->calib_dir = v; }
        else if (S("--calib-layers")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            int lo = -1, hi = -1, used = 0;
            if (std::sscanf(v, "%d:%d%n", &lo, &hi, &used) != 2 || v[used] != '\0' || lo < 0 || hi <= lo) {
                RAD_ERR("--calib-layers takes LO:HI with 0 <= LO < HI, not '%s'", v);
                return RAD_E_INVAL;
            }
            c->calib_layer_lo = lo;
            c->calib_layer_hi = hi;
        }
        else if (S("--kld-out"))               { if (!(v = need(i))) return RAD_E_INVAL; c->kld_out = v; }
        else if (S("--kld-lora"))              { if (!(v = need(i))) return RAD_E_INVAL; c->kld_lora = v; }
        else if (S("--kld-lora-sources"))      { if (!(v = need(i))) return RAD_E_INVAL; c->kld_lora_sources = v; }
        else if (S("--debug-graph"))           { c->debug_graph = true; c->debug_selection = true; }
        else if (S("--debug-selection"))       c->debug_selection = true;
        else if (S("--debug-placement"))       c->debug_placement = true;
        else if (S("--debug-draft-oracle"))    { if (!(v = need(i))) return RAD_E_INVAL; c->debug_draft_oracle = v; }
        else if (S("--debug-accept-reference-kernels")) c->accept_reference_kernels = true;
        else if (S("--proceed-with-incompatible-configuration")) c->proceed_incompatible = true;
        else if (S("--profile-ops"))           c->profile_ops = true;
        else if (S("--expert-stats"))          { if (!(v = need(i))) return RAD_E_INVAL; c->expert_stats = v; }
        else if (S("--expert-profile"))        { if (!(v = need(i))) return RAD_E_INVAL; c->expert_profile = v; c->expert_profile_given = true; }
        else if (S("--mem-calib")) { if (!(v = need(i))) return RAD_E_INVAL; c->mem_calib = v; }
        else if (S("--mem-device")) { if (!(v = need(i))) return RAD_E_INVAL; c->mem_device = v; }
        else if (S("--mem-host-reserve-mib")) { if (!num(0, 1073741824, &c->mem_host_reserve_mib)) return RAD_E_INVAL; }
        else if (S("--mem-spill-dir")) { if (!(v = need(i))) return RAD_E_INVAL; c->mem_spill_dir = v; }
        else if (S("--mem-disk-reserve-gib")) { if (!num(0, 1048576, &c->mem_disk_reserve_gib)) return RAD_E_INVAL; }
        else if (S("--mem-claim-timeout")) { if (!num(1, 86400, &c->mem_claim_timeout_s)) return RAD_E_INVAL; }
        else if (S("--mem-kv-shadow")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "pressure") && std::strcmp(v, "always")) { RAD_ERR("--mem-kv-shadow takes pressure or always, not '%s'", v); return RAD_E_INVAL; }
            c->mem_kv_shadow = v;
        }
        else if (S("--mem-slack-idle-ms")) { if (!num(0, 86400000, &c->mem_slack_idle_ms)) return RAD_E_INVAL; }
        else if (S("--mem-store-idle-ms")) { if (!num(0, 86400000, &c->mem_store_idle_ms)) return RAD_E_INVAL; }
        else if (S("--mem-host-segment-mib")) { if (!num(1, 1048576, &c->mem_host_segment_mib)) return RAD_E_INVAL; }
        else if (S("--mem-claim-retry-ms")) { if (!num(1, 86400000, &c->mem_claim_retry_ms)) return RAD_E_INVAL; }
        else if (S("--mem-host-claim-reply-ms")) { if (!num(1, 86400000, &c->mem_host_claim_reply_ms)) return RAD_E_INVAL; }
        else if (S("--mem-host-store-reply-ms")) { if (!num(1, 86400000, &c->mem_host_store_reply_ms)) return RAD_E_INVAL; }
        else if (S("--mem-kv-park-grow-host")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (!std::strcmp(v, "on")) c->mem_kv_park_grow_host = true;
            else if (!std::strcmp(v, "off")) c->mem_kv_park_grow_host = false;
            else { RAD_ERR("--mem-kv-park-grow-host takes on or off"); return RAD_E_INVAL; }
        }
        else if (S("--mem-publish-ms")) { if (!num(1, 86400000, &c->mem_publish_ms)) return RAD_E_INVAL; }
        else if (S("--mem-reclaim-deadline-ms")) { if (!num(0, 86400000, &c->mem_reclaim_deadline_ms)) return RAD_E_INVAL; }
        else if (S("--mem-report-timeout-ms")) { if (!num(1, 86400000, &c->mem_report_timeout_ms)) return RAD_E_INVAL; }
        else if (S("--mem-kv-commit-ahead-chunks")) { if (!num(0, 1048576, &c->mem_kv_commit_ahead_chunks)) return RAD_E_INVAL; }
        else if (S("--mem-order-history")) { if (!num(1, 1048576, &c->mem_order_history)) return RAD_E_INVAL; }
        else if (S("--mem-max-body-kib")) { if (!num(1, 1048576, &c->mem_max_body_kib)) return RAD_E_INVAL; }
        else if (S("--mem-account-ms")) { if (!num(1, 86400000, &c->mem_account_ms)) return RAD_E_INVAL; }
        else if (S("--mem-probe-ms")) { if (!num(1, 86400000, &c->mem_probe_ms)) return RAD_E_INVAL; }
        else if (S("--mem-job-queue")) { if (!num(1, 1048576, &c->mem_job_queue)) return RAD_E_INVAL; }
        else if (S("--mem-report-conversations")) { if (!num(0, 1048576, &c->mem_report_conversations)) return RAD_E_INVAL; }
        else if (S("--mem-activate-hold-ms")) { if (!num(0, 86400000, &c->mem_activate_hold_ms)) return RAD_E_INVAL; }
        else if (S("--mem-weights-park")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "on") && std::strcmp(v, "off")) { RAD_ERR("--mem-weights-park takes on or off, not '%s'", v); return RAD_E_INVAL; }
            c->mem_weights_park = v;
        }
        else if (S("--mem-weights-restore-threads")) { if (!num(1, 64, &c->mem_weights_restore_threads)) return RAD_E_INVAL; }
        else if (S("--mem-weights-window-mib")) { if (!num(1, 1024, &c->mem_weights_window_mib)) return RAD_E_INVAL; }
        else if (S("--mem-weights-spill-max-gib")) { if (!num(0, INT64_MAX >> 30, &c->mem_weights_spill_max_gib)) return RAD_E_INVAL; }
        else if (S("--mem-weights-ram")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "on") && std::strcmp(v, "off")) { RAD_ERR("--mem-weights-ram takes on or off, not '%s'", v); return RAD_E_INVAL; }
            c->mem_weights_ram = !std::strcmp(v, "on");
        }
        else if (S("--mem-host-claim-min-mib")) { if (!num(1, 1 << 20, &c->mem_host_claim_min_mib)) return RAD_E_INVAL; }
        else if (S("--mem-weights-ram-streams")) { if (!num(1, 2, &c->mem_weights_ram_streams)) return RAD_E_INVAL; }
        else if (S("--mem-weights-check-ms")) { if (!num(0, 60000, &c->mem_weights_check_ms)) return RAD_E_INVAL; }
        else if (S("--mem-weights-check-rounds")) { if (!num(0, 100, &c->mem_weights_check_rounds)) return RAD_E_INVAL; }
        else if (S("--mem-arena-park") || S("--mem-cond-park") || S("--mem-gen-weights-park") ||
                 S("--mem-gen-park-state") || S("--mem-host-store-pool") || S("--mem-vram-blocks")) {
            const char* opt = argv[i];
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "on") && std::strcmp(v, "off")) { RAD_ERR("%s takes on or off, not '%s'", opt, v); return RAD_E_INVAL; }
            if (!std::strcmp(opt, "--mem-arena-park")) c->mem_arena_park = v;
            else if (!std::strcmp(opt, "--mem-cond-park")) c->mem_cond_park = v;
            else if (!std::strcmp(opt, "--mem-gen-park-state")) c->mem_gen_park_state = v;
            else if (!std::strcmp(opt, "--mem-host-store-pool")) c->mem_host_store_pool = v;
            else if (!std::strcmp(opt, "--mem-vram-blocks")) c->mem_vram_blocks = v;
            else c->mem_gen_weights_park = v;
        }
        else if (S("--mem-arena-gen-levels")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "on") && std::strcmp(v, "off")) { RAD_ERR("--mem-arena-gen-levels takes on or off, not '%s'", v); return RAD_E_INVAL; }
            c->mem_arena_gen_levels = v;
        }
        else if (S("--mem-arena-gen-buckets")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            std::vector<int64_t> px;
            if (parse_pixel_buckets(v, &px) < 0) {
                RAD_ERR("--mem-arena-gen-buckets takes ascending pixel counts of at least 256, comma-separated, not '%s'", v);
                return RAD_E_INVAL;
            }
            c->mem_arena_gen_buckets = v;
        }
        else if (S("--mem-vram-flush")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "on") && std::strcmp(v, "off")) { RAD_ERR("--mem-vram-flush takes on or off, not '%s'", v); return RAD_E_INVAL; }
            c->mem_vram_flush = v;
        }
        else if (S("--mem-vram-decommit")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "on") && std::strcmp(v, "off")) { RAD_ERR("--mem-vram-decommit takes on or off, not '%s'", v); return RAD_E_INVAL; }
            c->mem_vram_decommit = v;
        }
        else if (S("--mem-commit-settle-ms")) { if (!num(0, 10000, &c->mem_commit_settle_ms)) return RAD_E_INVAL; }
        else if (S("--mem-kv-save")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "on") && std::strcmp(v, "off") && std::strcmp(v, "always")) {
                RAD_ERR("--mem-kv-save takes off, on or always, not '%s'", v);
                return RAD_E_INVAL;
            }
            c->mem_kv_save = v;
        }
        else if (S("--mem-kv-save-budget-ms")) { if (!num(0, 600000, &c->mem_kv_save_budget_ms)) return RAD_E_INVAL; }
        else if (S("--mem-kv-save-dir")) { if (!(v = need(i))) return RAD_E_INVAL; c->mem_kv_save_dir = v; }
        else if (S("--mem-kv-save-shm-cap-mib")) { if (!num(0, 1073741824, &c->mem_kv_save_shm_cap_mib)) return RAD_E_INVAL; }
        else if (S("--mem-kv-save-max-age-s")) { if (!num(0, 31536000, &c->mem_kv_save_max_age_s)) return RAD_E_INVAL; }
        else if (S("--manager-link")) c->manager_link = true;
        else if (S("--mem-kv-hot-cache")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "on") && std::strcmp(v, "off")) { RAD_ERR("--mem-kv-hot-cache takes on or off, not '%s'", v); return RAD_E_INVAL; }
            c->mem_kv_hot_cache = !std::strcmp(v, "on");
        }
        else if (S("--mem-kv-adopt-chunks")) { if (!num(0, 4096, &c->mem_kv_adopt_chunks)) return RAD_E_INVAL; }
        else if (S("--mem-kv-chunk-mib")) { if (!num(1, 65536, &c->mem_kv_chunk_mib)) return RAD_E_INVAL; }
        else if (S("--expert-pin-top"))        {
            if (!(v = need(i))) return RAD_E_INVAL;
            char* e = nullptr;
            const double d = strtod(v, &e);
            if (e == v || *e != '\0' || d < 0.0 || d > 1.0) {
                RAD_ERR("--expert-pin-top: '%s' is not a fraction in [0, 1]", v);
                return RAD_E_INVAL;
            }
            c->expert_pin_top = (float)d;
            c->expert_pin_top_given = true;
        }
        else if (S("--draft-expert-placement")) {
            if (!(v = need(i))) return RAD_E_INVAL;
            if (std::strcmp(v, "auto") != 0 && std::strcmp(v, "host") != 0) {
                RAD_ERR("--draft-expert-placement: '%s' is not auto or host", v);
                return RAD_E_INVAL;
            }
            c->draft_expert_placement = v;
            c->draft_expert_placement_given = true;
        }
        else if (S("--live"))                  c->live_view = true;
        else {
            RAD_ERR("unknown option '%s'", a.c_str());
            return RAD_E_INVAL;
        }
        /* Record the option's source for the startup report (core/diag/diag.h), under the
         * table's spelling so aliases report as their option. */
        c->given[a] = srcs[(size_t)at];
    }

    /* Both variables are read as the tools read them (rad_home() and rad_hierarchy_from_env() in
     * tools/iface.cpp), so a plugin validated with rad-kbench or rad-tune serves the same way. Set
     * but empty is unset, as for RADIANCE_KERNELS: an empty home would load no plugin at all. */
    if (c->radiance_home.empty()) {
        const char* h = getenv("RADIANCE_HOME");
        const bool set = h && *h;
        c->radiance_home = set ? h : RAD_DEFAULT_HOME;
        if (set) c->given["--radiance-home"] = "environment (RADIANCE_HOME)";
    }
    if (c->kernel_hierarchy.empty()) {
        const char* e = getenv("RADIANCE_KERNELS");
        if (e && *e) {
            c->kernel_hierarchy = rad_split_kernel_list(e);
            c->given["--kernels"] = "environment (RADIANCE_KERNELS)";
        }
    }
    /* No built-in default, deliberately: a named library would be wrong on other cards and would
     * rank the installed one behind the reference implementation. An empty hierarchy loads every
     * library found, ordered with the reference last (core/plugin/loader.cpp). A list loads only
     * the named libraries, in its order. */
    if (!c->disabled_model_reason.empty() && c->served_model_name.empty()) {
        RAD_ERR("--disabled-model-reason requires --served-model-name");
        return RAD_E_INVAL;
    }
    if (c->mem_vram_flush == "off" && c->mem_vram_blocks == "on") {
        /* Without the flush an unmapped block's stale translation still reaches its pages, and
         * these pages are the manager's to give to another process (audit 2026-11-16 §3.3). */
        RAD_ERR("--mem-vram-flush off cannot be combined with --mem-vram-blocks on: an unmapped block would stay "
                "reachable after radiance manager gave its memory to another engine");
        return RAD_E_INVAL;
    }
    if (c->model.empty() && c->disabled_model_reason.empty()) {
        RAD_ERR("--model is required");
        return RAD_E_INVAL;
    }

    if (c->draft_ngram_max && (!c->draft_ngram_first || c->draft_ngram_max < 3 ||
        c->n_spec == 0 || c->spec_ngram > 0 || c->draft_window != DraftWindow::Fixed)) {
        RAD_ERR("--draft-ngram-max requires --draft-ngram-first on, capacity 3..63, "
                "a neural head and --draft-window fixed");
        return RAD_E_INVAL;
    }
    /* A step issued ahead is planned at the drafter's full count before the proposal exists; only
     * the CPU-first cascade stages the verify after reading it. */
    if (c->draft_tree_floor > 0 && (!c->draft_ngram_first || c->draft_tree == 0)) {
        RAD_ERR("--draft-tree-floor requires --draft-ngram-first on and a tree (--draft-tree auto or on)");
        return RAD_E_INVAL;
    }
    if (c->draft_tree_temp > 0 && c->draft_tree == 0) {
        RAD_ERR("--draft-tree-temp requires a tree (--draft-tree auto or on)");
        return RAD_E_INVAL;
    }

    /* Prompt lookup alone: the window is its K, stated once. */
    if (c->spec_ngram_min > c->spec_ngram_max) {
        RAD_ERR("--spec-ngram-min %d is longer than --spec-ngram-max %d", c->spec_ngram_min,
                c->spec_ngram_max);
        return RAD_E_INVAL;
    }
    if (c->spec_ngram > 0) {
        if (c->given.count("--num-speculative-tokens") && c->n_spec != c->spec_ngram) {
            RAD_ERR("--spec-ngram %d sets the speculative window to %d, and "
                    "--num-speculative-tokens asks for %s; give one", c->spec_ngram,
                    c->spec_ngram, c->n_spec < 0 ? "auto" : std::to_string(c->n_spec).c_str());
            return RAD_E_INVAL;
        }
        c->n_spec = c->spec_ngram;
    }

    /* KL mode: exactly one direction, each with the inputs it reads. */
    if (!c->kld_record.empty() && !c->kld_ref.empty()) {
        RAD_ERR("--kld-record writes a reference and --kld-ref scores against one; give one");
        return RAD_E_INVAL;
    }
    if (!c->kld_record.empty() && c->kld_corpus.empty()) {
        RAD_ERR("--kld-record needs --kld-corpus: the reference is recorded over a corpus");
        return RAD_E_INVAL;
    }
    if (!c->kld_ref.empty() && !c->kld_corpus.empty()) {
        RAD_ERR("--kld-ref reads its tokens from the reference, which recorded them; drop "
                "--kld-corpus");
        return RAD_E_INVAL;
    }
    if (c->calib() && c->calib_dir.empty()) {
        RAD_ERR("--calib-corpus records into --calib-dir; give one");
        return RAD_E_INVAL;
    }
    if ((!c->calib_dir.empty() || c->calib_layer_hi) && !c->calib() && c->kld_record.empty()) {
        RAD_ERR("--calib-dir and --calib-layers belong to a --calib-corpus or --kld-record run");
        return RAD_E_INVAL;
    }
    if (c->calib_layer_hi && c->calib_dir.empty()) {
        RAD_ERR("--calib-layers chooses what --calib-dir records; give one");
        return RAD_E_INVAL;
    }
    if (c->calib() && c->kld()) {
        RAD_ERR("--calib-corpus and the KL mode each replace the server; give one");
        return RAD_E_INVAL;
    }
    if (c->kld_top && c->kld_record.empty()) {
        RAD_ERR("--kld-top is how --kld-record stores a reference; --kld-ref reads the form from it");
        return RAD_E_INVAL;
    }
    if (!c->kld_out.empty() && c->kld_ref.empty()) {
        RAD_ERR("--kld-out is the --kld-ref report");
        return RAD_E_INVAL;
    }

    /* Runtime LoRA: the slot flags need slots, the named adapters must fit them, and KL mode's
     * adapter is one of them. */
    {
        const LoraConfig& L = c->lora;
        std::set<std::string> names;
        for (const auto& [name, path] : L.adapters)
            if (!names.insert(name).second) {
                RAD_ERR("--lora names the adapter '%s' twice", name.c_str());
                return RAD_E_INVAL;
            }
        const bool rank_given = c->given.count("--max-lora-rank") != 0;
        if (!L.enabled() && (rank_given || !L.targets.empty())) {
            RAD_ERR("%s sizes runtime LoRA slots, and there are none: give --lora or --max-loras",
                    rank_given ? "--max-lora-rank" : "--lora-target-modules");
            return RAD_E_INVAL;
        }
        if (!L.dir.empty()) {
            struct stat sb{};
            if (stat(L.dir.c_str(), &sb) != 0 || !S_ISDIR(sb.st_mode)) {
                RAD_ERR("--lora-dir '%s' is not a directory", L.dir.c_str());
                return RAD_E_INVAL;
            }
        }
        if (!c->kld_lora.empty() && !c->kld()) {
            RAD_ERR("--kld-lora scores through an adapter in KL mode; give --kld-record or "
                    "--kld-ref");
            return RAD_E_INVAL;
        }
        if (!c->kld_lora.empty() && !names.count(c->kld_lora)) {
            RAD_ERR("--kld-lora '%s' is not one of the adapters --lora names", c->kld_lora.c_str());
            return RAD_E_INVAL;
        }
        if (!c->kld_lora_sources.empty() && c->kld_lora.empty()) {
            RAD_ERR("--kld-lora-sources picks the documents that run through --kld-lora's adapter; "
                    "give --kld-lora");
            return RAD_E_INVAL;
        }
    }

    /* --reasoning-effort is a template variable ("none" also sets enable_thinking false), so
     * either key in --chat-template-kwargs as well would give two defaults for one setting. */
    if (!c->reasoning_effort.empty() &&
        (c->chat_template_kwargs.count("reasoning_effort") ||
         c->chat_template_kwargs.count("enable_thinking"))) {
        RAD_ERR("--reasoning-effort and a reasoning_effort or enable_thinking key in "
                "--chat-template-kwargs both set the default for thinking; give one");
        return RAD_E_INVAL;
    }
    if (c->default_max_tokens > 0 && c->max_tokens_cap > 0 &&
        c->default_max_tokens > c->max_tokens_cap) {
        RAD_ERR("--default-max-tokens %lld is above --max-tokens-cap %lld, so no request could be "
                "served at the default", (long long)c->default_max_tokens,
                (long long)c->max_tokens_cap);
        return RAD_E_INVAL;
    }
    /* A request's choices must all fit the queue, else it is always 429. The defaults always fit,
     * so this is checked only when one was given. */
    if (c->max_n > 0 || c->max_queued_requests > 0) {
        const int64_t n = c->max_n > 0 ? c->max_n : std::max<int64_t>(8, c->max_seqs);
        const int64_t q = c->max_queued_requests > 0 ? c->max_queued_requests : c->max_seqs * 8;
        if (n > q) {
            RAD_ERR("--max-n %lld is above the %lld requests the queue admits "
                    "(--max-queued-requests), so a request asking for it could never be admitted",
                    (long long)n, (long long)q);
            return RAD_E_INVAL;
        }
    }
    if (c->image_min_pixels && c->image_max_pixels && *c->image_min_pixels > *c->image_max_pixels) {
        RAD_ERR("--image-min-pixels is above --image-max-pixels"); return RAD_E_INVAL; }
    if (c->video_min_pixels && c->video_max_pixels && *c->video_min_pixels > *c->video_max_pixels) {
        RAD_ERR("--video-min-pixels is above --video-max-pixels"); return RAD_E_INVAL; }
    if (c->video_min_frames && c->video_max_frames && *c->video_min_frames > *c->video_max_frames) {
        RAD_ERR("--video-min-frames is above --video-max-frames"); return RAD_E_INVAL; }

    if (c->critic_concurrency > 0) {
        if (c->max_seqs > INT64_MAX - c->critic_concurrency ||
            c->critic_queue_depth < c->critic_concurrency) {
            RAD_ERR("critic reservation exceeds sequence capacity or its own queue depth");
            return RAD_E_INVAL;
        }
        c->normal_max_seqs = c->max_seqs;
        c->max_seqs += c->critic_concurrency;
    }

    return RAD_OK;
}

const char* attn_prefill_fp8_name(int bits) {
    switch (bits) {
        case 0:                                   return "off";
        case RAD_ATTN_FP8_QK:                     return "qk";
        case RAD_ATTN_FP8_PV:                     return "pv";
        case RAD_ATTN_FP8_QK | RAD_ATTN_FP8_PV:  return "both";
    }
    return "?";
}

/* ------------------------------------------------------------------ the startup report's rows */
namespace {

std::string onoff(bool b) { return b ? "on" : "off"; }
std::string num(int64_t v) { return std::to_string(v); }
std::string or_none(const std::string& s, const char* none) { return s.empty() ? std::string(none) : s; }
std::string fnum(double v) {
    char b[48];
    snprintf(b, sizeof b, "%g", v);
    return b;
}
template <class T>
std::string opt(const std::optional<T>& v, const char* unset) {
    if (!v) return unset;
    if constexpr (std::is_floating_point_v<T>) return fnum((double)*v);
    else return std::to_string(*v);
}
std::string joined(const std::map<std::string, std::string>& m, const char* sep) {
    std::string s;
    for (const auto& [k, v] : m) s += (s.empty() ? "" : ",") + k + sep + v;
    return s.empty() ? "none" : s;
}

using Show = std::string (*)(const Config&);
struct ShowRow { const char* flag; Show show; };

/* How each option's value is shown, one entry per option of the table above. config_rows walks
 * the table, so a missing entry shows "(not shown)" and fails diag_test. Sentinels for "resolved
 * at startup" (-1, 0, empty) are shown by meaning; the engine's decisions replace them. */
const ShowRow kShow[] = {
    { "--model",              [](const Config& c) { return c.model; } },
    { "--esrgan-host",        [](const Config& c) { return onoff(c.esrgan_host); } },
    { "--config",             [](const Config& c) { return or_none(c.config_file, "none"); } },
    { "--no-config",          [](const Config& c) { return onoff(c.config_file.empty()); } },
    { "--print-config",       [](const Config& c) { return onoff(c.print_config); } },
    { "--log-level",          [](const Config&) {
          static const char* const kNames[] = {"error", "warn", "info", "debug", "trace"};
          return std::string(kNames[(int)log_level()]); } },
    { "--download-dir",       [](const Config& c) { return or_none(c.download_dir, "the XDG cache (~/.cache/radiance/hf)"); } },
    { "--model-revision",     [](const Config& c) { return or_none(c.model_revision, "the repo's main branch"); } },
    { "--radiance-home",      [](const Config& c) { return c.radiance_home; } },
    { "--kernels",            [](const Config& c) {
          std::string s;
          for (const std::string& k : c.kernel_hierarchy) s += (s.empty() ? "" : ",") + k;
          return or_none(s, "every library found"); } },
    { "--tp",                 [](const Config& c) { return num(c.tp); } },
    { "--tp-wire",            [](const Config& c) { return std::string(c.tp_wire_exact ? "exact" : "wht6"); } },
    { "--tp-attn-split",      [](const Config& c) { return std::string(c.tp_attn_rows ? "rows" : "heads"); } },
    { "--weight-prefetch",    [](const Config& c) { return onoff(c.weight_prefetch); } },
    { "--chain-launches",     [](const Config& c) {
          return std::string(c.chain_launches > 0 ? "on" : c.chain_launches == 0 ? "off" : "auto"); } },
    { "--tp-wire-min-kb",     [](const Config& c) { return num(c.tp_wire_min_kb); } },
    { "--p2p",                [](const Config& c) {
          return std::string(c.p2p == RAD_P2P_ON ? "on" : c.p2p == RAD_P2P_OFF ? "off" : "auto"); } },
    { "--max-num-batched-tokens", [](const Config& c) { return num(c.max_tok); } },
    { "--busy-prefill-chunk", [](const Config& c) {
          return c.busy_prefill_chunk < 0 ? std::string("auto")
               : c.busy_prefill_chunk == 0 ? std::string("off") : num(c.busy_prefill_chunk); } },
    { "--prefill-interleave", [](const Config& c) {
          return c.prefill_interleave > 0 ? num(c.prefill_interleave)
               : c.prefill_interleave < 0 ? "auto:" + std::to_string(c.prefill_interleave_share)
                                          : std::string("off"); } },
    { "--preempt-wait-ms",    [](const Config& c) { return num(c.preempt_wait_ms); } },
    { "--max-num-seqs",       [](const Config& c) { return num(c.normal_max_seqs > 0 ? c.normal_max_seqs : c.max_seqs); } },
    { "--critic-concurrency", [](const Config& c) { return num(c.critic_concurrency); } },
    { "--critic-queue-depth", [](const Config& c) { return num(c.critic_queue_depth); } },
    { "--max-model-len",      [](const Config& c) {
          return c.max_ctx ? num(c.max_ctx) : std::string("0 (the model's training context)"); } },
    { "--rope-scaling",       [](const Config& c) { return or_none(c.rope_scaling, "the checkpoint's own"); } },
    { "--vram-reserve-mib",   [](const Config& c) { return num(c.gpu_headroom_mib); } },
    { "--kv-cache-dtype",     [](const Config& c) { return c.kv_cache_dtype; } },
    { "--state-cache-dtype",  [](const Config& c) { return c.state_cache_dtype; } },
    { "--attn-prefill-fp8",   [](const Config& c) {
          return std::string(attn_prefill_fp8_name(c.attn_prefill_fp8)); } },
    { "--kv-resident",        [](const Config& c) {
          return c.kv_resident > 0 ? num(c.kv_resident) : std::string("0 (off)"); } },
    { "--host-pool-mib",      [](const Config& c) { return num(c.host_pool_mib); } },
    { "--embedding-placement", [](const Config& c) { return std::string(table_placement_name(c.embedding_placement)); } },
    { "--ngram-placement",    [](const Config& c) {
          std::string v = table_placement_name(c.ngram_placement);
          const std::string& dir = c.ngram_share_dir.empty() ? c.ngram_disk_dir : c.ngram_share_dir;
          return dir.empty() ? v : v + "=" + dir; } },
    { "--vision-tower-placement", [](const Config& c) { return std::string(table_placement_name(c.tower_placement)); } },
    { "--weights-disk-tier",  [](const Config& c) { return onoff(c.weights_disk_tier); } },
    { "--layout-cache",       [](const Config& c) {
          return c.layout_cache_dir.empty() ? c.layout_cache : c.layout_cache + "=" + c.layout_cache_dir; } },
    { "--layout-cache-max-gib", [](const Config& c) {
          return c.layout_cache_max_gib < 0 ? std::string("default") : num(c.layout_cache_max_gib); } },
    { "--prefix-cache-ttl",   [](const Config& c) {
          return c.prefix_cache_ttl ? num(c.prefix_cache_ttl) + " s" : std::string("0 (never)"); } },
    { "--lora",               [](const Config& c) {
          std::string o;
          for (const auto& [n, p] : c.lora.adapters) o += (o.empty() ? "" : ", ") + n + "=" + p;
          return o.empty() ? std::string("none") : o; } },
    { "--lora-dir",           [](const Config& c) {
          return c.lora.dir.empty() ? std::string("none") : c.lora.dir; } },
    { "--lora-conf",          [](const Config& c) {
          return c.lora.conf.empty() ? std::string("none") : c.lora.conf; } },
    { "--lora-conf-model",    [](const Config& c) {
          return c.lora_conf_model.empty() ? std::string("the served name") : c.lora_conf_model; } },
    { "--max-loras",          [](const Config& c) {
          return c.lora.enabled() ? num(c.lora.slots()) : std::string("0 (off)"); } },
    { "--lora-conf-errors",   [](const Config& c) { return std::string(c.lora.conf_exit ? "exit" : "keep"); } },
    { "--lora-fast",          [](const Config& c) { return std::string(c.lora.fast ? "on" : "off"); } },
    { "--resize-fma",         [](const Config& c) { return onoff(c.resize_fma); } },
    { "--max-lora-rank",      [](const Config& c) {
          return c.lora.max_rank > 0 ? num(c.lora.max_rank) : std::string("auto (16 text, 64 generator)"); } },
    { "--lora-target-modules", [](const Config& c) {
          std::string o;
          for (const std::string& t : c.lora.targets) o += (o.empty() ? "" : ",") + t;
          return o.empty() ? std::string(c.lora.enabled() ? "the adapters' own" : "-") : o; } },
    { "--placement",          [](const Config& c) { return c.placement; } },
    { "--control-vector",     [](const Config& c) { return c.control_vector; } },
    { "--deterministic",      [](const Config& c) { return onoff(c.deterministic); } },
    { "--checkpoint-interval", [](const Config& c) { return num(c.checkpoint_interval); } },
    { "--prefill-span",       [](const Config& c) { return num(c.prefill_span); } },
    { "--checkpoint-slots",   [](const Config& c) {
          return c.checkpoint_slots < 0 ? std::string("auto") : num(c.checkpoint_slots); } },
    { "--no-prefix-cache",    [](const Config& c) {
          return std::string(c.prefix_cache ? "not given: prefix caching on" : "prefix caching off"); } },
    { "--prefix-resume",      [](const Config& c) {
          return std::string(c.prefix_exact ? "exact" : "nearest"); } },
    { "--checkpoint-policy",  [](const Config& c) { return c.checkpoint_policy; } },
    { "--checkpoint-turn-ring", [](const Config& c) { return num(c.checkpoint_turn_ring); } },
    { "--num-speculative-tokens", [](const Config& c) { return c.n_spec < 0 ? std::string("auto") : num(c.n_spec); } },
    { "--spec-ngram",         [](const Config& c) {
          return c.spec_ngram > 0 ? num(c.spec_ngram) : std::string("0 (off)"); } },
    { "--spec-ngram-min",     [](const Config& c) { return num(c.spec_ngram_min); } },
    { "--spec-ngram-max",     [](const Config& c) { return num(c.spec_ngram_max); } },
    { "--draft-window",       [](const Config& c) { return std::string(draft_window_name(c.draft_window)); } },
    { "--draft-ngram-max",    [](const Config& c) { return num(c.draft_ngram_max); } },
    { "--draft-ngram-first",  [](const Config& c) { return onoff(c.draft_ngram_first); } },
    { "--draft-short-from",   [](const Config& c) {
          return c.draft_short_from < 0 ? std::string("auto")
               : c.draft_short_from > 0 ? num(c.draft_short_from) : std::string("0 (never)"); } },
    { "--draft-coupling",     [](const Config& c) { return onoff(c.draft_coupling); } },
    { "--draft-leniency",     [](const Config& c) { return std::to_string(c.draft_leniency); } },
    { "--draft-tree",         [](const Config& c) {
          return std::string(c.draft_tree > 0 ? "on" : c.draft_tree == 0 ? "off" : "auto"); } },
    { "--draft-tree-floor",   [](const Config& c) {
          return c.draft_tree_floor > 0 ? std::to_string(c.draft_tree_floor) : std::string("0 (off)"); } },
    { "--draft-tree-temp",    [](const Config& c) {
          return c.draft_tree_temp > 0 ? std::to_string(c.draft_tree_temp) : std::string("drafter's own"); } },
    { "--loop-guard",         [](const Config& c) {
          return std::string(c.loop_guard == 2 ? "end_thinking" : c.loop_guard == 1 ? "escape" : "off"); } },
    { "--draft-q-temp",       [](const Config& c) {
          return c.draft_q_temp > 0 ? std::to_string(c.draft_q_temp) : std::string("plugin default"); } },
    { "--draft-model",        [](const Config&) { return std::string("not implemented (the container's own drafter)"); } },
    { "--host",               [](const Config& c) { return c.host; } },
    { "--tool-strict-level",  [](const Config& c) { return c.tool_strict_level; } },
    { "--port",               [](const Config& c) { return num(c.port); } },
    /* Never print the secret, only whether it is set. */
    { "--api-key",            [](const Config& c) { return std::string(c.api_key.empty() ? "not set" : "set"); } },
    { "--api-key-env",        [](const Config& c) { return or_none(c.api_key_env, "not used"); } },
    { "--model-meta",         [](const Config& c) {
          std::string o;
          for (const auto& kv : c.model_meta) o += (o.empty() ? "" : ",") + kv.first + "=" + kv.second;
          return o.empty() ? std::string("the container's metadata as stored") : o; } },
    { "--allow-host",         [](const Config& c) {
          std::string o;
          for (const std::string& h : c.allow_hosts) o += (o.empty() ? "" : ",") + h;
          return o.empty() ? std::string("the loopback names only") : o; } },
    { "--trusted-proxy",      [](const Config& c) {
          std::string o;
          for (const std::string& p : c.trusted_proxies) o += (o.empty() ? "" : ",") + p;
          return o.empty() ? std::string("no socket vouches for a caller") : o; } },
    { "--disabled-model-reason", [](const Config& c) { return or_none(c.disabled_model_reason, "off"); } },
    { "--served-model-name",  [](const Config& c) { return or_none(c.served_model_name, "the container's name"); } },
    { "--mm-max-patches",     [](const Config& c) { return c.mm_max_patches < 0 ? std::string("auto") : num(c.mm_max_patches); } },
    { "--image-gen-max-pixels", [](const Config& c) { return c.image_gen_max_pixels > 0 ? num(c.image_gen_max_pixels) : std::string("the model's"); } },
    { "--image-encoder-url", [](const Config& c) { return or_none(c.image_encoder_url, "local auxiliaries"); } },
    { "--image-vae-url", [](const Config& c) { return or_none(c.image_vae_url, "none"); } },
    { "--image-vae-sha256", [](const Config& c) { return or_none(c.image_vae_sha256, "none"); } },
    { "--lora-profile", [](const Config& c) { return or_none(c.image_lora_profile, "none"); } },
    { "--image-edit-lora", [](const Config& c) { return or_none(c.image_edit_lora, "none"); } },
    { "--image-edit-lora-profile", [](const Config& c) { return or_none(c.image_edit_lora_profile, "none"); } },
    { "--image-edit-reference", [](const Config& c) { return std::string(c.image_edit_reference_beside ? "beside" : "aligned"); } },
    { "--image-decode", [](const Config& c) { return std::string(c.image_decode_local ? "local" : "remote"); } },
    { "--image-gen-stages", [](const Config& c) { return or_none(c.image_gen_stages, "none"); } },
    { "--image-gen-stages-min-pixels", [](const Config& c) { return num(c.image_gen_stages_min_pixels); } },
    { "--image-gen-max-refs", [](const Config& c) { return c.image_gen_max_refs > 0 ? num(c.image_gen_max_refs) : std::string("the model's"); } },
    { "--generation-config",  [](const Config& c) { return or_none(c.generation_config, "none"); } },
    { "--override-chat-template", [](const Config& c) { return or_none(c.override_chat_template, "none (the container's)"); } },
    { "--temp",               [](const Config& c) { return c.sample_temp < 0 ? std::string("unset") : fnum(c.sample_temp); } },
    { "--top-k",              [](const Config& c) { return c.sample_top_k < 0 ? std::string("unset") : num(c.sample_top_k); } },
    { "--top-p",              [](const Config& c) { return c.sample_top_p < 0 ? std::string("unset") : fnum(c.sample_top_p); } },
    { "--min-p",              [](const Config& c) { return c.sample_min_p < 0 ? std::string("unset") : fnum(c.sample_min_p); } },
    { "--reasoning-effort",   [](const Config& c) { return or_none(c.reasoning_effort, "the template's default"); } },
    { "--reasoning-effort-map", [](const Config& c) { return joined(c.reasoning_effort_map, "="); } },
    { "--thinking-token-budget", [](const Config& c) {
          return c.thinking_token_budget < 0 ? std::string("none") : num(c.thinking_token_budget); } },
    { "--admission-policy", [](const Config& c) { return std::string(admission_policy_name(c.admission_policy)); } },
    { "--thinking-wrapup", [](const Config& c) { return onoff(c.thinking_wrapup); } },
    { "--thinking-wrapup-start", [](const Config& c) { return num(c.thinking_wrapup_start); } },
    { "--thinking-wrapup-interval", [](const Config& c) { return num(c.thinking_wrapup_interval); } },
    { "--typical-p",          [](const Config& c) { return opt(c.sample_typical_p, "the request default"); } },
    { "--presence-penalty",   [](const Config& c) { return opt(c.sample_pres_penalty, "the request default"); } },
    { "--frequency-penalty",  [](const Config& c) { return opt(c.sample_freq_penalty, "the request default"); } },
    { "--repetition-penalty", [](const Config& c) { return opt(c.sample_rep_penalty, "the request default"); } },
    { "--repeat-last-n",      [](const Config& c) { return opt(c.sample_penalty_last_n, "the request default"); } },
    { "--dry-multiplier",     [](const Config& c) { return opt(c.sample_dry_multiplier, "the request default"); } },
    { "--dry-base",           [](const Config& c) { return opt(c.sample_dry_base, "the request default"); } },
    { "--dry-allowed-length", [](const Config& c) { return opt(c.sample_dry_allowed_length, "the request default"); } },
    { "--dry-penalty-last-n", [](const Config& c) { return opt(c.sample_dry_penalty_last_n, "the request default"); } },
    { "--dry-sequence-breakers", [](const Config& c) {
          /* Invalid UTF-8 is replaced, not thrown on: these strings come from outside. */
          return c.sample_dry_seq_breakers
                     ? nlohmann::json(*c.sample_dry_seq_breakers)
                           .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace)
                     : std::string("the request default"); } },
    { "--xtc-probability",    [](const Config& c) { return opt(c.sample_xtc_probability, "the request default"); } },
    { "--xtc-threshold",      [](const Config& c) { return opt(c.sample_xtc_threshold, "the request default"); } },
    { "--default-max-tokens", [](const Config& c) {
          return c.default_max_tokens > 0 ? num(c.default_max_tokens)
                                          : std::string("auto (what the context leaves after the prompt)"); } },
    { "--max-tokens-cap",     [](const Config& c) { return c.max_tokens_cap > 0 ? num(c.max_tokens_cap) : std::string("none"); } },
    { "--max-n",              [](const Config& c) {
          return c.max_n > 0 ? num(c.max_n)
                             : std::string("auto (the larger of 8 and --max-num-seqs)"); } },
    { "--max-queued-requests", [](const Config& c) {
          return c.max_queued_requests > 0 ? num(c.max_queued_requests)
                                           : std::string("auto (8 x --max-num-seqs)"); } },
    { "--max-waiting-requests", [](const Config& c) { return num(c.max_waiting_requests); } },
    { "--max-stop-strings",   [](const Config& c) { return num(c.max_stop_strings); } },
    { "--max-stop-bytes",     [](const Config& c) { return num(c.max_stop_bytes); } },
    { "--chat-template-kwargs", [](const Config& c) { return joined(c.chat_template_kwargs, "="); } },
    { "--reasoning-format",   [](const Config& c) { return c.reasoning_format; } },
    { "--http-threads",       [](const Config& c) {
          return c.http_threads > 0 ? num(c.http_threads)
                                    : std::string("auto (one a hardware thread, at least 4)"); } },
    { "--read-timeout",       [](const Config& c) { return num(c.http_read_timeout_s) + " s"; } },
    { "--write-timeout",      [](const Config& c) { return num(c.http_write_timeout_s) + " s"; } },
    { "--keep-alive-timeout", [](const Config& c) { return num(c.http_keep_alive_timeout_s) + " s"; } },
    { "--max-body-mib",       [](const Config& c) { return num(c.http_max_body_mib); } },
    { "--retry-after",        [](const Config& c) { return num(c.retry_after_s) + " s"; } },
    { "--no-cors",            [](const Config& c) {
          return std::string(c.cors ? "not given: CORS headers sent" : "no CORS headers"); } },
    { "--image-min-pixels",   [](const Config& c) { return opt(c.image_min_pixels, "the container's"); } },
    { "--image-max-pixels",   [](const Config& c) { return opt(c.image_max_pixels, "the container's"); } },
    { "--video-min-pixels",   [](const Config& c) { return opt(c.video_min_pixels, "the container's"); } },
    { "--video-max-pixels",   [](const Config& c) { return opt(c.video_max_pixels, "the container's"); } },
    { "--video-fps",          [](const Config& c) { return opt(c.video_fps, "the container's"); } },
    { "--video-min-frames",   [](const Config& c) { return opt(c.video_min_frames, "the container's"); } },
    { "--video-max-frames",   [](const Config& c) { return opt(c.video_max_frames, "the container's"); } },
    { "--video-max-frame-tokens", [](const Config& c) { return opt(c.video_max_frame_tokens, "the container's"); } },
    { "--image-tokens",       [](const Config& c) { return opt(c.image_tokens, "the container's"); } },
    { "--max-source-pixels",  [](const Config& c) { return opt(c.max_source_pixels, "67108864"); } },
    { "--kld-record",         [](const Config& c) { return or_none(c.kld_record, "none"); } },
    { "--kld-ref",            [](const Config& c) { return or_none(c.kld_ref, "none"); } },
    { "--kld-corpus",         [](const Config& c) { return or_none(c.kld_corpus, "none"); } },
    { "--kld-top",            [](const Config& c) { return c.kld_top ? num(c.kld_top) : std::string("0 (the whole vocabulary)"); } },
    { "--calib-corpus",       [](const Config& c) { return or_none(c.calib_corpus, "none"); } },
    { "--calib-dir",          [](const Config& c) { return or_none(c.calib_dir, "none"); } },
    { "--calib-layers",       [](const Config& c) { return c.calib_layer_hi ? num(c.calib_layer_lo) + ":" + num(c.calib_layer_hi) : std::string("every layer"); } },
    { "--kld-out",            [](const Config& c) { return or_none(c.kld_out, "none"); } },
    { "--kld-lora",           [](const Config& c) { return or_none(c.kld_lora, "none (the base)"); } },
    { "--kld-lora-sources",   [](const Config& c) { return or_none(c.kld_lora_sources, "every document"); } },
    { "--debug-graph",        [](const Config& c) { return onoff(c.debug_graph); } },
    { "--debug-selection",    [](const Config& c) { return onoff(c.debug_selection); } },
    { "--debug-placement",    [](const Config& c) { return onoff(c.debug_placement); } },
    { "--debug-draft-oracle", [](const Config& c) { return or_none(c.debug_draft_oracle, "none"); } },
    { "--debug-accept-reference-kernels", [](const Config& c) { return onoff(c.accept_reference_kernels); } },
    { "--proceed-with-incompatible-configuration", [](const Config& c) { return onoff(c.proceed_incompatible); } },
    { "--profile-ops",        [](const Config& c) { return onoff(c.profile_ops); } },
    { "--expert-stats",       [](const Config& c) { return or_none(c.expert_stats, "off"); } },
    { "--expert-profile",     [](const Config& c) { return or_none(c.expert_profile, "off"); } },
    { "--expert-pin-top",     [](const Config& c) { return fmt("%.4g", c.expert_pin_top); } },
    { "--draft-expert-placement", [](const Config& c) { return c.draft_expert_placement; } },
    { "--mem-calib", [](const Config& c) { return c.mem_calib; } },
    { "--mem-device", [](const Config& c) { return or_none(c.mem_device, "the first card"); } },
    { "--mem-host-reserve-mib", [](const Config& c) { return num(c.mem_host_reserve_mib) + " MiB"; } },
    { "--mem-spill-dir", [](const Config& c) { return c.mem_spill_dir; } },
    { "--mem-disk-reserve-gib", [](const Config& c) { return num(c.mem_disk_reserve_gib) + " GiB"; } },
    { "--mem-claim-timeout", [](const Config& c) { return num(c.mem_claim_timeout_s) + " s"; } },
    { "--mem-kv-shadow", [](const Config& c) { return c.mem_kv_shadow; } },
    { "--mem-slack-idle-ms", [](const Config& c) { return num(c.mem_slack_idle_ms) + " ms"; } },
    { "--mem-store-idle-ms", [](const Config& c) { return num(c.mem_store_idle_ms) + " ms"; } },
    { "--mem-host-segment-mib", [](const Config& c) { return num(c.mem_host_segment_mib) + " MiB"; } },
    { "--mem-claim-retry-ms", [](const Config& c) { return num(c.mem_claim_retry_ms) + " ms"; } },
    { "--mem-host-claim-reply-ms", [](const Config& c) { return num(c.mem_host_claim_reply_ms) + " ms"; } },
    { "--mem-host-store-reply-ms", [](const Config& c) { return num(c.mem_host_store_reply_ms) + " ms"; } },
    { "--mem-kv-park-grow-host", [](const Config& c) { return std::string(c.mem_kv_park_grow_host ? "on" : "off"); } },
    { "--mem-publish-ms", [](const Config& c) { return num(c.mem_publish_ms) + " ms"; } },
    { "--mem-reclaim-deadline-ms", [](const Config& c) { return num(c.mem_reclaim_deadline_ms) + " ms"; } },
    { "--mem-report-timeout-ms", [](const Config& c) { return num(c.mem_report_timeout_ms) + " ms"; } },
    { "--mem-kv-commit-ahead-chunks", [](const Config& c) { return num(c.mem_kv_commit_ahead_chunks); } },
    { "--mem-order-history", [](const Config& c) { return num(c.mem_order_history); } },
    { "--mem-max-body-kib", [](const Config& c) { return num(c.mem_max_body_kib) + " KiB"; } },
    { "--mem-account-ms", [](const Config& c) { return num(c.mem_account_ms) + " ms"; } },
    { "--mem-probe-ms", [](const Config& c) { return num(c.mem_probe_ms) + " ms"; } },
    { "--mem-job-queue", [](const Config& c) { return num(c.mem_job_queue); } },
    { "--mem-report-conversations", [](const Config& c) { return num(c.mem_report_conversations); } },
    { "--mem-activate-hold-ms", [](const Config& c) { return num(c.mem_activate_hold_ms); } },
    { "--mem-weights-park", [](const Config& c) { return c.mem_weights_park; } },
    { "--mem-weights-restore-threads", [](const Config& c) { return num(c.mem_weights_restore_threads); } },
    { "--mem-weights-window-mib", [](const Config& c) { return num(c.mem_weights_window_mib); } },
    { "--mem-weights-spill-max-gib", [](const Config& c) { return num(c.mem_weights_spill_max_gib); } },
    { "--mem-weights-ram", [](const Config& c) { return onoff(c.mem_weights_ram); } },
    { "--mem-weights-ram-streams", [](const Config& c) { return num(c.mem_weights_ram_streams); } },
    { "--mem-host-claim-min-mib", [](const Config& c) { return num(c.mem_host_claim_min_mib); } },
    { "--mem-arena-park", [](const Config& c) { return c.mem_arena_park; } },
    { "--mem-cond-park", [](const Config& c) { return c.mem_cond_park; } },
    { "--mem-gen-park-state", [](const Config& c) { return c.mem_gen_park_state; } },
    { "--mem-host-store-pool", [](const Config& c) { return c.mem_host_store_pool; } },
    { "--mem-vram-blocks", [](const Config& c) { return c.mem_vram_blocks; } },
    { "--mem-gen-weights-park", [](const Config& c) { return c.mem_gen_weights_park; } },
    { "--mem-arena-gen-levels", [](const Config& c) { return c.mem_arena_gen_levels; } },
    { "--mem-arena-gen-buckets", [](const Config& c) { return c.mem_arena_gen_buckets; } },
    { "--mem-vram-flush", [](const Config& c) { return c.mem_vram_flush; } },
    { "--mem-vram-decommit", [](const Config& c) { return c.mem_vram_decommit; } },
    { "--mem-commit-settle-ms", [](const Config& c) { return num(c.mem_commit_settle_ms); } },
    { "--mem-kv-save", [](const Config& c) { return c.mem_kv_save; } },
    { "--mem-kv-save-budget-ms", [](const Config& c) { return num(c.mem_kv_save_budget_ms); } },
    { "--mem-kv-save-dir", [](const Config& c) { return c.mem_kv_save_dir; } },
    { "--mem-kv-save-shm-cap-mib", [](const Config& c) { return num(c.mem_kv_save_shm_cap_mib) + " MiB"; } },
    { "--mem-kv-save-max-age-s", [](const Config& c) { return num(c.mem_kv_save_max_age_s); } },
    { "--manager-link", [](const Config& c) { return onoff(c.manager_link); } },
    { "--mem-kv-hot-cache", [](const Config& c) { return onoff(c.mem_kv_hot_cache); } },
    { "--mem-kv-adopt-chunks", [](const Config& c) { return num(c.mem_kv_adopt_chunks); } },
    { "--mem-kv-chunk-mib", [](const Config& c) { return num(c.mem_kv_chunk_mib); } },
    { "--mem-weights-check-ms", [](const Config& c) { return num(c.mem_weights_check_ms); } },
    { "--mem-weights-check-rounds", [](const Config& c) { return num(c.mem_weights_check_rounds); } },
    { "--live",               [](const Config& c) { return onoff(c.live_view); } },
    { "-v",                   [](const Config& c) { return onoff(c.given.count("-v") > 0); } },
    { "-vv",                  [](const Config& c) { return onoff(c.given.count("-vv") > 0); } },
};

}  /* namespace */

namespace diag {

std::vector<ConfigRow> config_rows(const Config& c) {
    std::vector<ConfigRow> out;
    for (const Flag& f : g_flags) {
        /* --help is not a setting. */
        if (!std::strcmp(f.name, "--help")) continue;
        ConfigRow r;
        r.flag = f.name;
        r.value = "(not shown)";
        for (const ShowRow& s : kShow)
            if (!std::strcmp(s.flag, f.name)) { r.value = s.show(c); break; }
        auto g = c.given.find(f.name);
        r.source = g != c.given.end() ? g->second : "default";
        out.push_back(std::move(r));
    }
    return out;
}

std::vector<std::string> config_option_names() {
    std::vector<std::string> out;
    for (const Flag& f : g_flags)
        if (std::strcmp(f.name, "--help")) out.push_back(f.name);
    return out;
}

}  /* namespace diag */

}  /* namespace rad */
