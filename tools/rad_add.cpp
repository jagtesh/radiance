/* rad-add -- append weights to an existing .rad container, in place.
 *
 *   rad-add <model.rad> --add weights.safetensors [--layer N] [--add ... [--layer N]]...
 *           [--set KEY=VALUE]...
 *
 * Every tensor of each safetensors file becomes a weight of the container under its own name, in
 * the file's dtype (bf16 or f32) and shape, in the movement group of the `--layer` after it. The container's own
 * weights stay where they are (RadWriter::begin_append); its metadata, vocab section and profile
 * are carried over, and `--set` adds or replaces string metadata. `<model.rad>.pre-append` keeps
 * the old header to go back.
 *
 * For a release whose parts ship apart from the container's checkpoint: a VAE decoder added to a
 * Krea 2 container (scripts/add-vae-decoder.py writes the safetensors with the plugin's names).
 * The container must have no other user while its header is being replaced.
 */
#include "format/radfile.h"
#include "format/safetensors.h"
#include "rad_core.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace rad;

static int usage() {
    std::fprintf(stderr, "usage: rad-add <model.rad> --add weights.safetensors [--layer N] "
                         "[--add ... [--layer N]]... [--set KEY=VALUE]...\n");
    return 2;
}

int main(int argc, char** argv) {
    std::string model;
    struct Part { std::string path; int layer = -1; };
    std::vector<Part> parts;
    std::map<std::string, std::string> set;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        if (a == "--add") { const char* v = need(); if (!v) return usage(); parts.push_back({v, -1}); }
        else if (a == "--layer") {
            const char* v = need();
            if (!v || parts.empty()) return usage();
            parts.back().layer = std::atoi(v);
        }
        else if (a == "--set") {
            const char* v = need();
            const char* eq = v ? std::strchr(v, '=') : nullptr;
            if (!eq || eq == v) return usage();
            set[std::string(v, eq)] = eq + 1;
        }
        else if (!a.empty() && a[0] == '-') return usage();
        else if (model.empty()) model = a;
        else return usage();
    }
    if (model.empty() || parts.empty()) return usage();

    RadFile old;
    if (old.open(model.c_str()) < 0) return 1;
    std::vector<std::unique_ptr<SafeTensorsFile>> files;
    for (const Part& part : parts) {
        files.push_back(std::make_unique<SafeTensorsFile>());
        if (files.back()->open(part.path) < 0) return 1;
    }
    for (const auto& st : files)
    for (const StTensor& t : st->tensors()) {
        /* u8 and i8 carry packed codes and their exponents (gemm_int4), stored as they are. */
        if (t.dtype != RAD_BF16 && t.dtype != RAD_F32 && t.dtype != RAD_U8 && t.dtype != RAD_I8) {
            std::fprintf(stderr, "rad-add: %s is %s; bf16, f32, u8 or i8 only\n", t.name.c_str(), t.dtype_str.c_str());
            return 1;
        }
        if (t.shape.empty() || t.shape.size() > RAD_MAX_RANK) {
            std::fprintf(stderr, "rad-add: %s has rank %zu\n", t.name.c_str(), t.shape.size());
            return 1;
        }
        if (old.find(t.name)) {
            std::fprintf(stderr, "rad-add: %s already holds %s\n", model.c_str(), t.name.c_str());
            return 1;
        }
    }
    const VocabSection vocab = old.vocab();
    if (old.aux_vocab()) {
        std::fprintf(stderr, "rad-add: %s has a second vocabulary; extending dual-vocabulary archives is unsupported\n",
                     model.c_str());
        return 1;
    }

    RadWriter w;
    if (w.begin_append(model.c_str(), old) < 0) return 1;
    const RadFileHeader& h = old.header();
    w.set_arch(old.str(h.arch_id));
    w.set_model_name(old.str(h.model_name));
    w.set_quant(old.str(h.quant));
    w.set_recipe(old.str(h.recipe));
    w.set_created_by(std::string(old.str(h.created_by)) + "; extended in place by rad-add " __DATE__);
    for (int64_t i = 0; i < old.meta_count(); ++i) {
        const RadFileKV& kv = old.meta_at(i);
        const std::string key = old.str(kv.key);
        if (set.count(key)) continue;
        if (kv.type == RAD_KV_F64) w.meta_f(key, kv.v.f);
        else if (kv.type == RAD_P_INT) w.meta_i(key, kv.v.i);
        else w.meta_s(key, old.str(kv.v.s));
    }
    for (const auto& kv : set) w.meta_s(kv.first, kv.second);

    for (int64_t i = 0; i < old.entry_count(); ++i) {
        const RadFileEntry& e = old.entry(i);
        RadWriter::Weight ww;
        ww.name = old.str(e.name);
        ww.quantizer = old.str(e.quantizer);
        ww.options = old.str(e.options);
        ww.enc = old.encoding(e);
        ww.rank = e.rank;
        for (uint32_t k = 0; k < RAD_MAX_RANK; ++k) ww.shape[k] = e.shape[k];
        ww.layer = e.layer;
        ww.expert = e.expert;
        ww.slot = e.slot;
        if (w.add_existing(ww, old, e) < 0) { w.abort(); return 1; }
    }
    for (int64_t i = 0; i < old.profile_count(); ++i)
        w.add_profile(old.profile()[i].layer, old.profile()[i].expert, old.profile()[i].share);
    if (vocab) {
        /* The section as the writer takes it: array offsets relative to the section, and the
         * token texts interned into the new string blob. */
        const uint64_t at = h.vocab_off;
        std::vector<uint8_t> blob(old.base() + at, old.base() + at + h.vocab_bytes);
        auto* vh = (RadVocabHeader*)blob.data();
        for (uint64_t* off : { &vh->tok_text_off, &vh->tok_score_off, &vh->tok_type_off, &vh->merge_off, &vh->step_off })
            if (*off) *off -= at;
        auto* text = (rad_stroff*)(blob.data() + vh->tok_text_off);
        for (uint32_t i = 0; i < vh->n_tokens; ++i) text[i] = w.intern_string(old.str(vocab.tok_text[i]));
        // BPE merges are token IDs. Tokenizer step arguments, like token text,
        // are references into the old string table and must be interned again.
        auto* steps = reinterpret_cast<RadVocabStep*>(blob.data() + vh->step_off);
        for (uint32_t i = 0; i < vh->n_steps; ++i) {
            if (steps[i].arg0) steps[i].arg0 = w.intern_string(old.str(steps[i].arg0));
            if (steps[i].arg1) steps[i].arg1 = w.intern_string(old.str(steps[i].arg1));
        }
        vh->chat_template = vocab.h->chat_template ? w.intern_string(old.str(vocab.h->chat_template)) : 0;
        if (w.set_vocab_section(blob.data(), (int64_t)blob.size()) < 0) { w.abort(); return 1; }
    }

    int64_t bytes = 0, count = 0;
    for (size_t f = 0; f < files.size(); ++f)
    for (const StTensor& t : files[f]->tensors()) {
        const int layer = parts[f].layer;
        ++count;
        RadWriter::Weight ww;
        ww.name = t.name;
        ww.enc = rad_enc_plain(t.dtype);
        ww.rank = (uint32_t)t.shape.size();
        for (size_t k = 0; k < t.shape.size(); ++k) ww.shape[k] = t.shape[k];
        ww.layer = layer;
        ww.expert = -1;
        ww.slot = 0;
        const void* planes[1] = { t.data };
        if (w.add_weight(ww, planes) < 0) {
            std::fprintf(stderr, "rad-add: could not add %s\n", t.name.c_str());
            w.abort();
            return 1;
        }
        bytes += (int64_t)t.bytes;
    }
    if (w.finish() < 0) return 1;
    std::printf("rad-add: %s gained %lld weights, %.1f MiB\n", model.c_str(), (long long)count,
                (double)bytes / (1 << 20));
    return 0;
}
