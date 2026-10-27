# Schema-constrained tool decoding

The native Radiance server builds a GBNF grammar from the request's tool
schemas and the loaded model's tool-call format. The ordinary sampler masks
invalid tokens before selection. The grammar state is checkpointed and rolled
back during speculative verification. llama-swap forwards requests and owns
none of this logic.

The earlier grammar constrained function names and framing, but deliberately
accepted undeclared arguments and raw fallbacks for typed values. The strict
path removes those fallbacks, requires every declared required argument,
prevents duplicates, constrains enum/const choices and types, and uses the
same format as the streaming parser. It supports Qwen's XML parameters and
Glimmer's ATEM parameters, plus JSON object argument formats.

This follows the decoding-time enforcement described in
[Ubicloud's article](https://www.ubicloud.com/blog/fixing-tool-call-accuracy-in-vllm).
Their benchmark result concerns their models and deployment, not ours. A
schema-valid call can still select the wrong tool or contain an incorrect value.

## Configuration

`--tool-strict-level` is an ordinary native server option, configurable in the
`command` array of each `deploy/llama-swap/profiles/radiance-*.json` profile.
It needs no environment variable or client-specific adapter.
Both LLM profiles select the staged `build/tool-strict-pinned/bin/radiance`
executable with `function` policy for their next ordinary load. Each retains
its existing model archive and `RADIANCE_HOME` with model-specific plugins.
Processes already running keep their existing executable, policy and KV cache.

| Level | Behavior |
| --- | --- |
| `off` | Automatic calls have no grammar unless a tool explicitly requests strictness. Required/named calls still have a call grammar. |
| `function` (default) | Preserve the existing call-format grammar. A tool's `function.strict: true` enables parameter enforcement for that tool. |
| `parameter` | Enforce supported parameter assertions for every offered tool, even if its `strict` field is false or omitted. |

For example, change the profile's option pair to:

```json
"--tool-strict-level", "parameter"
```

For one tool under any server level:

```json
{
  "type": "function",
  "function": {
    "name": "fetch",
    "strict": true,
    "parameters": {
      "type": "object",
      "properties": {
        "format": {"type": "string", "enum": ["text", "json"]},
        "count": {"type": "integer", "minimum": 1, "maximum": 9}
      },
      "required": ["format", "count"],
      "additionalProperties": false
    }
  }
}
```

`tool_choice: auto` remains optional: reasoning and ordinary prose are free
until the call opener activates the grammar. `required` and named choices
constrain the whole reply after its reasoning prefix. `parallel_tool_calls`
still controls the repetition of calls independently of inference concurrency.
The per-tool `strict` field must be a boolean. Missing grammar support, missing
activation markers, or a dropped strict grammar makes admission fail; the
request is never silently served without its constraint.
Combining strict tools with a separate `response_format` or raw `grammar` is
refused, since the two constraints cannot both own the reply.
The Responses API's flat/namespaced tools and the Anthropic-compatible API
preserve their tool-level `strict` field when converting to the chat path.

Native `/server_info` and model cards expose `capabilities.tool_strict_level`
and `capabilities.tool_schema_constraints`. The latter means support exists,
not that all requests use parameter mode or every JSON Schema keyword works.

## Supported subset and serialization

Strict tagged calls use declaration order and emit an optional argument at
most once. Objects use only declared properties, including nested objects;
this is a canonical closed subset even when the supplied schema permits
additional keys. A required undeclared property is refused. This can be too
restrictive for open-ended dictionary tools; keep those tools in function mode.

Supported assertions include JSON types, required properties, enum/const,
arrays and item schemas, bounded item counts, integer bounds, local acyclic
references, and `anyOf` without sibling assertions. Unsupported assertions
are refused rather than ignored. Reference expansion is bounded to 64 levels
and 10,000 nodes. Count bounds are limited to 200,000.

Tagged string arguments support unrestricted strings or finite enum/const
choices. A string alternative in a union can be selected as the canonical
representation. Raw tagged string lengths/patterns/formats are not supported;
finite choices with CDATA or newline boundaries that the parser normalizes
are refused, as are empty or boundary-whitespace tool/argument names.
JSON-valued nested strings support length constraints. `oneOf`, `allOf`,
arbitrary `not`, pattern/format assertions, conditional schemas, uniqueness,
and floating-point bounds are currently refused in strict mode. Non-JSON
object dialects such as Gemma's custom quote syntax are also refused.

JSON inside tagged values must escape `<` as `\u003c`; the parsed argument
recovers the original character. Constants containing `<` in such JSON
schemas are refused when they cannot be represented safely. Surrogate escapes
are excluded; supplementary characters can be emitted as UTF-8 instead, so
length rules count actual characters. Generic JSON numbers use finite decimal
notation with up to 18 integral and 18 fractional digits; generic integers use
up to 18 digits. Declared finite numeric enum/const values retain their exact
spelling, and explicit integer bounds use the schema compiler's bounded rule.

These restrictions avoid permissive parser recovery turning a constrained
value into a different JSON type. Request validation and grammar compilation
happen before inference. Token limits, cancellation or client stop strings can
still truncate generation; clients must wait for a completed call and inspect
the finish status before invoking a tool.

## Build and validation

The isolated build specification is
`deploy/radiance-update/tool-strict/build.json`. It reuses the reviewed
Glimmer/native base patch and adds `tool-strict/feature.patch`; model-specific
plugins and archives are unchanged. Build commands:

```sh
python3 scripts/build-radiance-update.py --config deploy/radiance-update/tool-strict/build.json --check
python3 scripts/build-radiance-update.py --config deploy/radiance-update/tool-strict/build.json
```

Host tests cover both production templates, illegal argument names and values,
required/duplicate arguments, enum/type constraints, nested JSON, escaped
delimiters, Unicode, finite numbers, token masks, speculative state rollback,
the actual chat bridge, configuration and admission refusals. Existing server,
chat-parser, Glimmer, sampler and configuration tests are also run. No new GPU
inference, quality, speculative acceptance-rate or throughput result is claimed.

Progress and deployment status are recorded in
`deploy/radiance-update/tool-strict/validation.json`. Existing server processes
and their KV caches must remain untouched while this build is staged.
The record includes artifact/source hashes, suite counts and previous profile
executables for rollback. This update does not reload llama-swap, restart a
backend or exercise a model on the GPU. It does not make parameter enforcement
the default for clients that omit `strict`.
