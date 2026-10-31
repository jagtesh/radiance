# Host parity audit of the recovered MC 1.38 binary

2026-10-30. This is static evidence from the hash-pinned Linux ELF, not execution
of the original verifier, a performance experiment, or completed engine parity.
The [receipt and ten disassemblies](../results/20261030-host-parity-audit/receipt.json)
come from [host_parity_audit.py](../host_parity_audit.py). No engine constructor,
original host method, GPU initialization or serving request was executed.

Follow-up: [direct original CPU/block comparisons](block-verifier.md) and
[direct original CPU versus AMD RRS comparisons](rrs-verifier.md) now narrow
several gaps identified here. Statements below describe this initial static pass;
they do not supersede the later executable evidence. Request seed and full-engine
control/forest-state parity remain unfinished.

## A separate block verifier must be investigated

The current prototype reconstructs the single-position `Sampler::speculative`
routine at `0x143470`. Static calls in the recovered engine establish additional
routes that this reconstruction does not cover:

| Caller | Call site | Callee |
| --- | --- | --- |
| `Engine::round` | `0x10ed25` | `Sampler::block_verify`, `0x1442d0` |
| `Engine::round` | `0x10eefa`, `0x110280` | `Sampler::sample_top`, `0x142650` |
| `Engine::round_forest` | `0x104c81`, `0x106992` | `Sampler::rrs`, `0x1438d0` |
| `Engine::round_forest` | `0x106e10`, `0x108c90` | `Sampler::sample_top`, `0x142650` |

Neither inspected engine routine directly calls `Sampler::speculative`.
This does **not** resolve configuration-dependent branch selection, indirect calls,
other callers or which path an original Swift/DFlash2 request would take.
It does establish that the existence of `speculative` alone is insufficient to
identify it as the upstream engine's active verification algorithm.

`block_verify` is a distinct 3,441-byte routine, not a wrapper forwarding to
`speculative`. Its loop at `0x1443f0`–`0x14442a` builds target distributions for
multiple positions before verification. Later instructions multiply a carried
FP64 value by a target probability and divide by promoted FP32 Q
(`0x14455e`–`0x144563`), perform additional positive-residual calculations, and
draw from MT19937-64 (`0x144663` onward). These observations do not yet constitute
a recovered block-verification law. Reconstructing that law, its return/commit
contract, and the conditions selecting it is a required parity gate.

The existing prototype's oracle checks remain valid for their documented
single-position accept/residual contract. They do not validate `block_verify`,
the original engine's block acceptance decisions or its RNG consumption.

## RNG initialization and conversion are partly observable

The constructor at `0x141910` reads a 64-bit field at input offset `0x18`.
For a nonzero value it initializes a 312-word state with that value and the
recurrence

```text
state[0] = field_0x18
state[i] = 6364136223846793005 * (state[i-1] XOR (state[i-1] >> 62)) + i
           modulo 2^64, i = 1..311
index = 312
```

The initialization is at `0x141968`–`0x1419a4`. The zero-field branch instead
calls `std::random_device::_M_getval()` at `0x141a41` and uses its 32-bit result,
zero-extended, as the initial word. An upstream zero field therefore does not
mean deterministic MT seed zero. Mapping a request seed into that input field,
sampler lifetime, reseeding and the selector's separate keyed stream remain open.
These offsets are observations, not a callable `Sampler` object declaration.

`speculative` tempers words with MT19937-64's shifts/masks, converts the unsigned
64-bit result to FP64, multiplies by `2^-64`, and replaces a rounded value >= 1
with the largest FP64 value below 1. The two integer-to-double branches include
the high-bit conversion `(word >> 1) | (word & 1)`, followed by doubling.
Evidence: `0x143551`–`0x1435dd`, `0x143849`–`0x143862`, and
`0x1438b0`–`0x1438c5`. The audit reads the referenced ELF constants directly:

| Address | Stored value |
| --- | --- |
| `0x646e20` | FP64 `2^-64` |
| `0x646bc8` | FP64 `1` |
| `0x646e18` | FP64 `0x1.fffffffffffffp-1` |

This differs from simply taking 53 high bits of a stateless mixed word.
In `speculative`, a positive matching Q entry consumes one acceptance draw;
rejection with positive residual consumes another draw, and fallback can call
`draw`. The acceptance draw is skipped when the matching Q entry is absent or
nonpositive. Matching the seed alone cannot match this stateful stream. Block
and forest draw schedules require their own reconstruction.

No original RNG method was executed here. The initialization, conversion and
local branches above are static observations, not a tested stream implementation
or request-level RNG parity.

## Target precision and filtering have additional boundaries

The positive-temperature `distribution` body at `0x141a80`:

1. Caps the input prefix using a positive integer field at offset `0x08`
   (`0x141ab4`–`0x141acc`). This is consistent with top-k; the routine itself does
   not sort the input.
2. Divides each FP32 logit by the FP32 temperature at offset `0x00`, **then**
   promotes the rounded quotient to FP64. The first quotient is the reference
   value subtracted in FP64 before `exp` (`0x141af2`–`0x141b3b`). This is a more
   precise contract than saying that all target math is FP64.
3. Normalizes in FP64. A cumulative prefix cut uses the FP32 field at offset
   `0x04`, promoted to FP64 (`0x141d10`–`0x141d57`), consistent with nucleus
   filtering. A second prefix cut compares against the first probability times
   the FP32 field at offset `0x0c` (`0x141bf4`–`0x141c33` and `0x141d5d`),
   consistent with min-p, then renormalizes the retained prefix.

Those operations rely on input ordering. They do not recover the preceding
candidate collection, penalties, sorting/tie policy or all host settings. Field
names here are interpretations of the observed operations, not recovered source
declarations. The nonpositive-temperature and malformed-input paths need separate
comparison before extending this contract to them.

Radiance's prototype verifier receives an already filtered/scaled candidate
plane and exponentiates it in FP64. It does not run the original `distribution`
pipeline. In particular, Radiance's current `sample_temp` body multiplies by an
FP32 reciprocal, while the inspected MC body uses FP32 division. They cannot be
assumed bit-identical at arbitrary nonunit temperatures. Existing verifier tests
fix the candidate plane; they establish neither upstream filtering equivalence
nor upstream rounding/order. No change to production sampling is justified by
this inspection alone.

## Gates before a parity or forest claim

- Trace the static conditions and data flow selecting `block_verify`, `rrs`,
  `sample_top` and other relevant routes for the target model/configuration.
- Reconstruct and independently check the block law and return/commit contract;
  obtain a direct original comparator only after the required ABI is understood.
- Map request seed, sampler lifecycle and every consumed random word, including
  ordinary/bonus draws, rejection, fallback and forest branches.
- Compare ordered target candidates and probabilities across temperature,
  top-k/top-p/min-p boundaries and ties; include FP32 division/reciprocal cases.
- Recover the forest `rrs` parent/proposal/selected-path contract separately.

All of these gates remain pending. This audit narrows the work and does not
restore any excluded optimization verdict or support a throughput forecast.

## Reproduce the static evidence

```sh
python3 experiments/megacapybara/host_parity_audit.py \
  build/megacapybara-release/unpacked-v1.38/MegaCapybara/megacapybara \
  --out NEW_AUDIT_DIRECTORY
python3 -m unittest discover -s experiments/megacapybara \
  -p test_host_parity_audit.py -v
```

The extractor refuses an unpinned binary before invoking inspection tools, selects
exact mangled symbols, and records function-body, disassembly and source hashes.
The direct-call list excludes jumps and indirect calls; it is deliberately not
a complete call graph or execution trace. Three new audit tests and four existing
binary-extractor tests pass. Those seven tests validate evidence collection;
they are not verifier correctness tests. GPU execution was unnecessary.
