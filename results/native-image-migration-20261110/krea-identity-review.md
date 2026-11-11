# Krea identity integration review (host only)

The production workflow constructs `Krea2` and `LoRAStack` with `required_loras`, enables the identity patch, and samples Euler/simple at denoise 1 (`inference_service/workflows/krea2_edit.py:19-36`). The production profile requires `krea2_identity_edit_v1_2.safetensors` at strength 1 (`deploy/llama-swap/profiles/pytorch-krea2-edit.json:47-53`). `LoRAStack.select` adds missing required adapters for every profile (`inference_service/workflows/loras.py:20-30`).

The installed Comfy Krea2 model selects `ModelType.FLUX` (`/code/ComfyUI/comfy/model_base.py:2735-2737`), mapped to `ModelSamplingFlux` (`model_base.py:137-139`). Its Krea2 config sets shift 1.15 (`/code/ComfyUI/comfy/supported_models.py:1988-1996`), which is mu in the exponential flux shift on a 10,000-entry table (`/code/ComfyUI/comfy/model_sampling.py:413-435`); simple sampling selects entries as in `/code/ComfyUI/comfy/samplers.py:645-652`.

The reviewed native identity declaration instead sets a linear shift of 1.15 on a 1,000-entry table (`arch/krea2/krea2.cpp:1239-1243`, `core/gen/gen.cpp:71-99`). At 10 steps the installed Python class produces `[1, 0.96601385, 0.92664737, 0.88051307, 0.82570159, 0.75951093, 0.67798674, 0.57510298, 0.44119978, 0.25975841, 0]`; the current native arithmetic produces `[1, 0.91189426, 0.82142860, 0.72850674, 0.63302749, 0.53488368, 0.43396229, 0.33014354, 0.22330098, 0.11330049, 0]`, maximum absolute difference 0.24495944. At 7 steps the maximum difference is 0.24289572. This is a host-side numerical comparison, not GPU or image parity.

Reproduce the reference from the installed Python environment:

```sh
PYTHONPATH=/code/ComfyUI /code/ComfyUI/.venv/bin/python - <<'PY'
import comfy.model_sampling as m
s = m.ModelSamplingFlux().sigmas
for n in (10, 7):
    print(n, [float(s[-(1 + int(i * len(s) / n))]) for i in range(n)] + [0.0])
PY
```

The reviewed native image handler creates an empty LoRA list unless the caller supplies one (`core/server/images.cpp:286-295`) and acquires a slot only when that list is nonempty (`core/server/images.cpp:829-840`). Identity auxiliary initialization does not configure or inject the required adapter (`core/engine.cpp:2404-2416`). Therefore identity requests can silently run without the required trained adapter. Fix must compose the mandatory adapter with request-selected adapters and fail closed if unavailable; the production default additionally includes two style adapters, so preserving workflow defaults requires separate explicit configuration and testing. Adapter application and image fidelity remain untested.

The identity declaration has since been corrected to the 10,000-point exponential-mu schedule, with 10- and 7-step installed-Python fixtures added in `tests/gen_test.cpp` and declaration checks in `tests/arch_test.cpp`. Shared-build verification remains pending. The identity wrapper explicitly uses replicate patch padding for both target and reference (`/code/ComfyUI/custom_nodes/comfyui-krea2edit/__init__.py:191,206`), so the reviewed identity reference padding is preserved; the generic base model's circular default does not apply to that wrapper.
