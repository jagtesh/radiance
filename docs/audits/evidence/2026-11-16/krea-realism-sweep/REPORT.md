# Krea 2 realism strength sweep

2026-11-16. **Lowering realism consistently brightened all eight matched cases; omitting it brightened them further.** For the user's cleaner-output preference, the results support a default stack without realism and a named opt-in profile with realism0.3. This is a recommendation; no tracked profiles/config were changed.

## Controlled real inference

24 successful images: two neutral daylight portrait prompts × four predeclared seeds × realism strengths0.8,0.3,off. Seeds231564,71903,420817,902651, applied to both prompts. Full exact prompts in manifest.json and each request receipt. No seed selected/discarded; no valid inference failure or retry. Conditions ran grouped by strength0.8→0.3→off, then prompt and seed; this reduces stack reloads but does not counterbalance time/order.

Production manager `/v1/images/generations`, model `krea2`, custom C++ engine, existing `models/krea2/krea2-edit.rad`, 768×768,8steps, seed fixed per pair, no references, rebalancefalse. Model-owned flow-matching Euler schedule unchanged. Explicit LoRA requests hold PornKrea2_epoch_10 at1.3 and Identity Edit V2 at1.0; realism_engine_krea2_v3.1 alone varies. Off omits its entry entirely. No model/base/conditioning/VAE changes, builds, config edits, reloads, restarts or alternate engine processes. The active cached-MXFP4 delta route remained enabled; actual strengths, stack loads and timings appear in route-log.txt. Both deployment and GPU experiment locks held throughout rendering. Existing remote conditioning and VAE services remained unchanged.

A separate rejected preflight batch tried explicit sampler/scheduler names. The API rejected all16 requests before inference because this model owns its schedule. Receipts and original script are preserved in rejected-preflight/. The accepted batch omitted those unsupported fields, matching the prior successful audit's request shape, and incorporated the user's added off condition. Those16schema rejections are not rendered-image failures or sample exclusions. The valid batch contains exactly24planned images.

## Paired results

Mean brightness is measured two ways: Rec.709 weighted sRGB channel values (display-encoded luma) and the same coefficients after sRGB transfer decoding (linear-light luminance). Values below are on0–1scale. Eight pairs contribute to every comparison.

| Comparison | Mean sRGB delta | Median | Range | Paired sample SD | Brighter |
|---|---:|---:|---:|---:|---:|
|0.3 minus0.8|+0.02120|+0.01903|+0.00712 to+0.03836|0.01257|8/8|
|Off minus0.8|+0.03668|+0.03334|+0.02632 to+0.05521|0.01071|8/8|
|Off minus0.3|+0.01549|+0.01435|+0.00124 to+0.03795|0.01065|8/8|

| Strength | Mean sRGB luma | Mean linear luminance | Mean descriptive highpass RMS |
|---|---:|---:|---:|
|0.8|0.48815|0.28389|0.01746|
|0.3|0.50934|0.30716|0.01577|
|Off|0.52483|0.32639|0.01460|

Relative to the0.8condition's average,0.3raises mean sRGB luma4.34%; off raises it7.51%. These are brightness changes, not image-quality scores.

| Comparison | Mean linear delta | Median | Range | Paired sample SD | Brighter |
|---|---:|---:|---:|---:|---:|
|0.3 minus0.8|+0.02327|+0.02159|+0.01205 to+0.04415|0.01115|8/8|
|Off minus0.8|+0.04250|+0.03852|+0.03340 to+0.06328|0.01030|8/8|
|Off minus0.3|+0.01923|+0.01693|+0.00282 to+0.05123|0.01501|8/8|

Effect size varies by prompt: average sRGB luma for window is0.55861→0.56898→0.59046; garden0.41769→0.44971→0.45921. Both directions persist within each prompt, rather than relying on a pooled average alone.

Highpass subtracts Gaussian-blurred luma (sigma1pixel). Lowering0.8→0.3reduces it in7/8cases; off reduces it in8/8versus both0.8and0.3. Mean differences are−0.00169,−0.00286and−0.00117respectively. **This is descriptive texture/edge energy, not a grain estimator:** faces, poses, hair and backgrounds can change. It cannot quantify sensor-like noise independently of composition.

## Visual assessment and tradeoffs

Both full eight-triplet contact sheets were inspected. All three strengths retain coherent daylight photographic portraits. At0.8the shirt/skin/background often show harder [REDACTED] contrast and more pronounced fine texture.0.3generally softens that appearance while preserving much of the0.8composition; off gives the cleanest/lightest overall set here. Off does not remove photographic character or introduce a general washed-out failure in these examples.

Strength changes are not exposure-only adjustments. Facial appearance, apparent age, hair, hand placement and framing change in some cases. Window seed231564 shifts hair/pose already at0.3; seed71903shows greater facial appearance change atoff. Garden cases retain composition more closely overall but seed71903changes pose. There are no source identity references in this test, so identity-preservation performance is untested. A user preferring the exact realism-associated face/texture may prefer0.3overoff.

## Recommendation and existing profiles

For the requested cleaner default: omit realism from `default`, retaining style1.3 + IdentityV2 1. Add an opt-in named profile such as `realism` with those same adapters plus realism0.3, selected through the existing `lora_profile` mechanism. This makes the observed dark/texture aesthetic optional without adding new API switches. Parent review/application remains pending.

Current profiles are deliberately distinct: `default` realism0.8, `skye` realism1.2with Skye0.8/style0.8, and `anygles` realism1.0with Skye0.9/style0.8. This sweep tests only the default's fixed style+V2 stack; it does not justify silently changing Skye/Anygles strengths. Existing base/edit/darkbrush profiles do not include realism. Off in this sweep is **style+V2**, not the empty base profile.

This supports an active-profile aesthetic explanation for the reported brightness/texture in these cases. It does not prove every stacking operator correct, establish historical ComfyUI parity, or reproduce every user prompt. No inference about upstream model quality is needed for the measured comparison.

## Artifacts and verification

- `paired-brightness.png`: standalone paired trajectory plot and mean/median/range/n-positive.
- `window_portrait-contact.png`, `garden_portrait-contact.png`: all eight matched triplets; columns0.8,0.3,off.
- `metrics.json`/`.csv`: per-image brightness, texture descriptor, timing and PNG SHA256.
- `paired-results.json`/`.csv`: every paired difference; `summary.json` and `condition-summary.json`: aggregates.
- `manifest.json`, `runs.json`, per-condition request/response JSON and all24PNG originals.
- `route-log.txt`: actual engine strengths, cached-delta transitions and timing receipts.
- `run.py`, `analyze.py`, `plot.py`: reproducible procedures. Plot uses Pillow; matplotlib was unavailable, with no environment installation performed.

No tracked changes introduced by this sweep. Unrelated deleted experiments/w4a4/w4a4_probe.hip and untracked logs/swift-live.log preserved. Active work and all evidence stay under runtime/krea-realism-sweep/ for parent archival/cleanup.
