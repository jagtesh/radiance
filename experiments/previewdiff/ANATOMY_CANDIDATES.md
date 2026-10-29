# Anatomy critic experiments — 2026-10-28

The useful shortlist is **a tiny CPU eye helper plus the resident Swift model
with separate focused questions**. Neither is qualified as a complete automatic
anatomy gate. Mandatory production review and generation retries remain paused.
No production model was replaced or restarted for these candidate experiments.

The task is visible image-generation defects: pupils and eye alignment, nostril
connections, leg placement and joints, limb ownership, torso orientation, and
digits. Finger counting is minimum coverage. A rejection only earns credit if
its evidence identifies the actual problem in the correct region. An unrelated
finger allegation does not detect a torso defect.

## Candidate results

| Tested configuration | Useful evidence | Failure or limitation | Decision |
| --- | --- | --- | --- |
| MediaPipe FaceLandmarker v1 + iris geometry and pupil pixels, CPU | Correct eye signals on both generated face sets; fresh set includes two normal sideways glances. Mac warm image read, hash, landmarks and analysis: median **23.06 ms** on three cases after first call. | Tiny controlled sample; restricted to sufficiently large, open, near-frontal eyes. Does not assess nose, pose, or general image quality. | Keep as a narrow eye-review candidate. |
| Resident Swift 27B, requested 256-token reasoning budget, focused category questions | Counts 5/6/4/5 on four new hand panels; identifies the uploaded torso's breast-like forms on its back; accepts eight torso controls; localizes absent pupil and displaced nostril; finds three calves/feet. A new two-leg pose test identifies the extra joint and accepts three plausible poses. | Misses outward gaze in both face sets and an extra-arm example, even after a person crop. Extra-joint location is only approximate. Combining all categories in one prompt loses correct findings and invents finger faults. | Keep for broader focused review, with explicit unresolved misses. |
| HADM-G, publisher EMA, CPU FP32 at 1024 | Correctly localizes an extra-hand signal (.659) on the publisher's three-arm demo. | Demo may overlap training. Three-leg case's strongest score is an unrelated missing-hand allegation (.567); correct extra-leg score is only .252. Normal seated illustration also gets missing-hand .553. About 30–35 s on this CPU. | Secondary localization research only; not a gate. |
| HADM-L, publisher EMA, CPU FP32 | Some source-labeled hand regions receive strong signals. | Clear controlled six-digit hand and uploaded torso receive no detections at 1024; 512 adaptation misses controlled 6- and 4-digit hands and facial defects. Source labels also contain ambiguous cases. | Do not promote. |
| MagicAssessor-7B, Mac MLX affine Q6/group64 text, source-precision vision/norms | Some local facial warnings; raw publisher and compact prompts retained. | Misses clear controlled hand anomalies; rejects the uploaded torso for invented fingers while missing its actual error. No paired BF16 task test, so this is evidence against this configuration. | Do not promote. |
| Gemma-4-E4B-it community 8-bit reference, Mac | Runs in the installed MLX-VLM reference, about 9.6 GB reported peak. | Nonthinking misses tested defects. Corrected thinking delimiters and requested 256-token budget still count six as five and accept the malformed torso, taking 6.7–7.4 s. Earlier wrong-delimiter experiment is retained as a failed protocol. No source-BF16 comparison. | Do not promote. |
| Native Mac Qwen3-VL-8B abliterated Q6 | Counts three of four hand panels correctly; existing implementation fidelity evidence remains separate. | Six digits read as five; uploaded torso accepted at 512/768/1024, taking about 2.1/3.4/5.4 s. | Retain existing package, not a qualified critic. |
| Native Mac LFM2.5-VL-3B | Fast: about .8–.9 s for face fixtures. | Accepts all four facial fixtures and uploaded torso. | Not suitable on these tests. |
| KnowLine-4B original BF16 | Clean controls pass. | Six-digit fixture answered incorrectly in 8/10 correlated choices, including about 99.7% probability for five digits; adaptive questions contradict. | Confidence alone is not a usable acceptance probability. |
| DiffDoctor released artifact detector, CPU FP32 | Strong response to the unfinished denoising preview. | Max pixel score .115 on six digits and .221 on uploaded torso; neither has pixels above illustrative .5. Scores are not image defect probabilities. | Not suitable as the anatomy gate on this evidence. |

Latency entries use different runtimes and input sizes; they are observations,
not a common performance benchmark. Separate questions accumulate latency.
A fast eye check does not establish that other categories can safely be skipped.

## The eye helper

The versioned [FaceLandmarker model](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)
is a landmark estimator, not an artifact classifier. The downloaded bundle is
3,758,596 bytes, SHA-256
`64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`.
It runs on CPU without a language decoder or KV cache. Isolated dependency
directories were used; shared Python installations were not modified.

Two measurements add different evidence:

1. Project each iris center between its eyelid corners. Subtract the image-left
   normalized position from the image-right position. A large positive gap
   indicates outward divergence on an eligible near-frontal face.
2. Compare a dark-center pixel statistic with the surrounding iris ring.
   Landmarks alone cannot establish a pupil: the model predicts iris centers
   even when the rendered eye has no pupil.

Before generating the second face set, the exploratory thresholds were fixed:
absolute yaw <15 degrees, absolute pitch <20 degrees, iris radius >=5 pixels,
and lid opening/eye width >=.12. Outward gap >.25 requests eye review. The bright
blank-eye signal requires ring-minus-center contrast <5, center brightness >90,
and other-eye contrast >15. These cutoffs are not calibrated probabilities.

| Fresh fixture, inspected before measurements | Mac outward gap | Screen result |
| --- | ---: | --- |
| Normal image-left glance | .0480 | No eye signal |
| Normal image-right glance | .0554 | No eye signal |
| Outward divergent eyes | .3315 | Both-eye alignment review |
| Missing pupil, image-left eye | .1313 | Image-left bright eye without clear dark center; contrast 3.4 |

All four fixed screen decisions agree between Linux and Mac. Maximum absolute
gap difference is 0.0000265. Mac detector initialization took 385 ms, the first
image took 58 ms, and warm complete checks took 22.5–23.1 ms. The 23.06 ms median
includes file reading, input hashing and pixel analysis, but excludes Python
imports, process startup, SSH and service scheduling. A persistent helper is
needed to obtain warm latency.

The original normal face, normal CGI face, clothed-person face and independent
public portrait did not trigger either eye signal. Mirroring and resizing the
original three eye cases to 512/384 preserved their signals; these are correlated
robustness checks, not new independent examples. Small distant faces, a turned
face, closed/obscured eyes, and no face must remain **unassessed**, never accepted.
Strong outward divergence is covered; convergence, vertical misalignment, dark
irises, glasses/glare, stylization and subtler pupil damage need more data.
A geometric difference alone does not distinguish an intended physical trait
from a rendering mistake; scene intent remains relevant.

`iris_geometry_probe.py` produces raw landmarks and measurements.
`eye_screen_probe.py` applies the recorded specification offline, returning
`review`, `no_eye_signal`, or `unassessed`. `no_eye_signal` never means the whole
image has passed an anatomy review. These are research scripts, not a deployed
server path.

## Review configuration and operational limits

The fresh pose fixture keeps exactly two legs: the defect is an extra bend in
the image-right shin. Swift reports the extra knee-like segment in the correct
leg, although its location text says mid-thigh/knee rather than precisely below
the knee. It accepts the seated, deep-lunge and raised-foot controls in
1.7–2.0 s; the defect review takes 3.4 s. A requested thigh-attachment defect
did not clearly render in the raised-foot panel, so that panel is labeled from
its actual plausible anatomy rather than the generation request. This is one
controlled joint defect, not evidence for subtle real-world pose reliability.

The useful Swift results use the already loaded abliterated 27B with focused
torso, face, counting or leg questions. Requested reasoning budget is 256,
total output cap 512, caching disabled, and strict JSON used for the newer
checklist probes. Existing private critic comparisons with thinking disabled
failed clear cases. The private path currently forces thinking off and caps
output at 128; its quality is not established by the normal-path reasoning tests.

Reasoning diagnostics ran through the **normal lane**. Calling that lane from
an image tool while its parent occupies the sole normal slot can deadlock.
Before production use, any bounded reasoning mode must run in the existing
reserved critic lane and receive its own queue, resource bounds and concurrency
checks. No service-policy or pipeline change was deployed in this research.

Focused prompts are adaptive candidate development. The second eye set was
generated after eye thresholds were fixed, but its four panels still share a
generator and styling. AbHuman source labels are provisional: some labeled
defects are visually ambiguous. Ground-truth hand crops are oracle diagnostics,
not evidence that a model can find those regions itself. Publisher demos are
not independent test examples. No aggregate accuracy or calibrated failure
probability is claimed from these mixed sets.

## Reproduction and evidence

Raw images, exact questions, model revisions, hashes, outputs and timing receipts
are in `build/previewdiff/critic-candidates-02/`. `milestone-02.json` embeds the
candidate receipts with their original paths and hashes. Earlier KnowLine and
DiffDoctor evidence remains in `build/previewdiff/knowline-probe-01/` and
`build/previewdiff/anatomy-specialist-01/`.

Core receipts: `swift-topology-controls-06`, `swift-faces-thinking-strict-06`,
`swift-legs-11`, `swift-limbs-08`, `swift-combined-12`, `swift-eye-holdout-18`,
`iris-mac-holdout-17`, `eye-screen-mac-holdout-17.json`, `swift-pose-19`, `hadm-global-13`, and
`gemma-q8-thinking-corrected-13`.

The HADM checkpoint was read with bounded ZIP range requests and per-tensor CRC
and SHA checks, extracting only inference EMA tensors/buffers (~1.45 GB per
variant) instead of the full ~5.73 GB checkpoint. Runtime compatibility changes
are isolated to scratch source; strict loading and author preprocessing are
recorded. Torch SDPA matched author math attention to 5.96e-8 in a small paired
check, not full-model cross-backend qualification. The 512 runs regenerate
nonlearned positional buffers and are labeled resolution adaptations.

Only failed experiments' own temporary weights were removed after retaining
their hashes and results: KnowLine BF16 (9.32 GB), MagicAssessor Q6 (7.54 GB),
and Gemma Q8 (8.88 GB). Existing production models were preserved.

Primary sources: [HADM](https://github.com/wangkaihong/HADM),
[MagicMirror/MagicAssessor](https://github.com/wj-inf/MagicMirror),
[DiffDoctor](https://github.com/ali-vilab/DiffDoctor),
[AbHuman/HumanRefiner](https://github.com/Enderfga/HumanRefiner),
[KnowLine](https://huggingface.co/PelaAI/KnowLine-4B-Gen5.5).
