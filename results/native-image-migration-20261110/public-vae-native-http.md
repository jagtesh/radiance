# Native public VAE HTTP check — 2026-11-10

The C++ `qwen_live_http_vae_uses_native_tensor_contract` test sent a 64×64
F32 RGB encode and BF16 raw-latent decode through the authenticated public
`http://192.0.2.191:8000/vae` route. It verified the configured Qwen Image
2.1 VAE SHA256, 64×64 canvas geometry, and decoded `[1,64,64,4]` output.
Result: 3 checks passed. The configured API key was read into the test process
without logging its value. No service was restarted.

The first native request returned HTTP 417 because cpp-httplib automatically
sent `Expect: 100-continue` for bodies over 1024 bytes. The router rejects any
`Expect` header. Building cpp-httplib with
`CPPHTTPLIB_EXPECT_100_THRESHOLD=0` removes the header; the same native test
then passed. A valid independently encoded F32 request without `Expect` also
returned HTTP 200.

An authenticated empty `/encode` POST returned HTTP 404. This is a route
availability check, not an encoder or full-generation test. Krea and other
model-specific public calls, image quality, scheduler parity, GPU generation,
production routing and concurrent performance remain pending.

A second C++ test, `krea_live_http_vae_uses_native_tensor_contract`, passed five
checks through the same authenticated `/vae` route using the Krea/Qwen-Image
16-channel VAE fingerprint `a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f`.
It encoded 64×64 RGB pixels, packed the returned raw latent into native Krea
2×2 rows, unpacked them, and decoded back to 64×64. It establishes the live
wire shape and identity for this small case, not end-to-end image generation.

The same native `VaeClient` subsequently encoded and decoded 64×64 RGB through
`/vae` with each of the three remaining configured fingerprints: FLUX.2,
FLUX AE, and MOSS. Each passed five identity/output-geometry checks. Immediately
before these probes the direct Mac `/health` reported all five VAE identities
resident, with zero active requests. These are small component checks only.
