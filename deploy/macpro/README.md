# Native Mac auxiliary HTTP routes

The Mac runs native C++ MLX encoder services. Each encoder serves the binary
tensor contract on its own port at `/encode`. The engines reach them directly: each image
model's `*-native-adapters.json` (its `image-aux-config` in radiance.conf) names its encoder
and VAE endpoints. :8000 (radiance manager) does not proxy `/encode` or `/vae`; those routes
went with llama-swap's fork on 2026-11-15, and llama-swap itself on 2026-11-16.

The `/vae` route was the router's forward to the native Mac registry on port 8199 (a record).
`native-routes.json` lists its checkpoint fingerprints. Native C++ clients
passed small public encode and decode checks for all five listed VAEs. Encoder
route activation and real conditioning through the public router are pending.
See the [VAE transport receipt](../../results/native-image-migration-20261110/public-vae-native-http.md)
and [encoder routing receipt](../../results/native-image-migration-20261110/encoder-routing.md).

## Remaining migration work

- Qualify shared MLX runtime state and memory with concurrent real requests.
- Qualify deployed Quark checkpoints with the native DiT route.
- Validate full generation/edit API parity through radiance manager, including all
  ordered references, schedules, seeds, LoRAs, cancellation and memory admission.
