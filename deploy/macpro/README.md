# Native Mac auxiliary HTTP routes

The Mac runs native C++ MLX encoder services. Each encoder serves the binary
tensor contract on its own port at `/encode`. The staged llama-swap config maps
`POST /encode/qwen_image`, `/encode/flux2`, `/encode/krea2`, and `/encode/moss`
to the corresponding service in `encoderOrigins`. The route selects the model.
The binary request and response keep their existing formats.

Native clients authenticate to `http://192.168.2.191:8000` using the llama-swap
key from `RADIANCE_API_KEY`. The router sends each encoder request to its
configured upstream `/encode` and strips router credentials before forwarding.
The checked-in Qwen and Krea adapter settings select their own encoder routes.

The public `/vae` route forwards to the native Mac registry on port 8199.
`native-routes.json` lists its checkpoint fingerprints. Native C++ clients
passed small public encode and decode checks for all five listed VAEs. Encoder
route activation and real conditioning through the public router are pending.
See the [VAE transport receipt](../../results/native-image-migration-20261110/public-vae-native-http.md)
and [encoder routing receipt](../../results/native-image-migration-20261110/encoder-routing.md).

## Remaining migration work

- Qualify shared MLX runtime state and memory with concurrent real requests.
- Qualify deployed Quark checkpoints with the native DiT route.
- Validate full generation/edit API parity through llama-swap, including all
  ordered references, schedules, seeds, LoRAs, cancellation and memory admission.
