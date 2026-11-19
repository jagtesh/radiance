# Try the Krea2 Denoising Lab

## Activate the new build

1. On the Radiance host, run the fast tests from the checkout.

   ```sh
   cd /opt/radiance
   ctest --test-dir build -L '^fast$' -j4 --output-on-failure
   ```

2. Once the tests pass, check for active requests. Wait until the running workers show zero in flight and zero waiting. Then restart the manager service to load its new experiment routes and matching worker protocol. The restart briefly interrupts service while the workers save and exit.

   ```sh
   python3 scripts/radiance-capacity.py --brief
   sudo systemctl restart radiance-manager
   ```

3. Verify that the manager is listening on `0.0.0.0:8000` and the lab returns HTTP 200. The checked-in `radiance.conf` already sets this listener.

   ```sh
   ss -ltn 'sport = :8000'
   curl -fsS -o /dev/null -w 'Lab HTTP %{http_code} (%{content_type})\n' http://192.168.2.191:8000/v1/experiments/ui
   ```

   Expect `200 (text/html; charset=utf-8)`. If this URL shows a JSON authentication error before any page appears, check that the manager service has restarted into the new build.

## Compare ceramic and glass

1. From a browser on the LAN, open the lab homepage. In the **API access** dialog, enter your key in **Radiance API key** and select **Connect**. To reopen the dialog, select **API access** at the top of the page. The key stays in the current browser tab. [Open the lab homepage](http://192.168.2.191:8000/v1/experiments/ui)
2. Keep **Configured default**, the ceramic teapot prompt, and seed **42**. Select **Create tree** to see the initial noise. The first request can take longer while Krea2 starts. Bookmark the resulting tree URL to return to it.
3. Select **Continue** to advance exactly one step. The first advance locks the model and adapter stack. Continue through step 8 to save a ceramic baseline.
4. Select **Apply and restart** with the original prompt and seed. Continue to step 4, select **Change ceramic to glass**, then **Apply and continue**. Under **Compare with**, choose **Run 1 → Step 5** to see what changed at the same point in the baseline.
5. To try a local intervention, open **Noise inspector**, enable **Inject Gaussian noise once**, choose **Feathered rectangle**, and drag over the teapot. Select **Preview proposal** to inspect the field and mask, then **Apply and continue**. Use **New tree from these settings** when you want to change the adapter stack.

For one-click sign-in, append `#connect=<percent-encoded-key>` to the lab URL. Encode the key with `encodeURIComponent`. The lab removes the fragment before making API requests and keeps the key for this browser tab. Keep the sign-in link private and use the resulting tree URL when bookmarking.

## Run the GPU parity check

The qualification script compares final pixels and continuation digests with uninterrupted generation, then exercises prompt edits, restarts, and noise replay. It creates real experiment trees and prints their IDs and measured timings. Run it on the Radiance host with Pillow installed.

```sh
cd /opt/radiance
python3 scripts/check-image-experiment.py --key-file runtime/manager/api-keys
```
