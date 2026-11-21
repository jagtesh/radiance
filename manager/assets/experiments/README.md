# Try the Krea2 Denoising Lab

## Activate the new build

1. On the Radiance host, run the fast tests from the checkout.

   ```sh
   cd /opt/radiance
   ctest --test-dir build -L '^fast$' -j4 --output-on-failure
   ```

2. The Radiance manager serves the Lab homepage and its API. To start the Lab when the manager is stopped, run `sudo systemctl start radiance-manager`. To load a new build when it is already running, check for active requests and wait until workers show zero in flight and zero waiting. Then restart the manager. The restart briefly interrupts service while the workers save and exit.

   ```sh
   python3 scripts/radiance-capacity.py --brief
   sudo systemctl restart radiance-manager
   ```

3. Verify that the manager is listening on `0.0.0.0:8000` and the lab returns HTTP 200. The checked-in `radiance.conf` already sets this listener.

   ```sh
   ss -ltn 'sport = :8000'
   curl -fsS -o /dev/null -w 'Lab HTTP %{http_code} (%{content_type})\n' http://192.168.2.191:8000/v1/experiments/ui
   ```

   Expect `200 (text/html; charset=utf-8)`. Open or refresh the [Lab homepage](http://192.168.2.191:8000/v1/experiments/ui) in your browser.

## Switch workspaces

Open **Workspaces** in the top toolbar. Once you open a workspace, its name appears on that button. Choose a saved workspace to return to its canvas, or choose **+ New workspace**, enter a name, and select **Create workspace** for an empty canvas. Long lists scroll inside the picker and can be filtered by name. **+ New tree** starts an independent tree in the current workspace. You can rename the current workspace in the same picker. A workspace bookmark opens its canvas and selected checkpoint.

## Choose a tree’s resolution

Select **+ New tree**, choose a **Resolution**, enter your prompt, and select **Create tree**. Choose **Model default**, a preset, or **Custom…** to set each side in 16-pixel increments up to 2048. The 2K presets include square, portrait, landscape, tall, and wide canvases.

Krea2 doubles each canvas dimension for the final image. Choose **1024 × 1024** for a **2048 × 2048** final PNG, or **2048 × 1152** for a **4096 × 2304** widescreen PNG. The initial noise preview is smaller. To try another size with the same prompt and seed, select **Copy settings to new tree** and change **Resolution** before creating the copy.

## Slow down the first two denoising steps

To give yourself more time to steer the composition, choose **Opening pace → Slower · 6 steps** when creating a tree. The first six advances cover the noise range that normally takes two. Each advance saves an editable checkpoint. For example, at step 2, change the prompt and select **Fork & advance** to try a different composition alongside the original branch.

On the default eight-step schedule, the five-step opening gives you 11 advances in total, and the six-step opening gives you 12. Later intervals keep their usual spacing. Each extra advance runs the model again, so the finished picture can differ even with the same seed. You can change the pace on the initial seed checkpoint before advancing. For a tree already underway, use **Copy settings to new tree** to try another pace from the same prompt and seed.

## Compare ceramic and glass

1. From a browser on the LAN, open the lab homepage. In the **API access** dialog, enter your key in **Radiance API key** and select **Connect**. To reopen the dialog, select the key icon (**API access**) at the top right. The key stays in the current browser tab. [Open the lab homepage](http://192.168.2.191:8000/v1/experiments/ui)
2. In the setup card enter **a red ceramic teapot on a white table**, set the seed to **42**, and select **Create tree**. Continue to step 5. Each thumbnail is a saved checkpoint. On desktop, hover over the latest thumbnail and click the faded **+** image to its right. The next checkpoint appears in that slot.
3. Click the step-4 thumbnail to select it and open its preview. Browse with the on-image arrows or the left and right arrow keys. Press Escape or click the empty margin around the image to return to the selected step. Change *ceramic* to *glass* in the inspector and select **Fork & advance**. The glass result appears on its own row beside the saved ceramic trajectory. Hover over either step-5 image and choose **Pin for compare**, then select the other step-5 image and close its preview to compare the pair in the inspector. Hover or focus the quotation mark on the fork connection to read the full prompt with the edited words highlighted. On a touchscreen, tap the quotation mark to read the prompt, or close a preview and tap **Actions** on the selected image. With a keyboard, focus an image and press Tab to reach its actions. Escape closes the tray.
4. Select **+ New tree** in the top toolbar. Enter the glass prompt and seed 42, then select **Create tree**. This starts an independent experiment at step zero in the same workspace. **Copy settings to new tree** also starts at zero and records where you copied the settings from.
5. Drag the background to pan, scroll or pinch to zoom, and use **Fit all** to find your roots. **Fit tree** frames the selected experiment. Each tree occupies its own group of rows. Continuing extends a row to the right. Forks appear beneath their parent, and the next independent tree moves down as the group grows. Use **Collapse subtree** on the first card of a tree or fork. Its latest step appears on top of the stack, and nested branches fold away. Click the stack to expand that subtree. **Collapse all** and **Expand all** act on the entire canvas. Zooming keeps your choices. Drag a root’s move handle to rearrange the workspace. Bookmark the URL to return to your selected checkpoint.
6. For a local intervention, hover over a checkpoint and choose **Add noise…**. Choose **Feathered rectangle** and drag over the teapot in the placement preview. Select **Preview noise** to see the field and mask, then advance or fork. On a phone, collapse the inspector to give the canvas more room.
7. After the final denoising step, select **Refine** to save another generation. You can change the prompt or seed, or apply noise, before refining again. After updating Radiance, its engine options, or model and adapter files, select **Continue**, **Fork**, or **Refine** on the same checkpoint. The worker uses the saved latent and requests the tree’s adapters by name and weight. Updated weights or engine settings may change the resulting image.

Open **Generation details** in the inspector to see the selected checkpoint’s UTC generation time and its manager and engine SHA-256 checksums. Downloaded preview and thumbnail PNGs carry the same values in the text fields `radiance.generated_at`, `radiance.manager_sha256`, and `radiance.engine_sha256`. Earlier checkpoints may have no recorded generation details.

For one-click sign-in, append `#connect=<percent-encoded-key>` to the lab URL. Encode the key with `encodeURIComponent`. The lab removes the fragment before making API requests and keeps the key for this browser tab. Keep the sign-in link private and use the resulting tree URL when bookmarking.

## Inspect an image at full size

Click a step on the branch canvas to select it and open the image across the browser window. The viewer fits the whole image first. It can show the canvas thumbnail while the full-resolution image loads. Recent images are cached in the tab so you can go back to compare details.

- Scroll over a detail or pinch with two fingers to zoom around it. Drag to pan. Double-click the image to zoom in, then double-click again to fit it.
- Choose **100%** (or press `1`) for native image pixels. Choose **Fit** (or press `0`) to see the whole image. The `+` and `−` controls also work from the keyboard.
- Use the on-image arrows or the `←` and `→` keys to browse adjacent steps. **Fullscreen** hides the browser chrome on supported browsers. **Close** returns to the canvas.

## Refine part of a finished image

1. Click a finished image on the branch canvas and choose **Refine area**. You can also open the editor on a later whole-image refinement. The image and its detail layers travel together when you reopen that checkpoint.
2. Zoom into a detail. Paint with **Brush**, outline a region with **Lasso**, or use **Erase** to remove part of the selection. Adjust the brush size and feathering before drawing. Use **Undo** to take back a stroke. Scroll to zoom around the pointer or use two fingers to pan and zoom on a touchscreen.
3. Move **Additional steps** from **+0** to **+1**. Press **Hold to compare** to show the source until you release it, or choose the split comparison under **View**. Previously viewed steps are cached. New steps initially render when you release the slider. The editor enables live scrubbing when its recent uncached previews consistently display in under a second. After reaching the end of the current slider range you can extend it.
4. Choose **Apply layer** to keep the displayed pass. Toggle the layer to compare it with the underlying image, or edit its mask and step count. Layers are ordered from top to bottom in the editor. Drag a layer by its handle or use the arrow buttons to reorder it. Changing a lower layer leaves the upper layer's saved pixels intact. Choose **Update from layers below** to sample it again using the layers currently visible beneath it.
5. Choose **Export PNG** for a full-resolution copy of the visible composition. The original generation and its continuation checkpoint stay available. The graph shows the composite on the existing card.

To qualify this path on a running host, the following command uses an isolated test tree, checks that a soft selection with a hole preserves every unselected pixel, compares the saved image with the preview, and exercises layer edits and ordering. Its reported times cover API requests and patch downloads.

```sh
python3 scripts/check-image-experiment.py --detail --size 512x512 --steps 2 --key-file runtime/manager/api-keys
```

Use `--detail-benchmark` to also open the running Lab in a fresh Chromium session and time the slider from input to visible pixels. The receipt breaks out the first preview, six one-step increments, and ten browser-cached scrubs for each of three lasso sizes. Install the pinned Playwright dependencies and Chromium using the browser test setup below. Set `CHROMIUM_PATH` if you use a system Chromium binary.

## Run the GPU parity check

The qualification script compares final pixels and continuation digests with uninterrupted generation, then exercises prompt edits, restarts, and noise replay. It runs GPU inference and stores the test trees, artifacts, and idempotency records in one temporary directory under the configured `experiment-store/.test-runs`. The script removes its own directory when it exits and prints the run ID, test tree IDs, and measured timings.

```sh
cd /opt/radiance
python3 scripts/check-image-experiment.py --key-file runtime/manager/api-keys
```

Run this command on the Radiance host with Pillow installed and an account that can write the experiment store. Supply `--config` if the manager uses a different `radiance.conf`. The qualification routes require a manager with test-store support and a loopback connection. For a remote Radiance host, SSH to that host and run the command there. If a process is killed before cleanup, remove only its run directory under `.test-runs` once its requests finish.

## Test the interface without a GPU

The browser fixture runs the production JavaScript modules with local responses, including concurrent tree creation and a failed request. Install the pinned development tools and Chromium once.

```sh
cd /opt/radiance/manager/tests/lab
npm ci
npx playwright-core install chromium
npm run typecheck
npm test
```
