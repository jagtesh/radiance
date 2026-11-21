import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import test from "node:test";
import {chromium} from "playwright-core";

const assets = new URL("../../assets/experiments/", import.meta.url);
const root = "/v1/experiments";
const baseImage = root + "/source/artifacts/final/preview.png";

test("a painted detail can be previewed, applied, and reopened on the same checkpoint", async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH || undefined});
  try {
    const page = await browser.newPage({viewport: {width: 1280, height: 900}});
    page.setDefaultTimeout(7000);
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    // Generate images of the exact dimensions the application sees on a 2x decoded checkpoint.
    const png = await page.evaluate(() => {
      const canvas = document.createElement("canvas");
      canvas.width = 384;
      canvas.height = 192;
      const g = canvas.getContext("2d");
      g.fillStyle = "#746149";
      g.fillRect(0, 0, 384, 192);
      return canvas.toDataURL().split(",")[1];
    });
    const revision = {id: "final", address: "R@2", step: 2, total_steps: 2, preview_kind: "final",
      action: "advance", preview: baseImage, thumbnail: baseImage,
      settings: {model: "krea2", stack: "base", adapters: [], seed: 42, prompt: "A clay teapot"}};
    const tree = {id: "source", locked: true, head: revision.id, revisions: [revision]};
    const workspace = {id: "workspace", name: "Detail test", trees: [{id: tree.id, x: 0, y: 0}]};
    const state = {version: 0, baseline: baseImage, canvas: baseImage, layers: []};
    const previews = [];
    const patch = root + "/source/detail/final/artifacts/sample/patch.png";
    const detail = "/source/detail/final";
    await page.route("http://lab-detail.test/**", async route => {
      const path = new URL(route.request().url()).pathname.slice(root.length);
      if (path.startsWith("/ui")) {
        const file = path.slice(4) || "index.html";
        return route.fulfill({body: await readFile(new URL(file, assets)),
          contentType: file.endsWith(".html") ? "text/html" : file.endsWith(".css") ? "text/css" : "text/javascript"});
      }
      if (path === "/options") return route.fulfill({json: {models: [{id: "krea2", profiles: [], adapters: []}]}});
      if (path === "/workspaces/workspace") return route.fulfill({json:workspace});
      if (path === "/source") return route.fulfill({json:tree});
      if (path === detail) return route.fulfill({json:state});
      if (path.endsWith(".png")) return route.fulfill({body: Buffer.from(png, "base64"), contentType: "image/png"});
      if (path === detail + "/preview") {
        const command = route.request().postDataJSON();
        const proposal = {id: "preview" + previews.length, selection: command.selection, step: command.step,
          context: baseImage, canvas: baseImage, denoiser_evaluations: 1, patch, layer_id: command.layer_id ?? null};
        previews.push(proposal);
        return route.fulfill({json: {...state, preview: proposal}});
      }
      if (path === detail + "/apply") {
        const command = route.request().postDataJSON();
        const preview = previews.find(p => p.id === command.preview_id);
        assert.ok(preview && command.idempotency_key);
        assert.equal(command.expected_version, state.version);
        state.layers = [{...preview, id: "l1", name: "Detail 1", visible: true, stale: false}];
        state.version++;
        revision.detail = {version:state.version, layer_count:1, canvas:baseImage};
        return route.fulfill({json:{...state, command_layer:"l1"}});
      }
      return route.fulfill({status:404, json:{message:"Unexpected fixture route " + path}});
    });
    await page.goto("http://lab-detail.test" + root + "/ui#workspace/workspace/final");
    const card = page.locator('.branch-card[data-node-id="final"]');
    await card.click();
    const openEditor = page.locator("#enlarged-detail");
    await openEditor.click();
    const editor = page.locator("#detail-editor");
    await editor.waitFor();
    await page.waitForFunction(() => document.querySelector("#detail-image").naturalWidth === 384 ||
      document.querySelector("#detail-before").naturalWidth === 384);
    const image = await page.locator("#detail-image-plane").boundingBox();
    const x = image.x + image.width * 0.5, y = image.y + image.height * 0.5;
    await page.mouse.move(x, y);
    await page.mouse.down();
    await page.mouse.move(x + image.width / 10, y + image.height / 10, {steps:5});
    await page.mouse.up();
    await page.locator("#detail-steps").evaluate(slider => {
      slider.value = "1";
      slider.dispatchEvent(new Event("input", {bubbles:true}));
      slider.dispatchEvent(new Event("change", {bubbles:true}));
    });
    await page.locator("#detail-apply").click();
    await page.waitForFunction(() => document.querySelector("#detail-layers")?.querySelector("li")?.querySelector("button"));
    assert.equal(state.layers.length, 1);
    assert.equal(tree.revisions.length, 1);
    const {selection, step} = state.layers[0];
    assert.equal(step, 1);
    assert.ok(selection.width > 0 && selection.width < 384 && selection.height < 192);
    assert.ok(selection.x < 192 && selection.x + selection.width > 192, "mask uses source-pixel coordinates");
    assert.ok(selection.mask_b64.length > 0);
    await page.locator("#detail-close").click();
    await page.reload();
    await card.click();
    await openEditor.click();
    await page.waitForFunction(() => document.querySelector("#detail-layers")?.querySelector("li")?.querySelector("button"));
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});
