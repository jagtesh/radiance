import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import test from "node:test";
import {chromium} from "playwright-core";

const root = "/v1/experiments";
const assets = new URL("../../assets/experiments/", import.meta.url);
const pngBase64 = "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAeklEQVR4nO3PUQkAIBTAwFfTdrazhiH8OITBAtzm7PV1wwUNaEEDWtCAFjSgBQ1oQQNa0IAWNKAFDWhBA1rQgBY0oAUNaEEDWtCAFjSgBQ1oQQNa0IAWNKAFDWhBA1rQgBY0oAUNaEEDWtCAFjSgBQ1oQQNa0IAWPHYBe30Bw7RmNo0AAAAASUVORK5CYII=";
const png = Buffer.from(pngBase64, "base64");
const types = {js: "text/javascript", css: "text/css", html: "text/html"};

function revision(tree, id, address, step, parent, prompt, action) {
  return {
    id, address, step, parent, action, total_steps: 8,
    preview_kind: step ? "clean_estimate" : "initial_noise",
    settings: {model: "krea2", stack: "default", adapters: [], prompt, seed: 71},
    preview: `${root}/${tree}/artifacts/${id}/preview.png`,
    thumbnail: `${root}/${tree}/artifacts/${id}/thumbnail.png`,
  };
}

test("forks keep their source while another tree is inspected, compared, and masked", async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH || undefined});
  const forkGate = Promise.withResolvers();
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 950}});
    const errors = [];
    const forkRequests = [];
    const thumbnails = new Set();
    const noiseRequests = [];
    const workspace = {id: "workspace", trees: [{id: "one", x: 0, y: 0}, {id: "two", x: 0, y: 420}]};
    const source = revision("one", "source", "R@0", 0, null, "ceramic teapot", "create");
    const first = revision("one", "first", "R@1", 1, "source", "ceramic teapot", "advance");
    const second = revision("two", "second", "R@0", 0, null, "paper sculpture", "create");
    const fork = revision("one", "forked", "R/0b@1", 1, "source", "glass teapot", "fork");
    const one = {id: "one", head: first.id, locked: true, revisions: [source, first]};
    const two = {id: "two", head: second.id, locked: false, revisions: [second]};

    page.on("pageerror", error => errors.push(error.message));
    await page.route("http://lab-branches.test/**", async route => {
      const path = new URL(route.request().url()).pathname.slice(root.length);
      if (path.startsWith("/ui")) {
        const file = path.slice(4) || "index.html";
        return route.fulfill({body: await readFile(new URL(file, assets)), contentType: types[file.split(".").pop()]});
      }
      if (path === "/options") return route.fulfill({json: {models: [{id: "krea2", profiles: [], adapters: []}]}});
      if (path === "/workspaces/workspace") return route.fulfill({json: workspace});
      if (path === "/one") return route.fulfill({json: one});
      if (path === "/two") return route.fulfill({json: two});
      if (path.endsWith("/thumbnail.png")) thumbnails.add(path);
      if (path.endsWith("/preview.png") || path.endsWith("/thumbnail.png")) {
        return route.fulfill({body: png, contentType: "image/png"});
      }
      if (path === "/one/fork") {
        forkRequests.push(route.request().postDataJSON());
        await forkGate.promise;
        one.head = fork.id;
        one.revisions.push(fork);
        return route.fulfill({json: {...one, command_revision: fork.id}});
      }
      if (path === "/two/noise-preview") {
        noiseRequests.push(route.request().postDataJSON());
        return route.fulfill({json: {preview_b64: pngBase64, mask_b64: pngBase64}});
      }
      return route.fulfill({status: 404, json: {message: "Unexpected fixture path " + path}});
    });

    await page.goto("http://lab-branches.test" + root + "/ui#workspace/workspace/source");
    await page.locator("#compare-current").click();
    assert.equal(await page.locator("#fork").textContent(), "Fork & advance");
    await page.locator("#prompt").fill("glass teapot");
    await page.getByRole("button", {name: "Fork", exact: true}).click();
    await page.locator(".branch-card.is-pending").waitFor();
    assert.equal(forkRequests[0].expected_revision, "source");
    assert.equal(forkRequests[0].prompt, "glass teapot");

    await page.getByRole("button", {name: /paper sculpture/}).click();
    await page.locator("#compare-prompt").waitFor();
    assert.match(await page.locator("#compare-prompt").textContent(), /ceramic teapot/);
    assert.match(await page.locator("#used-prompt").textContent(), /paper sculpture/);
    await page.locator("#enlarge-before").click();
    await page.locator("#enlarged[open]").waitFor();
    await page.locator("#close-enlarged").click();

    await page.locator("#noise-inspector summary").click();
    await page.locator("#noise-enabled").check();
    await page.locator("#placement").selectOption("rectangle");
    await page.locator("#enlarge-placement").click();
    await page.locator("#enlarged[open]").waitFor();
    const box = await page.locator("#enlarged-frame").boundingBox();
    await page.mouse.move(box.x + box.width / 4, box.y + box.height / 4);
    await page.mouse.down();
    await page.mouse.move(box.x + 3 * box.width / 4, box.y + 3 * box.height / 4);
    await page.mouse.up();
    await page.locator("#close-enlarged").click();
    await page.locator("#preview-noise").click();
    await page.locator("#noise-previews").waitFor();
    assert.deepEqual(noiseRequests[0].noise.mask, {x: .25, y: .25, width: .5, height: .5, feather: .12});

    forkGate.resolve();
    await page.getByRole("button", {name: /^R\/0b@1 ·/}).waitFor();
    assert.match(page.url(), /\/second$/);
    assert.match(await page.locator("#used-prompt").textContent(), /paper sculpture/);
    await page.getByRole("button", {name: /^R\/0b@1 ·/}).click();
    assert.match(await page.locator("#used-prompt").textContent(), /glass teapot/);
    assert.match(await page.locator("#used-action").textContent(), /Fork.*R@0.*prompt/);
    await page.locator("#branch-canvas svg text", {hasText: "ceramic → glass"}).waitFor({state: "attached"});
    assert.ok(thumbnails.has("/one/artifacts/source/thumbnail.png"));
    assert.deepEqual(errors, []);
  } finally {
    forkGate.resolve();
    await browser.close();
  }
});
