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

test("contextual actions target their checkpoint and preserve unrelated edits", async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH || undefined});
  const forkGate = Promise.withResolvers();
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 950}});
    page.setDefaultTimeout(8000);
    const errors = [];
    const forkRequests = [];
    const continueRequests = [];
    const createRequests = [];
    const thumbnails = new Set();
    const noiseRequests = [];
    const workspace = {id: "workspace", trees: [{id: "one", x: 0, y: 0}, {id: "two", x: 0, y: 420}]};
    const source = revision("one", "source", "R@0", 0, null, "ceramic teapot", "create");
    const first = revision("one", "first", "R@1", 1, "source", "ceramic teapot", "advance");
    const firstFork = revision("one", "first-fork", "R/1a@2", 2, "first", "porcelain teapot", "fork");
    const laterFork = revision("one", "later-fork", "R/1b@2", 2, "first", "marble teapot", "fork");
    const nestedFork = revision("one", "nested-fork", "R/1a/2a@3", 3, firstFork.id, "glazed teapot", "fork");
    const second = {...revision("two", "second", "R@0", 0, null, "paper sculpture", "create"), total_steps: 1};
    const fork = revision("one", "forked", "R/0b@1", 1, "source", "glass teapot", "fork");
    const final = {...revision("two", "paper-done", "R@1", 1, "second", "paper sculpture", "continue"),
      total_steps: 1, preview_kind: "final"};
    const one = {id: "one", head: first.id, locked: true, revisions: [source, first, firstFork, laterFork, nestedFork]};
    const two = {id: "two", head: second.id, locked: false, revisions: [second]};
    const copied = revision("copy", "copied", "R@0", 0, null, "paper sculpture", "create");
    const copy = {id: "copy", head: copied.id, locked: false, revisions: [copied]};

    page.on("pageerror", error => errors.push(error.message));
    await page.route("http://lab-branches.test/**", async route => {
      const path = new URL(route.request().url()).pathname.slice(root.length);
      if (path.startsWith("/ui")) {
        const file = path.slice(4) || "index.html";
        return route.fulfill({body: await readFile(new URL(file, assets)), contentType: types[file.split(".").pop()]});
      }
      if (path === "/options") return route.fulfill({json: {models: [{id: "krea2", profiles: [], adapters: []}]}});
      if (path === "/workspaces/workspace") return route.fulfill({json: workspace});
      if (path === "/workspaces/workspace/trees") {
        const body = route.request().postDataJSON();
        createRequests.push(body);
        workspace.trees.push({id: "copy", x: body.x, y: body.y});
        return route.fulfill({json: {...workspace, command_tree: "copy"}});
      }
      if (path === "/copy") return route.fulfill({json: copy});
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
      if (path === "/two/continue") {
        continueRequests.push(route.request().postDataJSON());
        two.head = final.id;
        two.locked = true;
        two.revisions.push(final);
        return route.fulfill({json: {...two, command_revision: final.id}});
      }
      if (path === "/two/noise-preview") {
        noiseRequests.push(route.request().postDataJSON());
        return route.fulfill({json: {preview_b64: pngBase64, mask_b64: pngBase64}});
      }
      return route.fulfill({status: 404, json: {message: "Unexpected fixture path " + path}});
    });

    await page.goto("http://lab-branches.test" + root + "/ui#workspace/workspace/source");
    const tray = page.getByRole("group", {name: "Node actions"});
    const sourceCard = page.getByRole("button", {name: /^R@0 ·.*ceramic teapot/});
    const firstCard = page.locator('.branch-card[data-node-id="first"]');
    const secondCard = page.getByRole("button", {name: /^R@0 ·.*paper sculpture/});
    const viewer = page.locator("#enlarged");
    const title = page.locator("#enlarged-title");
    const previousImage = viewer.getByRole("button", {name: "Previous image"});
    const nextImage = viewer.getByRole("button", {name: "Next image"});
    const expectPreview = address => viewer.getByRole("heading", {name: `${address} ·`}).waitFor();
    await page.locator("#prompt").fill("glass teapot");
    await page.locator("#noise-inspector summary").click();
    await page.locator("#noise-enabled").check();
    await page.locator("#noise-seed").fill("81");
    await page.locator("#placement").selectOption("rectangle");
    async function assertUnsavedInspector() {
      assert.equal(await page.locator("#prompt").inputValue(), "glass teapot");
      assert.equal(await page.locator("#prompt").getAttribute("title"), "Original prompt: ceramic teapot");
      assert.equal(await page.locator("#noise-enabled").isChecked(), true);
      assert.equal(await page.locator("#noise-seed").inputValue(), "81");
      assert.equal(await page.locator("#placement").inputValue(), "rectangle");
      assert.match(page.url(), /\/source$/);
    }
    await sourceCard.click();
    await assertUnsavedInspector();
    await page.locator("#enlarged[open]").waitFor();
    await expectPreview("R@0");
    assert.equal(await previousImage.getAttribute("aria-disabled"), "true");
    await nextImage.click();
    await expectPreview("R@1");
    await page.keyboard.press("ArrowRight");
    await expectPreview("R/1a@2");
    await page.keyboard.press("ArrowRight");
    await expectPreview("R/1a/2a@3");
    assert.equal(await nextImage.getAttribute("aria-disabled"), "true");
    await page.keyboard.press("ArrowRight");
    await expectPreview("R/1a/2a@3");
    await page.keyboard.press("ArrowLeft");
    await expectPreview("R/1a@2");
    await previousImage.click();
    await expectPreview("R@1");
    await page.keyboard.press("ArrowLeft");
    await expectPreview("R@0");
    await page.waitForFunction(() => document.querySelector("#enlarged-image").naturalWidth > 0);
    const imageBox = await page.locator("#enlarged-image").boundingBox();
    await page.mouse.click(imageBox.x + imageBox.width / 2, imageBox.y + imageBox.height / 2);
    assert.equal(await viewer.isVisible(), true);
    const frame = await page.locator("#enlarged-frame").boundingBox();
    const leftGap = imageBox.x - frame.x;
    const topGap = imageBox.y - frame.y;
    assert.ok(Math.max(leftGap, topGap) > 5, "the viewer has a letterbox outside the image");
    const x = leftGap > topGap ? frame.x + leftGap / 2 : frame.x + frame.width / 2;
    const y = leftGap > topGap ? frame.y + frame.height / 2 : frame.y + topGap / 2;
    await page.mouse.click(x, y);
    await viewer.waitFor({state: "hidden"});
    await assertUnsavedInspector();
    await page.locator("#noise-enabled").uncheck();

    await firstCard.click({modifiers: ["Shift"]});
    assert.equal(await page.locator("#comparison").inputValue(), "first");
    assert.equal(await viewer.isVisible(), false);
    await page.locator("#compare-current").click();

    await firstCard.hover();
    await tray.getByRole("button", {name: "Preview", exact: true}).click();
    await page.locator("#enlarged[open]").waitFor();
    assert.match(await page.locator("#enlarged-title").textContent(), /^R@1/);
    assert.match(page.url(), /\/source$/);
    assert.equal(await page.locator("#prompt").inputValue(), "glass teapot");
    await page.locator("#close-enlarged").click();

    await firstCard.hover();
    await tray.getByRole("button", {name: "Pin for compare", exact: true}).click();
    assert.equal(await page.locator("#comparison").inputValue(), "first");
    await firstCard.hover();
    await tray.getByRole("button", {name: "Unpin comparison", exact: true}).click();
    assert.equal(await page.locator("#comparison").inputValue(), "");
    await page.locator("#compare-current").click();

    await sourceCard.hover();
    assert.equal(await tray.getByRole("button", {name: "Continue", exact: true}).count(), 0);
    await tray.getByRole("button", {name: "Fork & advance", exact: true}).click();
    await page.locator(".branch-card.is-pending").waitFor();
    assert.equal(forkRequests[0].expected_revision, "source");
    assert.equal(forkRequests[0].prompt, "glass teapot");

    await sourceCard.hover();
    assert.equal(await tray.getByRole("button", {name: "Fork & advance", exact: true}).count(), 0);
    await page.getByRole("button", {name: "Fit all", exact: true}).click();
    await secondCard.hover();
    await tray.getByRole("button", {name: "Add noise…", exact: true}).click();
    assert.equal(await page.locator("#preview-noise").evaluate(button => document.activeElement === button), true);
    assert.equal(await page.locator("#noise-enabled").isChecked(), true);
    assert.equal(noiseRequests.length, 0);
    assert.equal(continueRequests.length, 0);
    await page.locator("#compare-prompt").waitFor();
    assert.match(await page.locator("#compare-prompt").textContent(), /ceramic teapot/);
    assert.equal(await page.locator("#prompt").getAttribute("placeholder"), "paper sculpture");
    await page.locator("#enlarge-before").click();
    await page.locator("#enlarged[open]").waitFor();
    await page.locator("#close-enlarged").click();

    await page.locator("#placement").selectOption("rectangle");
    await page.locator("#enlarge-placement").click();
    await page.locator("#enlarged[open]").waitFor();
    assert.equal(await previousImage.isVisible(), false);
    assert.equal(await nextImage.isVisible(), false);
    await page.keyboard.press("ArrowRight");
    assert.equal(await title.textContent(), "Place noise rectangle");
    await page.waitForFunction(() => document.querySelector("#enlarged-image").naturalWidth > 0);
    const box = await page.locator("#enlarged-image").boundingBox();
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
    assert.equal(await page.locator("#prompt").getAttribute("placeholder"), "paper sculpture");
    await sourceCard.click();
    await expectPreview("R@0");
    await nextImage.click();
    await expectPreview("R@1");
    await page.keyboard.press("Escape");
    await viewer.waitFor({state: "hidden"});
    const forkCard = page.getByRole("button", {name: /^R\/0b@1 ·/});
    await forkCard.locator(".branch-thumbnail").click();
    await expectPreview("R/0b@1");
    await forkCard.and(page.locator('[aria-current="true"]')).waitFor();
    assert.match(page.url(), /\/forked$/);
    await page.keyboard.press("ArrowLeft");
    await expectPreview("R@0");
    assert.equal(await forkCard.getAttribute("aria-current"), "true");
    assert.match(page.url(), /\/forked$/);
    await page.keyboard.press("ArrowRight");
    await expectPreview("R/0b@1");
    await page.locator("#close-enlarged").click();
    assert.equal(await page.locator("#prompt").getAttribute("placeholder"), "glass teapot");
    assert.match(await page.locator("#used-action").textContent(), /Fork.*R@0.*prompt/);
    await page.getByRole("button", {name: "Fit all", exact: true}).click();
    const edit = page.getByRole("button", {name: "View edit at R/0b@1", exact: true});
    await edit.hover();
    const note = page.getByRole("tooltip");
    assert.equal(await note.locator("p").textContent(), "glass teapot");
    assert.equal(await note.locator("mark").textContent(), "glass");
    await edit.focus();
    await page.keyboard.press("Escape");
    await note.waitFor({state: "hidden"});
    assert.match(page.url(), /\/forked$/);
    await page.locator("#prompt").fill("unsaved blue glass teapot");
    await forkCard.hover();
    await tray.getByRole("button", {name: "Apply & continue", exact: true}).waitFor();

    await secondCard.hover();
    await tray.getByRole("button", {name: "Continue", exact: true}).waitFor();
    assert.equal(await tray.getByRole("button", {name: "Add noise…", exact: true}).count(), 0);
    assert.equal(await tray.getByRole("button", {name: "Copy settings", exact: true}).count(), 0);
    await tray.getByRole("button", {name: "Continue", exact: true}).click();
    const finalCard = page.locator('.branch-card[data-node-id="paper-done"]');
    await finalCard.waitFor();
    assert.equal(continueRequests[0].expected_revision, "second");
    assert.equal(continueRequests[0].prompt, undefined);
    assert.equal(continueRequests[0].seed, undefined);
    assert.equal(continueRequests[0].noise, undefined);
    assert.match(page.url(), /\/forked$/);
    assert.equal(await page.locator("#prompt").inputValue(), "unsaved blue glass teapot");
    assert.equal(await page.locator("#prompt").getAttribute("title"), "Original prompt: glass teapot");

    await finalCard.hover();
    await tray.getByRole("button", {name: "Preview", exact: true}).waitFor();
    await tray.getByRole("button", {name: "Refine", exact: true}).waitFor();
    await tray.getByRole("button", {name: "Fork & refine", exact: true}).waitFor();
    for (const action of ["Continue", "Fork & advance", "Add noise…"]) {
      assert.equal(await tray.getByRole("button", {name: action, exact: true}).count(), 0);
    }
    await page.locator("#prompt").fill("glass teapot");
    await finalCard.hover();
    await tray.getByRole("button", {name: "Copy settings", exact: true}).click();
    assert.equal(await page.locator("#prompt").inputValue(), "paper sculpture");
    assert.equal(await page.locator("#seed").inputValue(), "71");
    await page.locator("#create").waitFor();
    assert.equal(createRequests.length, 0);
    await firstCard.hover();
    await tray.getByRole("button", {name: "Preview", exact: true}).waitFor();
    assert.equal(await tray.getByRole("button", {name: "Copy settings", exact: true}).count(), 0);
    assert.equal(await tray.getByRole("button", {name: "Add noise…", exact: true}).count(), 0);
    await page.locator("#create").click();
    await page.waitForURL(/\/copied$/);
    assert.equal(createRequests[0].from_tree, "two");
    assert.equal(createRequests[0].from_revision, "paper-done");
    assert.ok(thumbnails.has("/one/artifacts/source/thumbnail.png"));
    assert.deepEqual(errors, []);
  } finally {
    forkGate.resolve();
    await browser.close();
  }
});
