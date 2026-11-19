import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import test from "node:test";
import {chromium} from "playwright-core";

const root = "/v1/experiments";
const base = "http://lab-rebuild.test" + root;
const assets = new URL("../../assets/experiments/", import.meta.url);
const types = {js: "text/javascript", css: "text/css", html: "text/html"};
const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOI8/YAAAH8APJ9MQ0ZAAAAAElFTkSuQmCC", "base64");
const failure = "pinned asset changed: /opt/radiance/build/bin/radiance";
const settings = {model: "krea2", stack: "base", adapters: [], prompt: "Red teapot", seed: 42};

function tree(id, prompt, seed, lastStep) {
  const revisions = Array.from({length: lastStep + 1}, (_, step) => ({
    id: id + "-" + step,
    step,
    total_steps: 8,
    parent: step ? id + "-" + (step - 1) : null,
    action: step ? "advance" : "create",
    address: "R@" + step,
    preview_kind: step === 0 ? "initial_noise" : step === 8 ? "final" : step > 8 ? "refined_image" : "clean_estimate",
    settings: step <= 8 ? settings : {...settings, prompt, seed},
    preview: root + "/" + id + "/artifacts/" + step + "/preview.png",
    thumbnail: root + "/" + id + "/artifacts/" + step + "/thumbnail.png",
  }));
  return {id, head: revisions.at(-1).id, revisions, locked: true};
}

test("a pinned R@8 failure survives reload and rebuild opens the R@9 refinement in a new tree", async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH || undefined});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 950}});
    page.setDefaultTimeout(8000);
    const prompt = "Red teapot with a glass handle";
    const seed = 203;
    const original = tree("original", prompt, seed, 8);
    const rebuilt = tree("rebuilt", prompt, seed, 9);
    const workspace = {id: "studio", name: "Studio", trees: [{id: original.id, x: 0, y: 0}]};
    const commands = [];
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("http://lab-rebuild.test/**", async route => {
      const path = new URL(route.request().url()).pathname.slice(root.length);
      if (path.startsWith("/ui")) {
        const file = path.slice(4) || "index.html";
        return route.fulfill({body: await readFile(new URL(file, assets)), contentType: types[file.split(".").pop()]});
      }
      if (path === "/options") return route.fulfill({json: {models: [{id: "krea2", profiles: [], adapters: []}]}});
      if (path === "/workspaces/studio") return route.fulfill({json: workspace});
      if (path === "/original") return route.fulfill({json: original});
      if (path === "/rebuilt") return route.fulfill({json: rebuilt});
      if (path.endsWith("/preview.png") || path.endsWith("/thumbnail.png")) {
        return route.fulfill({body: png, contentType: "image/png"});
      }
      if (path === "/original/continue") {
        commands.push(route.request().postDataJSON());
        return route.fulfill({status: 409, json: {error: {type: "experiment_pins_changed", message: failure}}});
      }
      if (path === "/workspaces/studio/trees") {
        const body = route.request().postDataJSON();
        commands.push(body);
        workspace.trees.push({id: rebuilt.id, x: body.x, y: body.y});
        return route.fulfill({json: {...workspace, command_tree: rebuilt.id}});
      }
      return route.fulfill({status: 404, json: {message: "Unexpected path " + path}});
    });

    await page.goto(base + "/ui#workspace/studio/" + original.head);
    await page.locator("#prompt").fill(prompt);
    await page.locator("#seed").fill(String(seed));
    await page.getByRole("button", {name: "Apply & refine", exact: true}).click();
    const operations = page.locator("#operations");
    const recovery = operations.getByRole("button", {name: "Rebuild & refine", exact: true});
    await recovery.waitFor();
    assert.match(await operations.textContent(), /saved with an earlier engine/);
    await page.reload();
    await recovery.waitFor();
    assert.match(await operations.textContent(), /saved with an earlier engine/);
    assert.equal(commands.length, 1);
    await recovery.click();
    await page.waitForURL(base + "/ui#workspace/studio/" + rebuilt.head);
    await operations.waitFor({state: "hidden"});
    assert.equal(await page.locator("#prompt").inputValue(), prompt);
    assert.equal(await page.locator("#seed").inputValue(), String(seed));
    const [failed, replacement] = commands;
    assert.equal(failed.expected_revision, original.head);
    assert.equal(replacement.rebuild, true);
    assert.equal(replacement.from_tree, original.id);
    assert.equal(replacement.from_revision, original.head);
    assert.equal(replacement.prompt, failed.prompt);
    assert.equal(replacement.seed, failed.seed);
    assert.notEqual(replacement.idempotency_key, failed.idempotency_key);
    assert.equal(await page.locator('.branch-card[data-node-id="original-8"]').count(), 1);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});
