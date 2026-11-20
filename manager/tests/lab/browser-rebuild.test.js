import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import test from "node:test";
import {chromium} from "playwright-core";

const root = "/v1/experiments";
const base = "http://lab-rebuild.test" + root;
const assets = new URL("../../assets/experiments/", import.meta.url);
const types = {js: "text/javascript", css: "text/css", html: "text/html"};
const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOI8/YAAAH8APJ9MQ0ZAAAAAElFTkSuQmCC", "base64");
const buildWarning = {code: "build_changed", message: "The engine build changed since this checkpoint was generated."};
const optionsWarning = {code: "engine_options_changed", message: "The engine options have changed."};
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

const pendingKey = "radiance-experiment-operations-v2";
const prompt = "Red teapot with a glass handle";
const seed = 203;
const original = tree("original", prompt, seed, 8);
const advanced = tree("original", prompt, seed, 9);
const provenance = {
  generated_at: "2026-11-20T04:00:00Z",
  manager_sha256: "1f".repeat(32),
  engine_sha256: "a0".repeat(32),
};
advanced.revisions.at(-1).provenance = provenance;
advanced.revisions.at(-1).warnings = [buildWarning, optionsWarning];

async function fixture(run, {continuation, savedLegacy = false} = {}) {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH || undefined});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 950}});
    page.setDefaultTimeout(8000);
    const rebuilt = tree("rebuilt", prompt, seed, 9);
    const workspace = {id: "studio", name: "Studio", trees: [{id: original.id, x: 0, y: 0}]};
    const commands = [];
    const errors = [];
    let existing = original;
    let workspaceReads = 0;
    page.on("pageerror", error => errors.push(error.message));
    await page.route("http://lab-rebuild.test/**", async route => {
      const path = new URL(route.request().url()).pathname.slice(root.length);
      if (path.startsWith("/ui")) {
        const file = path.slice(4) || "index.html";
        return route.fulfill({body: await readFile(new URL(file, assets)), contentType: types[file.split(".").pop()]});
      }
      if (path === "/options") return route.fulfill({json: {models: [{id: "krea2", profiles: [], adapters: []}]}});
      if (path === "/workspaces/studio") {
        workspaceReads += 1;
        if (savedLegacy && workspaceReads === 2) workspace.trees.push({id: rebuilt.id, x: 0, y: 300});
        return route.fulfill({json: workspace});
      }
      if (path === "/original") return route.fulfill({json: existing});
      if (path === "/rebuilt" && savedLegacy) return route.fulfill({json: rebuilt});
      if (path.endsWith("/preview.png") || path.endsWith("/thumbnail.png")) {
        return route.fulfill({body: png, contentType: "image/png"});
      }
      if (route.request().method() === "POST") {
        commands.push({path, body: route.request().postDataJSON()});
        if (path === "/original/noise-preview") {
          const preview = png.toString("base64");
          return route.fulfill({json: {preview_b64: preview, mask_b64: preview, warnings: [optionsWarning]}});
        }
        if (path === "/original/continue" && continuation) {
          const result = continuation(commands.length);
          if (result.saved) existing = advanced;
          return route.fulfill(result.response);
        }
      }
      return route.fulfill({status: 404, json: {message: "Unexpected path " + path}});
    });
    await run(page, commands);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

test("a build warning allows a noise proposal and refinement on the same tree", async () => {
  await fixture(async (page, commands) => {
    await page.goto(base + "/ui#workspace/studio/" + original.head);
    await page.locator("#prompt").fill(prompt);
    await page.locator("#seed").fill(String(seed));
    await page.locator("#noise-inspector summary").click();
    await page.locator("#noise-enabled").check();
    await page.getByRole("button", {name: "Preview noise", exact: true}).click();
    await page.locator("#noise-previews").waitFor();
    const proposalWarning = page.locator("#proposal-warning");
    await proposalWarning.waitFor();
    assert.equal(await proposalWarning.textContent(), optionsWarning.message);
    const refine = page.getByRole("button", {name: "Apply & refine", exact: true});
    const operations = page.locator("#operations");
    await operations.waitFor({state: "hidden"});
    assert.equal(await refine.isEnabled(), true);
    await refine.click();
    await page.waitForURL(base + "/ui#workspace/studio/" + advanced.head);
    await operations.waitFor({state: "hidden"});
    await proposalWarning.waitFor({state: "hidden"});
    assert.equal(await page.locator("#prompt").inputValue(), prompt);
    assert.equal(await page.locator("#seed").inputValue(), String(seed));
    assert.equal(commands.length, 2);
    assert.deepEqual(commands.map(command => command.path), ["/original/noise-preview", "/original/continue"]);
    assert.equal(commands[1].body.expected_revision, original.head);
    assert.deepEqual(commands[1].body.noise, commands[0].body.noise);
    await page.reload();
    const details = page.locator("#generation-details");
    await details.getByText("Warning", {exact: false}).first().click();
    assert.equal(await details.locator("#build-warning").textContent(), buildWarning.message + " " + optionsWarning.message);
    assert.equal(await details.locator("#build-warning").isVisible(), true);
    assert.equal(await details.locator("time").getAttribute("datetime"), provenance.generated_at);
    assert.equal(await details.locator("time").textContent(), provenance.generated_at);
    assert.equal(await details.locator("#manager-sha256").textContent(), provenance.manager_sha256);
    assert.equal(await details.locator("#engine-sha256").textContent(), provenance.engine_sha256);
    const parent = page.locator('.branch-card[data-node-id="original-8"]');
    assert.equal(await parent.count(), 1);
    await parent.click();
    await page.locator("#enlarged[open]").waitFor();
    await page.locator("#close-enlarged").click();
    await details.getByText("Generation details are unavailable for this checkpoint.").waitFor();
    assert.equal(await details.locator("#generation-provenance").isVisible(), false);
    assert.equal(await details.locator("#build-warning-label").isVisible(), false);
  }, {continuation: () => ({saved: true, response: {json: {...advanced, command_revision: advanced.head}}})});
});

for (const savedLegacy of [false, true]) {
  test(`refresh retires an earlier rebuild ${savedLegacy ? "with a saved result" : "without a saved result"}`, async () => {
    await fixture(async (page, commands) => {
      await page.addInitScript(({pendingKey, parent}) => {
        if (sessionStorage.getItem(pendingKey)) return;
        sessionStorage.setItem(pendingKey, JSON.stringify([["original-operation", {
          path: "/workspaces/studio/trees",
          body: {idempotency_key: "original-operation", rebuild: true, from_tree: "original", from_revision: parent},
          context: {workspace: "studio", revision: parent},
          label: "Rebuild & refine", owner: "studio", created: Date.now(),
        }]]));
      }, {pendingKey, parent: original.head});
      const url = base + "/ui#workspace/studio/" + original.head;
      await page.goto(url);
      const operations = page.locator("#operations");
      await operations.getByRole("button", {name: "Refresh workspace", exact: true}).click();
      await operations.waitFor({state: "hidden"});
      assert.equal(page.url(), url);
      assert.deepEqual(commands, []);
      assert.equal(await page.locator('#comparison option[value="rebuilt-9"]').count(), Number(savedLegacy));
      assert.equal(await page.evaluate(key => sessionStorage.getItem(key), pendingKey), "[]");
    }, {savedLegacy});
  });
}

test("a stale retry refreshes existing history and leaves its row dismissible", async () => {
  await fixture(async (page, commands) => {
    const url = base + "/ui#workspace/studio/" + original.head;
    await page.goto(url);
    await page.getByRole("button", {name: "Refine", exact: true}).click();
    const operations = page.locator("#operations");
    const retry = operations.getByRole("button", {name: /^Retry/});
    await retry.waitFor();
    await retry.click();
    await operations.getByRole("button", {name: /^Dismiss/}).waitFor();
    assert.match(await operations.textContent(), /already has a continuation/);
    assert.equal(await retry.count(), 0);
    assert.equal(await page.locator('#comparison option[value="original-9"]').count(), 1);
    assert.equal(page.url(), url);
    assert.equal(commands.length, 2);
    await page.reload();
    await operations.getByRole("button", {name: /^Dismiss/}).waitFor();
    assert.equal(await retry.count(), 0);
  }, {continuation: number => number === 1
    ? {response: {status: 502, json: {error: {type: "experiment_worker_error", message: "Worker stopped"}}}}
    : {saved: true, response: {status: 409, json: {error: {
      type: "conflict_error", message: "this branch already has a continuation",
    }}}}});
});
