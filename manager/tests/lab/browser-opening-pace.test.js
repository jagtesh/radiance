import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import test from "node:test";
import {chromium} from "playwright-core";

const root = "/v1/experiments";
const assets = new URL("../../assets/experiments/", import.meta.url);
const types = {js: "text/javascript", css: "text/css", html: "text/html"};

test("opening pace can be saved, branched, and copied to a new tree", async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH || undefined});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 950}});
    page.setDefaultTimeout(8000);
    const errors = [];
    const requests = new Map();
    const settings = {model: "krea2", stack: "default", adapters: [], prompt: "ceramic teapot", seed: 71};
    const original = {id: "original", address: "R@0", step: 0, action: "create", total_steps: 8, settings};
    const updated = {...original, id: "updated", parent: original.id, action: "edit", total_steps: 11,
      settings: {...settings, opening_steps: 5}};
    const first = {...updated, id: "first", parent: updated.id, action: "continue", address: "R@1", step: 1};
    const forked = {...first, id: "forked", parent: first.id, action: "fork", address: "R/1a@2", step: 2,
      settings: {...first.settings, prompt: "glass teapot"}};
    const copied = {...original, id: "copied", total_steps: 12,
      settings: {...forked.settings, opening_steps: 6}};
    const workspace = {id: "workspace", trees: [{id: "source", x: 0, y: 0}]};
    const tree = {id: "source", head: original.id, locked: false, revisions: [original]};
    const responses = new Map([
      ["/source/edit", updated], ["/source/continue", first], ["/source/fork", forked],
    ]);

    page.on("pageerror", error => errors.push(error.message));
    await page.route("http://lab-opening-pace.test/**", async route => {
      const path = new URL(route.request().url()).pathname.slice(root.length);
      if (path.startsWith("/ui")) {
        const file = path.slice(4) || "index.html";
        return route.fulfill({body: await readFile(new URL(file, assets)), contentType: types[file.split(".").pop()]});
      }
      if (path === "/options") return route.fulfill({json: {models: [{id: "krea2", profiles: [], adapters: []}]}});
      if (path === "/workspaces/workspace") return route.fulfill({json: workspace});
      if (path === "/source") return route.fulfill({json: tree});
      if (path === "/copy") return route.fulfill({json: {id: "copy", head: copied.id, locked: false, revisions: [copied]}});
      if (path === "/workspaces/workspace/trees") {
        const body = route.request().postDataJSON();
        requests.set(path, body);
        workspace.trees.push({id: "copy", x: body.x, y: body.y});
        return route.fulfill({json: {...workspace, command_tree: "copy"}});
      }
      const revision = responses.get(path);
      if (revision) {
        requests.set(path, route.request().postDataJSON());
        tree.head = revision.id;
        tree.revisions.push(revision);
        tree.locked = revision.step > 0;
        return route.fulfill({json: {...tree, command_revision: revision.id}});
      }
      return route.fulfill({status: 404, json: {message: "Unexpected fixture path " + path}});
    });

    await page.goto("http://lab-opening-pace.test" + root + "/ui#workspace/workspace/original");
    const pace = page.getByLabel("Opening pace", {exact: true});
    const summary = page.locator("#opening-pace-summary");
    const save = page.locator("#save-setup");
    await pace.waitFor();
    assert.equal(await pace.inputValue(), "2");
    assert.equal(await summary.isVisible(), false);
    assert.equal(await save.isVisible(), false);

    await pace.selectOption("5");
    await save.click();
    await page.waitForURL(/\/updated$/);
    assert.equal(requests.get("/source/edit").opening_steps, 5);
    assert.equal(await pace.inputValue(), "5");
    await page.locator("#continue").click();
    await page.waitForURL(/\/first$/);
    assert.equal(requests.get("/source/continue").opening_steps, undefined);
    assert.equal(await pace.isVisible(), false);
    assert.match(await summary.textContent(), /Slower · 5 steps/);
    assert.match(await page.locator("#progress").textContent(), /Step 1 of 11/);

    await page.locator("#prompt").fill("glass teapot");
    await page.getByRole("button", {name: "Fork & advance", exact: true}).click();
    await page.waitForURL(/\/forked$/);
    assert.equal(requests.get("/source/fork").expected_revision, first.id);
    assert.equal(requests.get("/source/fork").prompt, "glass teapot");
    assert.equal(requests.get("/source/fork").opening_steps, undefined);
    assert.match(await page.locator("#progress").textContent(), /Step 2 of 11/);

    await page.locator("#copy-tree").click();
    assert.equal(await pace.inputValue(), "5");
    await pace.selectOption("6");
    await page.locator("#create").click();
    await page.waitForURL(/\/copied$/);
    const creation = requests.get("/workspaces/workspace/trees");
    assert.equal(creation.from_tree, "source");
    assert.equal(creation.from_revision, forked.id);
    assert.equal(creation.opening_steps, 6);
    assert.equal(await pace.inputValue(), "6");

    await page.locator("#copy-tree").click();
    assert.equal(await pace.inputValue(), "6");
    await pace.selectOption("2");
    assert.equal(await pace.inputValue(), "2");
    await page.locator("#cancel-draft").click();
    assert.equal(await pace.inputValue(), "6");
    await page.locator("#new-tree").click();
    assert.equal(await pace.inputValue(), "2");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});
