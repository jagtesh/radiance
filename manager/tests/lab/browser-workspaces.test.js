import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import test from "node:test";
import {chromium} from "playwright-core";

const root = "/v1/experiments";
const assets = new URL("../../assets/experiments/", import.meta.url);
const types = {js: "text/javascript", css: "text/css", html: "text/html"};
const base = "http://lab-workspaces.test" + root;
const settings = {model: "krea2", stack: "default", prompt: "Kiln pottery", seed: 42};
const revision = (id, step, parent, action = "create") =>
  ({id, step, parent, action, total_steps: 8, settings, address: "R@" + step});

test("workspaces can be opened, created, renamed, and restored while operations finish in the background", async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH || undefined});
  const forkGate = Promise.withResolvers();
  try {
    const page = await browser.newPage({viewport: {width: 1380, height: 910}});
    page.setDefaultTimeout(8000);
    const workspaces = new Map([
      ["alpha", {id: "alpha", name: "Alpha studio", trees: [{id: "a-tree", x: 0, y: 0}]}],
      ["beta", {id: "beta", name: "Beta studio", trees: []}],
    ]);
    for (let index = 1; index <= 30; index++) {
      const id = "studio-" + index;
      workspaces.set(id, {id, name: "Studio " + index, trees: []});
    }
    const tree = {id: "a-tree", head: "tip", locked: true,
      revisions: [revision("source", 0, null), revision("tip", 1, "source", "continue")]};
    const writes = [];
    await page.route("http://lab-workspaces.test/**", async route => {
      const path = new URL(route.request().url()).pathname.slice(root.length);
      const write = route.request().method() === "POST";
      if (path.startsWith("/ui")) {
        const file = path.slice(4) || "index.html";
        return route.fulfill({body: await readFile(new URL(file, assets)), contentType: types[file.split(".").pop()]});
      }
      if (path === "/options") {
        return route.fulfill({json: {models: [{id: "krea2", profiles: [], adapters: []}]}});
      }
      if (path === "/workspaces" && !write) {
        return route.fulfill({json: {workspaces: [...workspaces.values()].map(({id, name, trees}) =>
          ({id, name, tree_count: trees.length}))}});
      }
      if (path === "/workspaces" && write) {
        const body = route.request().postDataJSON();
        writes.push(body);
        const value = {id: "new", name: body.name, trees: []};
        workspaces.set(value.id, value);
        return route.fulfill({json: value});
      }
      if (path === "/workspaces/new/name") {
        const body = route.request().postDataJSON();
        writes.push(body);
        const workspace = workspaces.get("new");
        workspace.name = body.name;
        return route.fulfill({json: workspace});
      }
      if (path.startsWith("/workspaces/")) {
        return route.fulfill({json: workspaces.get(path.split("/").at(-1))});
      }
      if (path === "/a-tree") return route.fulfill({json: tree});
      if (path === "/a-tree/fork") {
        await forkGate.promise;
        tree.revisions.push(revision("fork", 1, "source", "fork"));
        tree.head = "fork";
        return route.fulfill({json: {...tree, command_revision: "fork"}});
      }
      return route.fulfill({status: 404, json: {message: "Unexpected path " + path}});
    });

    await page.goto(base + "/ui");
    const picker = page.getByRole("dialog", {name: "Workspaces"});
    const trigger = page.locator("#workspaces");
    const source = page.locator('.branch-card[data-node-id="source"]');
    const tip = page.locator('.branch-card[data-node-id="tip"]');
    const pending = page.locator(".branch-card.is-pending");
    const prompt = page.locator("#prompt");
    await trigger.focus();
    await page.keyboard.press("Enter");
    const alpha = picker.getByRole("button", {name: "Alpha studio 1 tree"});
    await alpha.waitFor();
    assert.equal(await picker.getByLabel("New workspace name").isVisible(), false);
    assert.equal(await page.locator("#workspace-list").evaluate(list => list.scrollHeight > list.clientHeight), true);
    assert.equal(await picker.evaluate(picker => picker.scrollHeight === picker.clientHeight), true);
    const filter = picker.getByRole("textbox", {name: "Filter workspaces"});
    assert.equal(await filter.evaluate(input => input === document.activeElement), true);
    await filter.fill("STUDIO 2");
    const studio2 = picker.getByRole("button", {name: "Studio 2 0 trees"});
    await filter.press("ArrowDown");
    assert.equal(await studio2.evaluate(button => button === document.activeElement), true);
    assert.equal(await alpha.isVisible(), false);
    await studio2.press("Escape");
    assert.equal(await filter.inputValue(), "");
    assert.equal(await picker.isVisible(), true);
    await filter.fill("missing studio");
    assert.equal(await picker.getByRole("status").textContent(), "No workspaces match your filter.");
    assert.equal(await picker.getByRole("button", {name: "+ New workspace", exact: true}).isVisible(), true);
    await filter.press("Escape");
    await filter.press("ArrowDown");
    assert.equal(await alpha.evaluate(button => button === document.activeElement), true);
    await page.keyboard.press("End");
    assert.equal(await picker.getByRole("button", {name: "Studio 30 0 trees"}).evaluate(button =>
      button === document.activeElement), true);
    await page.keyboard.press("Tab");
    assert.equal(await picker.getByRole("button", {name: "+ New workspace", exact: true}).evaluate(button =>
      button === document.activeElement), true);
    await page.keyboard.press("Escape");
    await picker.waitFor({state: "hidden"});
    assert.equal(await trigger.evaluate(button => button === document.activeElement), true);
    await trigger.click();
    await alpha.click();
    await tip.waitFor();
    await source.click();
    await prompt.fill("Unsaved cobalt glaze");
    await trigger.click();
    page.once("dialog", dialog => dialog.dismiss());
    await picker.getByRole("button", {name: "Beta studio 0 trees"}).click();
    await picker.getByRole("button", {name: "Close", exact: true}).click();
    assert.match(page.url(), /#workspace\/alpha\/source$/);
    assert.equal(await prompt.inputValue(), "Unsaved cobalt glaze");

    await prompt.fill(settings.prompt);
    await source.hover();
    await page.getByRole("group", {name: "Node actions"}).getByRole("button", {name: /^Fork/}).click();
    await pending.waitFor();
    await trigger.click();
    await picker.getByRole("button", {name: "Beta studio 0 trees"}).click();
    await picker.waitFor({state: "hidden"});
    assert.match(page.url(), /#workspace\/beta$/);
    assert.equal(await pending.count(), 0);
    assert.equal(await page.getByRole("list", {name: "Pending operations"}).isVisible(), false);
    forkGate.resolve();

    await prompt.fill("Unsubmitted porcelain draft");
    await trigger.click();
    page.once("dialog", dialog => dialog.dismiss());
    await picker.getByRole("button", {name: "Alpha studio 1 tree"}).click();
    await picker.getByRole("button", {name: "Close", exact: true}).click();
    assert.equal(await prompt.inputValue(), "Unsubmitted porcelain draft");
    assert.match(page.url(), /#workspace\/beta$/);

    await trigger.click();
    page.once("dialog", dialog => dialog.accept());
    await picker.getByRole("button", {name: "Alpha studio 1 tree"}).click();
    await picker.waitFor({state: "hidden"});
    await page.locator('.branch-card[data-node-id="fork"]').waitFor();
    assert.match(page.url(), /#workspace\/alpha\/source$/);

    await page.setViewportSize({width: 320, height: 740});
    await trigger.click();
    const anchor = await trigger.boundingBox();
    const dropdown = await picker.boundingBox();
    assert.ok(dropdown.x >= 0 && dropdown.x + dropdown.width <= 320);
    assert.equal(await page.locator(".topbar").evaluate(header => header.scrollWidth <= header.clientWidth), true);
    assert.equal(await alpha.getAttribute("aria-current"), "true");
    assert.equal(await alpha.locator(".workspace-row-check").textContent(), "✓");
    assert.ok(dropdown.y >= anchor.y + anchor.height && dropdown.y - (anchor.y + anchor.height) < 12);
    await picker.getByRole("button", {name: "+ New workspace", exact: true}).click();
    await picker.getByLabel("New workspace name", {exact: true}).fill(" Test ceramics ");
    await picker.getByRole("button", {name: "Create workspace", exact: true}).click();
    await picker.waitFor({state: "hidden"});
    assert.match(page.url(), /#workspace\/new$/);
    assert.match(await trigger.textContent(), /Test ceramics/);
    await trigger.click();
    await picker.getByRole("button", {name: "Rename", exact: true}).click();
    await picker.getByLabel("Current workspace name").fill("Glaze studies");
    await picker.getByLabel("Current workspace name").press("Enter");
    await picker.getByRole("button", {name: "Glaze studies 0 trees"}).waitFor();
    assert.match(await trigger.textContent(), /Glaze studies/);
    assert.deepEqual(writes.map(({name}) => name), ["Test ceramics", "Glaze studies"]);
    assert.ok(writes.every(value => /^[a-f0-9]{32}$/.test(value.idempotency_key)));

    await page.mouse.click(5, 5);
    await picker.waitFor({state: "hidden"});
    await page.goto(base + "/ui");
    await trigger.getByText("Glaze studies").waitFor();
    assert.match(page.url(), /#workspace\/new$/);

    for (const id of workspaces.keys()) {
      if (id.startsWith("studio-")) workspaces.delete(id);
    }
    await trigger.click();
    await picker.getByRole("button", {name: "Glaze studies 0 trees"}).waitFor();
    assert.equal(await filter.isVisible(), false);
  } finally {
    forkGate.resolve();
    await browser.close();
  }
});
