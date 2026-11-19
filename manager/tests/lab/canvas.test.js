import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import test from "node:test";
import {chromium} from "playwright-core";

import {displayCards, isForkPoint, layoutNodes} from "../../assets/experiments/canvas-layout.js";

function chain(count, treeId = "first") {
  return Array.from({length: count}, (_, step) => ({
    id: treeId + step,
    parentId: step ? treeId + (step - 1) : null,
    step, address: "R@" + step, treeId,
  }));
}

test("fork append preserves existing positions and collapsing preserves fork points", () => {
  const initial = chain(500);
  const before = layoutNodes(initial, "workspace");
  const branches = [
    {id: "fork", parentId: "first7", step: 8, action: "fork", address: "R/7b@8", treeId: "first"},
    {id: "fork-next", parentId: "fork", step: 9, address: "R/7b@9", treeId: "first"},
    {id: "nested", parentId: "fork", step: 9, address: "R/7b/8b@9", treeId: "first"},
    {id: "restart", parentId: "first1", step: 0, address: "R/1b@0", treeId: "first", independent: true},
  ];
  const after = layoutNodes([...initial, ...branches, ...chain(2, "second")], "workspace");
  for (const {node, x, y} of before.byId.values()) {
    assert.equal(after.byId.get(node.id).x, x);
    assert.equal(after.byId.get(node.id).y, y);
  }
  assert.deepEqual(after.byId.get("first7").children, ["first8", "fork"]);
  assert.deepEqual(after.byId.get("fork").children, ["fork-next", "nested"]);
  assert.notEqual(after.byId.get("nested").row, after.byId.get("fork-next").row);
  assert.equal(after.byId.get("restart").parentId, null);
  assert.equal(after.byId.get("restart").x, after.byId.get("first0").x);
  const first = after.trees.get("first");
  assert.ok(after.trees.get("second").y > first.y + first.height);
  const collapsed = displayCards(after.byId, new Set(["first0"]), new Set(["first450"]));
  assert.ok(collapsed.cards.length < 25);
  for (const id of ["first7", "first450", "fork", "nested", "restart"]) {
    assert.equal(collapsed.forNode.get(id).count, 1);
  }
  assert.ok(collapsed.forNode.get("first20").count > 1);
  assert.equal(collapsed.forNode.get("second1").count, 1);
  const expanded = displayCards(after.byId, new Set(), new Set());
  assert.equal(expanded.cards.length, after.byId.size);
  assert.equal(expanded.forNode.get("first20").count, 1);
});

test("a fork from the tip remains visible before an ordinary continuation is added", () => {
  const nodes = chain(12);
  const layout = layoutNodes([...nodes, {
    id: "fork-at-tip", parentId: "first11", step: 12, treeId: "first", address: "R/11a@12", action: "fork",
  }], "workspace");
  const source = layout.byId.get("first11");
  assert.equal(source.children.length, 1);
  assert.equal(isForkPoint(source, layout.byId), true);
  assert.equal(displayCards(layout.byId, new Set(["first0"]), new Set()).forNode.get("first11").count, 1);
});

test("forks added after an independent tree preserve its lanes", () => {
  const first = chain(2);
  const second = chain(2, "second");
  const placements = [{id: "first", x: 0, y: 0}, {id: "second", x: 0, y: 222}];
  const secondaryFork = {...second[1], id: "secondary-fork", action: "fork"};
  const earlierLayout = layoutNodes([...first, ...second, secondaryFork], "workspace", placements);
  const primaryFork = {...first[1], id: "primary-fork", action: "fork"};
  const layout = layoutNodes([...first, primaryFork, ...second, secondaryFork], "workspace", placements, earlierLayout);

  for (const item of earlierLayout.byId.values()) {
    assert.equal(layout.byId.get(item.node.id).y, item.y);
  }
  const forkY = layout.byId.get(primaryFork.id).y;
  assert.ok(forkY >= layout.trees.get("second").y + layout.trees.get("second").height);
});

test("canvas virtualizes 500 expanded steps and handles manual row collapse, zoom, focus and movement", async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH || undefined});
  try {
    const page = await browser.newPage({viewport: {width: 1000, height: 700}, hasTouch: true});
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    const modules = new URL("../../assets/experiments/", import.meta.url);
    await page.route("http://canvas.test/**", route => {
      const file = new URL(route.request().url()).pathname.slice(1);
      if (!file) return route.fulfill({
        contentType: "text/html",
        body: '<link rel="stylesheet" href="/styles.css"><link rel="stylesheet" href="/canvas.css"><main id="host"></main>',
      });
      return readFile(new URL(file, modules)).then(body => route.fulfill({
        contentType: file.endsWith("css") ? "text/css" : "text/javascript",
        body,
      }));
    });
    await page.goto("http://canvas.test/");
    async function mountFixture(nodes) {
      const {createBranchCanvas} = await import("/canvas.js");
      const settings = {treeId: "workspace", nodes, focusedId: "first0", comparisonId: null, placements: []};
      window.interactions = [];
      const canvas = createBranchCanvas(document.querySelector("#host"), {
        onFocus(id) {
          settings.focusedId = id;
          canvas.update({...settings});
        },
        onCompare(id) {
          window.interactions.push(["compare", id]);
          settings.comparisonId = id;
          canvas.update({...settings});
        },
        onFork(id) { window.interactions.push(["fork", id]); },
        onEnlarge(id) { window.interactions.push(["enlarge", id]); },
        onPlace(id, x, y) {
          window.interactions.push(["place", id, x, y]);
          settings.placements = [{id, x, y}];
          canvas.update({...settings});
        },
        loadThumbnail(id, signal) {
          signal.throwIfAborted();
          const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"><rect width="24" height="24" fill="orange"/></svg>';
          return Promise.resolve(new Blob([svg], {type: "image/svg+xml"}));
        },
      });
      canvas.update({...settings});
      window.canvasFixture = {canvas, settings};
    }
    const nodes = [...chain(500), ...chain(5, "second")];
    await page.evaluate(mountFixture, nodes);

    const viewport = page.locator(".branch-viewport");
    const cards = page.locator(".branch-card");
    const zoom = page.locator(".branch-zoom");
    const ranges = page.locator(".branch-card.is-range");
    const fitAll = page.getByRole("button", {name: "Fit all", exact: true});
    const fitTree = page.getByRole("button", {name: "Fit tree", exact: true});
    const collapseRow = page.getByRole("button", {name: "Collapse row", exact: true});
    const expandRow = page.getByRole("button", {name: "Expand row", exact: true});
    const afterPaint = () => page.evaluate(() => new Promise(requestAnimationFrame));
    await cards.first().waitFor({state: "attached"});
    await afterPaint();
    assert.equal(await ranges.count(), 0);
    await fitAll.click();
    await fitTree.click();
    await afterPaint();
    assert.equal(await ranges.count(), 0);
    await viewport.focus();
    await viewport.press("+");
    await viewport.press("End");
    await page.locator('.branch-card[aria-current=true][aria-label^="R@4 ·"]').waitFor();
    await viewport.press("Enter");
    assert.deepEqual(await page.evaluate(() => window.interactions.pop()), ["enlarge", "second4"]);
    await viewport.press("Home");
    await page.locator('.branch-card[aria-current=true][aria-label^="R@0 ·"]').waitFor();
    await viewport.press("c");
    await page.getByRole("button", {name: "Fork", exact: true}).click();
    assert.deepEqual(await page.evaluate(() => window.interactions.slice(0, 2)), [
      ["compare", "first0"], ["fork", "first0"],
    ]);

    // Move to a detailed view before exercising viewport virtualization.
    await viewport.press("Home");
    const initialZoom = await zoom.textContent();
    for (let i = 0; i < 35 && Number.parseFloat(await zoom.textContent()) < 60; i++) {
      await page.getByRole("button", {name: "Zoom in"}).click();
    }
    assert.notEqual(await zoom.textContent(), initialZoom);
    assert.ok(await cards.count() < 20);
    await afterPaint();
    assert.equal(await ranges.count(), 0);
    await viewport.press("End");
    await viewport.press("Home");
    await page.waitForFunction(() => document.querySelector('.branch-card[aria-current=true] img')?.naturalWidth > 0);
    await page.locator('.branch-card[aria-current=true]').dblclick();
    assert.deepEqual(await page.evaluate(() => window.interactions.at(-1)), ["enlarge", "first0"]);
    const rootMove = page.getByRole("button", {name: "Move tree with the arrow keys or drag"}).first();
    const moveBox = await rootMove.boundingBox();
    await page.mouse.move(moveBox.x + moveBox.width / 2, moveBox.y + moveBox.height / 2);
    await page.mouse.down();
    await page.mouse.move(moveBox.x + moveBox.width / 2 + 35, moveBox.y + moveBox.height / 2 + 18, {steps: 4});
    await page.mouse.up();
    const movement = await page.evaluate(() => window.interactions.at(-1));
    assert.deepEqual(movement.slice(0, 2), ["place", "first"]);
    assert.ok(movement[2] > 0 && movement[3] > 0);

    const box = await viewport.boundingBox();
    const world = page.locator(".branch-world");
    const startTransform = await world.evaluate(el => el.style.transform);
    await page.mouse.move(box.x + 50, box.y + 30);
    await page.mouse.down();
    await page.mouse.move(box.x + 100, box.y + 80, {steps: 4});
    await page.mouse.up();
    await page.waitForFunction(previous => document.querySelector(".branch-world").style.transform !== previous, startTransform);

    const afterPan = await world.evaluate(el => el.style.transform);
    await page.evaluate(async () => {
      const {canvas, settings} = window.canvasFixture;
      settings.focusedId = "second1";
      settings.nodes.push({
        id: "working", parentId: "first0", step: 1, address: "Pending step",
        treeId: "first", pending: true, action: "fork",
      });
      canvas.update({...settings});
      await new Promise(requestAnimationFrame);
    });
    assert.equal(await world.evaluate(el => el.style.transform), afterPan);
    await page.reload();
    await page.evaluate(mountFixture, nodes);
    await page.waitForFunction(transform => document.querySelector(".branch-world").style.transform === transform, afterPan);

    const session = await page.context().newCDPSession(page);
    const x = Math.round(box.x + box.width / 2);
    const y = Math.round(box.y + box.height / 2);
    const beforePinch = await zoom.textContent();
    await session.send("Input.dispatchTouchEvent", {
      type: "touchStart", touchPoints: [{x: x - 100, y, id: 1}, {x: x + 100, y, id: 2}],
    });
    await session.send("Input.dispatchTouchEvent", {
      type: "touchMove", touchPoints: [{x: x - 30, y, id: 1}, {x: x + 30, y, id: 2}],
    });
    await session.send("Input.dispatchTouchEvent", {type: "touchEnd", touchPoints: []});
    await page.waitForFunction(previous => document.querySelector(".branch-zoom").textContent !== previous, beforePinch);
    await fitAll.click();
    await fitTree.click();
    await afterPaint();
    assert.equal(await ranges.count(), 0);

    // Collapse the first row, then select the other tree and collapse its row independently.
    await viewport.press("Home");
    await collapseRow.click();
    await expandRow.waitFor();
    await fitAll.click();
    const primaryRange = ranges.filter({hasText: /Steps 1[–-]498/});
    const secondaryRange = ranges.filter({hasText: /Steps 1[–-]3/});
    await primaryRange.waitFor({state: "attached"});
    assert.equal(await secondaryRange.count(), 0);
    await expandRow.click();
    await primaryRange.waitFor({state: "detached"});
    await collapseRow.click();
    await viewport.press("End");
    await collapseRow.click();
    await fitAll.click();
    await secondaryRange.waitFor({state: "attached"});

    await page.reload();
    await page.evaluate(mountFixture, nodes);
    await fitAll.click();
    await primaryRange.waitFor({state: "attached"});
    await secondaryRange.waitFor({state: "attached"});

    await page.evaluate(() => {
      const {canvas, settings} = window.canvasFixture;
      settings.treeId = "other-workspace";
      canvas.update({...settings});
    });
    await fitAll.click();
    await afterPaint();
    assert.equal(await ranges.count(), 0);
    await page.evaluate(() => {
      const {canvas, settings} = window.canvasFixture;
      settings.treeId = "workspace";
      canvas.update({...settings});
    });
    await fitAll.click();
    await primaryRange.waitFor({state: "attached"});
    await secondaryRange.waitFor({state: "attached"});
    await secondaryRange.click();
    await fitAll.click();
    await primaryRange.waitFor({state: "attached"});
    assert.equal(await secondaryRange.count(), 0);

    await page.getByRole("button", {name: "Collapse all", exact: true}).click();
    await fitAll.click();
    await primaryRange.waitFor({state: "attached"});
    await secondaryRange.waitFor({state: "attached"});
    await page.getByRole("button", {name: "Expand all", exact: true}).click();
    await fitAll.click();
    await fitTree.click();
    await afterPaint();
    assert.equal(await ranges.count(), 0);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});
