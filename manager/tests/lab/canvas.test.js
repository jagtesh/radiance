import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import test from "node:test";
import {chromium} from "playwright-core";

import {CARD_HEIGHT, ROW_PITCH, displayCards, isForkPoint, layoutNodes, subtreeRows} from "../../assets/experiments/canvas-layout.js";

function chain(count, treeId = "first") {
  return Array.from({length: count}, (_, step) => ({
    id: treeId + step,
    parentId: step ? treeId + (step - 1) : null,
    step, address: "R@" + step, treeId,
  }));
}

test("fork append preserves the main row and a collapsed root hides all descendant rows", () => {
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
  const collapsed = displayCards(after.byId, new Set(["first0"]));
  const stack = collapsed.forNode.get("first0");
  assert.equal(stack.id, "first0");
  assert.equal(stack.first.node.id, "first0");
  assert.equal(stack.item.node.id, "first499");
  assert.equal(stack.count, 500);
  assert.equal(stack.x, before.byId.get("first0").x);
  for (const id of ["first7", "first20", "first450", "first499"]) {
    assert.equal(collapsed.forNode.get(id), stack);
  }
  for (const id of ["fork", "fork-next", "nested"]) assert.equal(collapsed.forNode.has(id), false);
  for (const id of ["restart", "second1"]) {
    assert.equal(collapsed.forNode.get(id).count, 1);
    assert.notEqual(collapsed.forNode.get(id), stack);
  }
  const forkCollapsed = displayCards(after.byId, new Set(["fork"]));
  assert.equal(forkCollapsed.forNode.get("fork").item.node.id, "fork-next");
  assert.equal(forkCollapsed.forNode.has("nested"), false);
  assert.equal(forkCollapsed.forNode.get("first8").collapsed, false);
  assert.deepEqual([...subtreeRows(after.byId, ["fork"])], ["fork", "nested"]);
  assert.deepEqual([...subtreeRows(after.byId, ["first0"])], ["first0", "fork", "nested"]);
  const expanded = displayCards(after.byId, new Set());
  assert.equal(expanded.cards.length, after.byId.size);
  assert.equal(expanded.forNode.get("first20").count, 1);
});

test("a fork from the tip hides under its collapsed parent before a continuation is added", () => {
  const nodes = chain(12);
  const layout = layoutNodes([...nodes, {
    id: "fork-at-tip", parentId: "first11", step: 12, treeId: "first", address: "R/11a@12", action: "fork",
  }], "workspace");
  const source = layout.byId.get("first11");
  assert.equal(source.children.length, 1);
  assert.equal(isForkPoint(source, layout.byId), true);
  const collapsed = displayCards(layout.byId, new Set(["first0"]));
  assert.equal(collapsed.forNode.get("first11").item.node.id, "first11");
  assert.equal(collapsed.forNode.get("first11").count, 12);
  assert.equal(collapsed.forNode.has("fork-at-tip"), false);
});

test("collapsed rows keep the last completed step while a command is pending or failed", () => {
  for (const status of [{pending: true}, {failure: "Worker busy"}]) {
    const operation = {id: "working", parentId: "first3", step: 4, address: "R@4", treeId: "first", ...status};
    const layout = layoutNodes([...chain(4), operation], "workspace");
    const collapsed = displayCards(layout.byId, new Set(["first0"]));
    assert.equal(collapsed.cards.length, 1);
    const [stack] = collapsed.cards;
    assert.equal(stack.item.node.id, "first3");
    assert.equal(stack.count, 4);
    assert.equal(stack.operation, operation);
  }
});

test("late forks and continuations keep their tree together across updates and reloads", () => {
  const first = chain(3);
  const second = chain(2, "second");
  const third = chain(1, "third");
  // Existing workspaces may have saved only enough space for the original root rows.
  const placements = [{id: "first", x: 60, y: 0}, {id: "second", x: 20, y: 222}, {id: "third", x: 0, y: 2100}];
  const initial = [...first, ...second, ...third];
  const before = layoutNodes(initial, "workspace", placements);
  const fork = {...first[1], id: "fork", address: "R/0b@1", action: "fork"};
  const sibling = {...first[2], id: "sibling", address: "R/1b@2", action: "fork"};
  const nested = {...first[2], id: "nested", parentId: fork.id, address: "R/0b/1b@2", action: "fork"};
  const continuation = {...first[2], id: "continued", parentId: fork.id, address: "R/0b@2", action: "continue"};
  const secondFork = {...second[1], id: "second-fork", address: "R/0b@1", action: "fork"};
  const nodes = [...initial, fork, sibling, secondFork, nested, continuation];
  const layout = layoutNodes(nodes, "workspace", placements, before);
  const reloaded = layoutNodes(nodes, "workspace", placements);
  assert.deepEqual(layout, reloaded);

  const rowOrigins = ["first0", "fork", "nested", "sibling"].map(id => layout.byId.get(id));
  assert.deepEqual(rowOrigins.map(item => item.y), [0, ROW_PITCH, 2 * ROW_PITCH, 3 * ROW_PITCH]);
  assert.equal(layout.byId.get("first2").y, rowOrigins[0].y);
  assert.equal(layout.byId.get("continued").y, rowOrigins[1].y);
  assert.ok(layout.byId.get("continued").x > rowOrigins[1].x);
  assert.equal(layout.byId.get("continued").rowId, fork.id);
  assert.deepEqual(layout.byId.get(fork.id).children, ["nested", "continued"]);

  const firstBounds = layout.trees.get("first");
  const secondBounds = layout.trees.get("second");
  const thirdBounds = layout.trees.get("third");
  assert.equal(firstBounds.height, 3 * ROW_PITCH + CARD_HEIGHT);
  assert.ok(secondBounds.y >= firstBounds.y + firstBounds.height);
  assert.equal(secondBounds.x, 20);
  assert.equal(layout.byId.get("second-fork").y, secondBounds.y + ROW_PITCH);
  assert.ok(thirdBounds.y >= secondBounds.y + secondBounds.height);
  assert.equal(thirdBounds.y, before.trees.get("third").y);
  assert.ok(layout.nextPlacement.y >= thirdBounds.y + thirdBounds.height);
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
        actions() { return {preview: true, compare: true, fork: true}; },
        onEnlarge(id) { window.interactions.push(["enlarge", id]); },
        onPlace(id, x, y) {
          window.interactions.push(["place", id, x, y]);
          settings.placements = [...settings.placements.filter(placement => placement.id !== id), {id, x, y}];
          canvas.update({...settings});
        },
        loadThumbnail(id, signal) {
          signal.throwIfAborted();
          const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" data-revision="${id}"><rect width="24" height="24" fill="orange"/></svg>`;
          return Promise.resolve(new Blob([svg], {type: "image/svg+xml"}));
        },
      });
      canvas.update({...settings});
      window.canvasFixture = {canvas, settings};
    }
    const branch = [
      {id: "fork", parentId: "first7", step: 8, address: "R/7b@8", action: "fork", treeId: "first"},
      {id: "fork9", parentId: "fork", step: 9, address: "R/7b@9", treeId: "first"},
      {id: "fork10", parentId: "fork9", step: 10, address: "R/7b@10", treeId: "first"},
      {id: "nested", parentId: "fork9", step: 10, address: "R/7b/9b@10", action: "fork", treeId: "first"},
    ];
    const nodes = [...chain(500), ...branch, ...chain(5, "second")];
    await page.evaluate(mountFixture, nodes);

    const viewport = page.locator(".branch-viewport");
    const cards = page.locator(".branch-card");
    const zoom = page.locator(".branch-zoom");
    const stacks = page.locator(".branch-card.is-stack");
    const fitAll = page.getByRole("button", {name: "Fit all", exact: true});
    const fitTree = page.getByRole("button", {name: "Fit tree", exact: true});
    const primaryToggle = page.locator('.branch-row-toggle[data-row-id="first0"]');
    const secondaryToggle = page.locator('.branch-row-toggle[data-row-id="second0"]');
    const forkToggle = page.locator('.branch-row-toggle[data-row-id="fork"]');
    const afterPaint = () => page.evaluate(() => new Promise(requestAnimationFrame));
    async function reveal(id) {
      await page.evaluate(id => window.canvasFixture.canvas.reveal(id), id);
      await afterPaint();
    }
    function mountedCardPosition(id) {
      return page.locator(`.branch-card[data-node-id="${id}"]`).evaluate(card => {
        const {m41, m42} = new DOMMatrix(card.style.transform);
        return [m41, m42];
      });
    }
    async function cardPosition(id) {
      await reveal(id);
      return mountedCardPosition(id);
    }
    async function zoomToDetails() {
      for (let i = 0; i < 35 && Number.parseFloat(await zoom.textContent()) < 60; i++) {
        await page.getByRole("button", {name: "Zoom in"}).click();
      }
    }
    await cards.first().waitFor({state: "attached"});
    await afterPaint();
    assert.equal(await stacks.count(), 0);
    await fitAll.click();
    await fitTree.click();
    await afterPaint();
    assert.equal(await stacks.count(), 0);
    await viewport.focus();
    await viewport.press("+");
    await viewport.press("End");
    await page.locator('.branch-card[aria-current=true][aria-label^="R@4 ·"]').waitFor();
    await viewport.press("Enter");
    assert.deepEqual(await page.evaluate(() => window.interactions.pop()), ["enlarge", "second4"]);
    await viewport.press("Home");
    await page.locator('.branch-card[aria-current=true][aria-label^="R@0 ·"]').waitFor();
    await viewport.press("c");
    await zoomToDetails();
    await page.locator(".branch-card[aria-current=true]").hover();
    await page.getByRole("button", {name: "Fork & advance", exact: true}).click();
    assert.deepEqual(await page.evaluate(() => window.interactions.slice(0, 2)), [
      ["compare", "first0"], ["fork", "first0"],
    ]);

    const selectedCard = page.locator(".branch-card[aria-current=true]");
    const tray = page.getByRole("group", {name: "Node actions"});
    const previewAction = tray.getByRole("button", {name: "Preview", exact: true});
    await viewport.press("Home");
    await previewAction.waitFor();
    await selectedCard.press("Tab");
    assert.equal(await previewAction.evaluate(button => document.activeElement === button), true);
    await previewAction.press("Escape");
    await tray.waitFor({state: "hidden"});
    assert.equal(await selectedCard.evaluate(button => document.activeElement === button), true);
    await page.getByRole("button", {name: "Actions", exact: true}).tap();
    await previewAction.waitFor();
    await previewAction.tap();
    assert.deepEqual(await page.evaluate(() => window.interactions.at(-1)), ["enlarge", "first0"]);
    await page.evaluate(() => { window.interactions.length = 0; });
    await selectedCard.tap();
    assert.deepEqual(await page.evaluate(() => window.interactions), [["enlarge", "first0"]]);

    const initialZoom = await zoom.textContent();
    await page.getByRole("button", {name: "Zoom in"}).click();
    await afterPaint();
    assert.notEqual(await zoom.textContent(), initialZoom);
    assert.ok(await cards.count() < 20);
    await afterPaint();
    assert.equal(await stacks.count(), 0);
    await viewport.press("End");
    await viewport.press("Home");
    await page.waitForFunction(() => document.querySelector('.branch-card[aria-current=true] img')?.naturalWidth > 0);
    await page.locator('.branch-card[aria-current=true]').dblclick();
    assert.deepEqual(await page.evaluate(() => window.interactions.at(-1)), ["enlarge", "first0"]);
    const movingNodes = ["first0", "first1", "fork", "fork10", "nested"];
    const positionsBeforeDrag = [];
    for (const id of movingNodes) positionsBeforeDrag.push(await cardPosition(id));
    const secondBeforeDrag = await cardPosition("second0");
    await reveal("first0");
    const rootMove = page.locator('.branch-move[data-tree-move="first"]');
    const moveBox = await rootMove.boundingBox();
    await page.mouse.move(moveBox.x + moveBox.width / 2, moveBox.y + moveBox.height / 2);
    await page.mouse.down();
    await page.mouse.move(moveBox.x + moveBox.width / 2 + 35, moveBox.y + moveBox.height / 2 + 18, {steps: 4});
    await page.mouse.up();
    const movement = await page.evaluate(() => window.interactions.at(-1));
    assert.deepEqual(movement.slice(0, 2), ["place", "first"]);
    assert.ok(movement[2] > 0 && movement[3] > 0);
    for (const [index, id] of movingNodes.entries()) {
      const position = await cardPosition(id);
      for (const [axis, coordinate] of position.entries()) {
        assert.ok(Math.abs(coordinate - positionsBeforeDrag[index][axis] - movement[axis + 2]) < 0.01);
      }
    }
    const secondAfterDrag = await cardPosition("second0");
    assert.equal(secondAfterDrag[0], secondBeforeDrag[0]);
    assert.ok(secondAfterDrag[1] >= (await cardPosition("nested"))[1] + CARD_HEIGHT);
    await reveal("first0");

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
    assert.equal(await stacks.count(), 0);

    // The local control is anchored to the beginning of its own row.
    await viewport.press("Home");
    await zoomToDetails();
    await primaryToggle.click();
    await fitAll.click();
    const primaryStack = stacks.filter({has: page.locator(".branch-address", {hasText: /^R@499$/})});
    const forkStack = stacks.filter({has: page.locator(".branch-address", {hasText: /^R\/7b@10$/})});
    const secondaryStack = stacks.filter({has: page.locator(".branch-address", {hasText: /^R@4$/})});
    await primaryStack.waitFor({state: "attached"});
    assert.equal(await primaryToggle.getAttribute("aria-expanded"), "false");
    assert.equal(await forkToggle.count(), 0);
    assert.equal(await cards.filter({hasText: /^R\/7b/}).count(), 0);
    assert.equal(await secondaryToggle.getAttribute("aria-expanded"), "true");
    assert.equal(await stacks.count(), 1);
    assert.match(await primaryStack.textContent(), /500 steps/);
    await page.waitForFunction(() =>
      Array.from(document.querySelectorAll(".branch-card.is-stack img")).some(image => image.naturalWidth > 0));
    const thumbnail = await primaryStack.locator(".branch-thumbnail").evaluate(async image =>
      (await fetch(image.src)).text());
    assert.match(thumbnail, /data-revision="first499"/);

    // The fork can be collapsed independently after expanding its parent.
    await secondaryToggle.click();
    await primaryToggle.click();
    await reveal("fork");
    await forkToggle.click();
    await forkStack.waitFor({state: "attached"});
    const nestedToggle = page.locator('.branch-row-toggle[data-row-id="nested"]');
    assert.equal(await nestedToggle.count(), 0);
    await reveal("first0");
    await primaryToggle.click();
    await fitAll.click();
    await primaryStack.waitFor({state: "attached"});
    await secondaryStack.waitFor({state: "attached"});
    assert.equal(await forkStack.count(), 0);
    assert.equal(await stacks.count(), 2);
    assert.equal(await page.evaluate(() => window.canvasFixture.settings.focusedId), "first0");

    await page.reload();
    await page.evaluate(mountFixture, nodes);
    await fitAll.click();
    await primaryStack.waitFor({state: "attached"});
    await secondaryStack.waitFor({state: "attached"});
    assert.equal(await forkStack.count(), 0);

    await page.evaluate(() => {
      const {canvas, settings} = window.canvasFixture;
      settings.treeId = "other-workspace";
      canvas.update({...settings});
    });
    await fitAll.click();
    await afterPaint();
    assert.equal(await stacks.count(), 0);
    await page.evaluate(() => {
      const {canvas, settings} = window.canvasFixture;
      settings.treeId = "workspace";
      canvas.update({...settings});
    });
    await fitAll.click();
    await primaryStack.waitFor({state: "attached"});
    await secondaryStack.waitFor({state: "attached"});
    assert.equal(await forkStack.count(), 0);

    // Expanding the parent also expands the previously collapsed fork.
    await primaryStack.press("Space");
    await primaryStack.waitFor({state: "detached"});
    await reveal("nested");
    await nestedToggle.waitFor({state: "attached"});
    assert.equal(await forkStack.count(), 0);
    await reveal("second0");
    await secondaryStack.locator(".branch-thumbnail").click();
    await secondaryStack.waitFor({state: "detached"});
    assert.equal(await page.evaluate(() => window.canvasFixture.settings.focusedId), "first0");
    assert.deepEqual(await page.evaluate(() => window.interactions), []);

    await page.getByRole("button", {name: "Collapse all", exact: true}).click();
    await fitAll.click();
    await primaryStack.waitFor({state: "attached"});
    await secondaryStack.waitFor({state: "attached"});
    assert.equal(await forkStack.count(), 0);
    assert.equal(await stacks.count(), 2);
    await primaryToggle.click();
    await primaryStack.waitFor({state: "detached"});
    assert.equal(await forkStack.count(), 0);
    assert.equal(await secondaryToggle.getAttribute("aria-expanded"), "false");
    await page.getByRole("button", {name: "Expand all", exact: true}).click();
    await fitAll.click();
    await fitTree.click();
    await afterPaint();
    assert.equal(await stacks.count(), 0);

    const compactNodes = [...chain(2), {...branch[0], parentId: "first0", step: 1, address: "R/0b@1"}, ...chain(1, "second")];
    await page.evaluate(nodes => {
      const {canvas, settings} = window.canvasFixture;
      settings.treeId = "drag-preview";
      settings.nodes = nodes;
      settings.placements = [{id: "first", x: 0, y: 0}, {id: "second", x: 0, y: 250}];
      canvas.update({...settings});
    }, compactNodes);
    await fitAll.click();
    await afterPaint();
    const treeRoots = () => Promise.all([mountedCardPosition("first0"), mountedCardPosition("second0")]);
    const beforeCrossing = await treeRoots();
    assert.ok(beforeCrossing[1][1] >= beforeCrossing[0][1] + ROW_PITCH + CARD_HEIGHT);
    const scale = await world.evaluate(el => new DOMMatrix(el.style.transform).a);
    const pointerTravel = (beforeCrossing[1][1] + 25 - beforeCrossing[0][1]) * scale;
    async function crossSecondTree() {
      const handle = await rootMove.boundingBox();
      const x = handle.x + handle.width / 2;
      const y = handle.y + handle.height / 2;
      await page.mouse.move(x, y);
      await page.mouse.down();
      await page.mouse.move(x, y + pointerTravel, {steps: 4});
      await afterPaint();
      const preview = await treeRoots();
      assert.ok(preview[0][1] >= preview[1][1] + CARD_HEIGHT);
      assert.ok(preview[1][1] < beforeCrossing[1][1]);
      assert.deepEqual(await page.evaluate(() => window.interactions), []);
      return preview;
    }
    await crossSecondTree();
    await page.keyboard.press("Escape");
    await page.mouse.up();
    await afterPaint();
    assert.deepEqual(await treeRoots(), beforeCrossing);
    assert.deepEqual(await page.evaluate(() => window.interactions), []);

    const preview = await crossSecondTree();
    await page.mouse.up();
    await afterPaint();
    assert.deepEqual(await treeRoots(), preview);
    assert.deepEqual(await page.evaluate(() => window.interactions.map(event => event.slice(0, 2))), [["place", "first"]]);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});
