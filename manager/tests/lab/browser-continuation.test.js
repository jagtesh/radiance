import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import test from "node:test";
import {chromium} from "playwright-core";

const assets = new URL("../../assets/experiments/", import.meta.url);

test("desktop continuation turns the hover ghost into the pending and completed checkpoint", async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH || undefined});
  try {
    const page = await browser.newPage({viewport: {width: 1100, height: 850}});
    page.setDefaultTimeout(8000);
    await page.route("http://continuation.test/**", async route => {
      const file = new URL(route.request().url()).pathname.slice(1);
      if (!file) return route.fulfill({
        contentType: "text/html",
        body: '<link rel="stylesheet" href="/styles.css"><link rel="stylesheet" href="/canvas.css"><div id="host"></div>',
      });
      return route.fulfill({
        body: await readFile(new URL(file, assets)),
        contentType: file.endsWith(".css") ? "text/css" : "text/javascript",
      });
    });
    await page.goto("http://continuation.test/");
    await page.evaluate(async () => {
      const {createBranchCanvas} = await import("/canvas.js");
      const parent = {id: "source", address: "R@0", step: 0, parentId: null};
      const child = {id: "completed", address: "R@1", step: 1, parentId: "source", action: "continue"};
      const state = {treeId: "tree", nodes: [parent], focusedId: parent.id, comparisonId: null};
      const canvas = createBranchCanvas(document.querySelector("#host"), {
        onFocus() {},
        onCompare() {},
        onFork() {},
        actions: id => ({continuation: id === parent.id && state.nodes.length === 1}),
        onContinue: id => {
          window.continuedSource = id;
          state.nodes = [parent, {...child, id: "pending", pending: true}];
          canvas.update(state);
        },
        loadThumbnail: () => Promise.resolve(new Blob()),
      });
      canvas.update(state);
      window.completeContinuation = () => {
        state.nodes = [parent, child];
        canvas.update(state);
      };
      window.resetContinuation = () => {
        state.nodes = [parent];
        canvas.update(state);
        canvas.fit();
      };
    });

    const source = page.locator('.branch-card[data-node-id="source"]');
    const ghost = page.locator(".branch-continuation-ghost");
    const actions = page.getByRole("button", {name: "Actions", exact: true});
    await source.waitFor();
    assert.equal(await actions.count(), 0);
    await source.hover();
    await ghost.waitFor();
    const sourceBounds = await source.boundingBox();
    const ghostBounds = await ghost.boundingBox();
    const middleY = sourceBounds.y + sourceBounds.height / 2;
    assert.equal(ghostBounds.y, sourceBounds.y);
    assert.equal(ghostBounds.width, sourceBounds.width);
    assert.equal(ghostBounds.height, sourceBounds.height);
    assert.ok(ghostBounds.x > sourceBounds.x + sourceBounds.width);
    await page.mouse.move(ghostBounds.x + ghostBounds.width / 2, middleY, {steps: 12});
    await page.mouse.down();
    await page.mouse.up();
    const pending = page.locator(".branch-card.is-pending");
    await pending.waitFor();
    assert.equal(await page.evaluate(() => window.continuedSource), "source");
    assert.deepEqual(await pending.boundingBox(), ghostBounds);
    assert.equal(await ghost.isVisible(), false);

    await page.evaluate(() => window.completeContinuation());
    const completed = page.locator('.branch-card[data-node-id="completed"]');
    await completed.waitFor();
    assert.deepEqual(await completed.boundingBox(), ghostBounds);
    assert.equal(await pending.count(), 0);

    await page.setViewportSize({width: 375, height: 850});
    await page.evaluate(() => window.resetContinuation());
    await completed.waitFor({state: "detached"});
    await source.hover();
    const edge = page.locator(".branch-continuation-edge");
    await edge.waitFor();
    const clippedSource = await source.boundingBox();
    const clippedGhost = await ghost.boundingBox();
    assert.ok(clippedGhost.x + clippedGhost.width > 375);
    const edgeBounds = await edge.boundingBox();
    assert.equal(edgeBounds.y + edgeBounds.height / 2, clippedSource.y + clippedSource.height / 2);
    await edge.click();
    await pending.waitFor();
    const revealed = await pending.boundingBox();
    assert.ok(revealed.x + revealed.width < 375);
    assert.equal(revealed.y, clippedGhost.y);
    await page.evaluate(() => window.completeContinuation());
    await completed.waitFor();
    assert.deepEqual(await completed.boundingBox(), revealed);
  } finally {
    await browser.close();
  }
});
