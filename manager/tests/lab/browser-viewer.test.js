import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import test from "node:test";
import {chromium} from "playwright-core";

const root = "/v1/experiments";
const origin = "http://lab-viewer.test";
const assets = new URL("../../assets/experiments/", import.meta.url);
const types = {js: "text/javascript", css: "text/css", html: "text/html"};

async function fixture(page, gates = new Map()) {
  const png = async (width, height, color) => Buffer.from(await page.evaluate(({width, height, color}) => {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    context.fillStyle = color;
    context.fillRect(0, 0, width, height);
    return canvas.toDataURL().split(",")[1];
  }, {width, height, color}), "base64");

  const revisions = ["start", "middle", "end"].map((id, step, ids) => ({
    id, step, address: `R@${step}`, parent: ids[step - 1] ?? null,
    total_steps: ids.length, action: step ? "advance" : "create",
    preview_kind: step ? "clean_estimate" : "initial_noise",
    settings: {model: "krea2", stack: "default", adapters: [], prompt: "ceramic teapot", seed: 71},
    preview: `${root}/source/artifacts/${id}/preview.png`,
    thumbnail: `${root}/source/artifacts/${id}/thumbnail.png`,
  }));
  const thumbnails = await Promise.all([
    png(96, 48, "#a39164"),
    png(104, 52, "#89643b"),
    png(112, 56, "#773315"),
  ]);
  const previews = await Promise.all([
    png(800, 400, "#a39164"),
    png(880, 440, "#89643b"),
    png(960, 480, "#773315"),
  ]);
  const requests = new Map();
  await page.route(origin + "/**", async route => {
    const path = new URL(route.request().url()).pathname.slice(root.length);
    if (path.startsWith("/ui")) {
      const file = path.slice(4) || "index.html";
      return route.fulfill({body: await readFile(new URL(file, assets)), contentType: types[file.split(".").pop()]});
    }
    if (path === "/options") return route.fulfill({json: {models: [{id: "krea2", profiles: [], adapters: []}]}});
    if (path === "/workspaces/workspace") {
      return route.fulfill({json: {id: "workspace", trees: [{id: "source", x: 0, y: 0}]}});
    }
    if (path === "/source") {
      return route.fulfill({json: {id: "source", head: "end", locked: true, revisions}});
    }
    const index = revisions.findIndex(revision => [revision.preview, revision.thumbnail].includes(root + path));
    if (index >= 0) {
      const full = path.endsWith("/preview.png");
      if (full) {
        const {id} = revisions[index];
        requests.set(id, (requests.get(id) ?? 0) + 1);
        const gate = gates.get(id);
        if (gate) {
          gate.requested.resolve();
          await gate.release.promise;
        }
      }
      try {
        return await route.fulfill({body: (full ? previews : thumbnails)[index], contentType: "image/png"});
      } finally {
        if (full) gates.get(revisions[index].id)?.settled.resolve();
      }
    }
    return route.fulfill({status: 404, json: {message: "Unexpected fixture path " + path}});
  });
  await page.goto(origin + root + "/ui#workspace/workspace/start");
  return requests;
}

function openCard(page, id) {
  return page.locator(`.branch-card[data-node-id="${id}"] .branch-thumbnail`).click();
}

function waitForImage(page, width) {
  return page.waitForFunction(width => {
    const image = document.querySelector("#enlarged-image");
    return image.complete && image.naturalWidth === width;
  }, width);
}

test("viewer opens on a thumbnail while the full PNG is pending and keeps the latest arrow selection", {timeout: 20000}, async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH || undefined});
  const gates = new Map(["start", "middle", "end"].map(id => [id, {
    requested: Promise.withResolvers(), release: Promise.withResolvers(), settled: Promise.withResolvers(),
  }]));
  try {
    const page = await browser.newPage({viewport: {width: 1280, height: 900}});
    page.setDefaultTimeout(5000);
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    const requests = await fixture(page, gates);
    const viewer = page.locator("#enlarged");
    const title = viewer.locator("#enlarged-title");
    await openCard(page, "start");
    await viewer.waitFor({state: "visible"});
    await gates.get("start").requested.promise;
    await waitForImage(page, 96);
    assert.match(await title.textContent(), /^R@0 ·/);
    assert.equal(requests.get("start"), 1, "viewer and inspector share the pending full PNG");

    gates.get("start").release.resolve();
    await waitForImage(page, 800);
    await page.keyboard.press("ArrowRight");
    await gates.get("middle").requested.promise;
    await waitForImage(page, 104);
    assert.match(await title.textContent(), /^R@1 ·/);
    await page.keyboard.press("ArrowRight");
    await gates.get("end").requested.promise;
    await waitForImage(page, 112);
    assert.match(await title.textContent(), /^R@2 ·/);

    gates.get("end").release.resolve();
    await waitForImage(page, 960);
    gates.get("middle").release.resolve();
    await gates.get("middle").settled.promise;
    await title.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    assert.match(await title.textContent(), /^R@2 ·/);
    const image = viewer.locator("#enlarged-image");
    assert.equal(await image.evaluate(image => image.naturalWidth), 960);
    const decodedUrl = await image.getAttribute("src");
    await page.keyboard.press("Escape");
    await viewer.waitFor({state: "hidden"});

    await openCard(page, "end");
    await waitForImage(page, 960);
    assert.match(await title.textContent(), /^R@2 ·/);
    assert.equal(requests.get("end"), 1, "reopening uses the completed full PNG");
    assert.equal(await image.getAttribute("src"), decodedUrl, "reopening reuses the decoded full image URL");
    assert.equal(requests.get("start"), 1);
    assert.deepEqual(errors, []);
  } finally {
    for (const gate of gates.values()) gate.release.resolve();
    await browser.close();
  }
});

test("viewer fits the image, zooms with mouse and touch, and resets panning from the keyboard", async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH || undefined});
  try {
    const page = await browser.newPage({viewport: {width: 800, height: 650}, hasTouch: true});
    page.setDefaultTimeout(5000);
    await fixture(page);
    await openCard(page, "end");
    await waitForImage(page, 960);
    const viewer = page.locator("#enlarged");
    const image = viewer.locator("#enlarged-image");
    assert.deepEqual(await viewer.boundingBox(), {x: 0, y: 0, width: 800, height: 650});
    const box = await image.boundingBox();
    assert.ok(box.width <= 800 && box.height <= 650, "the initial fit stays inside the viewport");
    const center = {x: Math.round(box.x + box.width / 2), y: Math.round(box.y + box.height / 2)};
    const widthIs = width => page.waitForFunction(width => {
      const bounds = document.querySelector("#enlarged-image").getBoundingClientRect();
      return Math.abs(bounds.width - width) < 1;
    }, width);

    await page.keyboard.press("1");
    await widthIs(960);
    await page.keyboard.press("0");
    await widthIs(box.width);
    await page.keyboard.press("+");
    assert.ok((await image.boundingBox()).width > box.width);
    await page.keyboard.press("-");
    await widthIs(box.width);
    await viewer.locator("#enlarged-zoom-in").click();
    assert.ok((await image.boundingBox()).width > box.width);
    await viewer.locator("#enlarged-fit").click();
    await widthIs(box.width);

    await page.mouse.move(center.x, center.y);
    await page.mouse.wheel(0, -700);
    await page.waitForFunction(() => document.querySelector("#enlarged-image").getBoundingClientRect().width > 800);
    const zoomed = await image.boundingBox();
    await page.mouse.down();
    await page.mouse.move(center.x + 50, center.y, {steps: 5});
    await page.mouse.up();
    assert.equal(await viewer.isVisible(), true);
    assert.ok((await image.boundingBox()).x > zoomed.x + 10, "dragging moves the zoomed image");
    await page.keyboard.press("0");
    await widthIs(box.width);
    assert.deepEqual(await image.boundingBox(), box);

    const touch = await page.context().newCDPSession(page);
    const pair = distance => [{x: center.x - distance, y: center.y, id: 1},
      {x: center.x + distance, y: center.y, id: 2}];
    await touch.send("Input.dispatchTouchEvent", {type: "touchStart", touchPoints: pair(50)});
    await touch.send("Input.dispatchTouchEvent", {type: "touchMove", touchPoints: pair(95)});
    await touch.send("Input.dispatchTouchEvent", {type: "touchEnd", touchPoints: []});
    await page.waitForFunction(width =>
      document.querySelector("#enlarged-image").getBoundingClientRect().width > width * 1.2, box.width);
    await viewer.locator("#enlarged-fit").tap();
    await widthIs(box.width);
    const fullscreen = viewer.locator("#enlarged-fullscreen");
    if (await fullscreen.isVisible()) {
      await fullscreen.click();
      await page.waitForFunction(() => document.fullscreenElement !== null);
      await fullscreen.click();
      await page.waitForFunction(() => document.fullscreenElement === null);
      assert.equal(await viewer.isVisible(), true);
    }
    await page.keyboard.press("Escape");
    await viewer.waitFor({state: "hidden"});
  } finally {
    await browser.close();
  }
});
