// Optional live benchmark. Input arrives from check-image-experiment.py on stdin.
import assert from "node:assert/strict";
import {chromium} from "playwright-core";

const root = "/v1/experiments";
const testRoot = root + "/test-store";
const timeout = 90000;
const groups = [["small", 0.12, 112], ["medium", 0.22, 224], ["large", 0.34, 384]];

function stats(samples) {
  const ranked = [...samples].sort((a, b) => a - b);
  const nearestRank = p => ranked[Math.ceil(ranked.length * p) - 1];
  const round = ms => Math.round(ms * 10) / 10;
  return {count:samples.length, p50_ms:round(nearestRank(.5)), p95_ms:round(nearestRank(.95)),
    samples_ms:samples.map(round)};
}

async function inputs() {
  process.stdin.setEncoding("utf8");
  let stdin = "";
  for await (const chunk of process.stdin) stdin += chunk;
  const value = JSON.parse(stdin);
  const url = new URL(value.address);
  assert.ok(["http:", "https:"].includes(url.protocol) &&
    ["127.0.0.1", "[::1]"].includes(url.hostname) && url.pathname === "/" &&
    !url.username && !url.password && !url.search && !url.hash, "expected a loopback origin");
  for (const field of ["testRun", "tree", "revision", "workspace"]) {
    assert.match(value[field], /^[a-f0-9]{32}$/, "expected a disposable Lab identifier");
  }
  return {...value, origin:url.origin};
}

async function measure(page, step) {
  return page.locator("#detail-steps").evaluate((slider, {step, timeout}) => new Promise((resolve, reject) => {
    const patch = document.querySelector("#detail-patch");
    const apply = document.querySelector("#detail-apply");
    const error = document.querySelector("#detail-error");
    const patchBefore = patch.src;
    const start = performance.now();
    slider.value = String(step);
    slider.dispatchEvent(new Event("input", {bubbles:true}));
    slider.dispatchEvent(new Event("change", {bubbles:true}));
    function visible() {
      if (error.textContent.trim()) {
        reject(new Error(error.textContent));
      } else if (!apply.disabled && !patch.hidden && patch.src !== patchBefore && patch.complete && patch.naturalWidth) {
        // Observe a paint after the application's decoded patch is ready and visible.
        requestAnimationFrame(() => requestAnimationFrame(() => resolve(performance.now() - start)));
      } else if (performance.now() - start > timeout) {
        reject(new Error("detail preview did not become visible at +" + step));
      } else {
        requestAnimationFrame(visible);
      }
    }
    requestAnimationFrame(visible);
  }), {step, timeout});
}

async function drawLasso(page, fraction, cap, dimensions) {
  const [width, height] = dimensions;
  await page.locator("#detail-viewport").scrollIntoViewIfNeeded();
  const box = await page.locator("#detail-image-plane").boundingBox();
  const dx = box.width * Math.min(fraction, cap / width) / 2;
  const dy = box.height * Math.min(fraction, cap / height) / 2;
  const x = box.x + box.width * .5;
  const y = box.y + box.height * .54;
  const points = [[x-dx,y-dy/2], [x-dx/2,y-dy], [x+dx,y-dy*.65],
    [x+dx*.75,y+dy*.9], [x-dx*.6,y+dy], [x-dx,y-dy/2]];
  const hittable = await page.evaluate(points => points.every(([x,y]) =>
    document.elementFromPoint(x,y)?.closest("#detail-viewport")), points);
  assert.ok(hittable, "lasso points fall outside the interactive detail viewport");
  await page.mouse.move(...points[0]);
  await page.mouse.down();
  for (const point of points.slice(1)) await page.mouse.move(...point);
  await page.mouse.up();
  await page.waitForFunction(() => !document.querySelector("#detail-steps").disabled);
}

async function benchmark(config) {
  const {origin, key, testRun, tree, revision, workspace} = config;
  const browser = await chromium.launch({executablePath:process.env.CHROMIUM_PATH || undefined,
    args:["--no-proxy-server"]});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1000}, serviceWorkers:"block"});
    page.setDefaultTimeout(timeout);
    const previewPath = `${root}/${tree}/detail/${revision}/preview`;
    let previewPosts = 0;
    await page.route("**/*", async route => {
      const original = new URL(route.request().url());
      if (original.origin !== origin) return route.abort();
      const path = original.pathname;
      if (path === root + "/ui" || path.startsWith(root + "/ui/")) {
        return route.continue();
      }
      if (!path.startsWith(root + "/")) return route.abort();
      if (path === previewPath) previewPosts++;
      if (!path.startsWith(testRoot + "/")) original.pathname = testRoot + path.slice(root.length);
      const headers = {...route.request().headers(), "x-radiance-experiment-test-run":testRun};
      if (key) headers.authorization = "Bearer " + key;
      try {
        const response = await route.fetch({url:original.href, headers, maxRedirects:0, timeout});
        if (response.status() >= 300 && response.status() < 400) return route.abort();
        return await route.fulfill({response});
      } catch {
        return route.abort();
      }
    });
    const visit = await page.goto(`${origin}${root}/ui#workspace/${workspace}/${revision}`);
    assert.ok(visit?.ok(), "could not open Lab UI");
    if (!(await page.locator("#enlarged-detail").count())) {
      throw new Error("the running Lab does not serve the detail editor");
    }
    await page.locator(`.branch-card[data-node-id="${revision}"]`).click();
    await page.locator("#enlarged-detail").click();
    await page.locator("#detail-editor").waitFor();
    await page.waitForFunction(() => {
      const before = document.querySelector("#detail-before");
      return before?.naturalWidth && before?.naturalHeight && !document.querySelector("#detail-status").textContent.trim();
    });
    const dimensions = await page.locator("#detail-before").evaluate(img => [img.naturalWidth,img.naturalHeight]);
    await page.locator('[data-detail-tool="lasso"]').click();

    async function fresh(step) {
      const response = page.waitForResponse(item => new URL(item.url()).pathname === previewPath &&
        item.request().method() === "POST");
      const [ms, reply] = await Promise.all([measure(page, step), response]);
      assert.ok(reply.ok(), `detail preview returned HTTP ${reply.status()}`);
      const {preview} = await reply.json();
      assert.equal(preview?.step, step);
      assert.equal(preview.denoiser_evaluations, 1, "unseen +1 increment must evaluate exactly one step");
      const {width, height} = preview.selection;
      return {ms, selection_pixels:[width,height]};
    }

    let first;
    const tiles = {};
    for (const [name, fraction, cap] of groups) {
      if (name !== "small") {
        await page.locator("#detail-clear").click();
        await page.waitForFunction(() => document.querySelector("#detail-patch").hidden);
      }
      await drawLasso(page, fraction, cap, dimensions);
      const initial = await fresh(1);
      if (!first) first = {ms:Math.round(initial.ms*10)/10, selection_pixels:initial.selection_pixels};
      const warm = [];
      for (let step = 2; step <= 7; step++) warm.push((await fresh(step)).ms);
      const requestsBeforeScrub = previewPosts;
      const cached = [];
      for (const step of [2,5,3,6,4,7,2,5,3,6]) cached.push(await measure(page, step));
      assert.equal(previewPosts, requestsBeforeScrub, "browser-cache scrub unexpectedly fetched a preview");
      tiles[name] = {selection_pixels:initial.selection_pixels, first_for_selection_ms:Math.round(initial.ms*10)/10,
        warm_one_step:stats(warm), browser_cache:stats(cached)};
    }
    return {source_pixels:dimensions, first_fresh_browser_preview:first, tiles,
      percentile_method:"nearest rank, small samples",
      first_preview_scope:"fresh browser session after API qualification, worker may already be resident"};
  } finally {
    await browser.close();
  }
}

try {
  process.stdout.write(JSON.stringify(await benchmark(await inputs())) + "\n");
} catch (error) {
  process.stderr.write(`${error.message}\n`);
  process.exitCode = 1;
}
