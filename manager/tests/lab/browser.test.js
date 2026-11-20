import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import test from "node:test";
import {chromium} from "playwright-core";

const root = "/v1/experiments";
const assetDir = new URL("../../assets/experiments/", import.meta.url);

const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aDrsAAAAASUVORK5CYII=", "base64");

function geometry(page) {
  return page.evaluate(() => ({
    viewport: document.querySelector(".branch-viewport").getBoundingClientRect().toJSON(),
    inspector: document.querySelector(".workspace").getBoundingClientRect().toJSON(),
  }));
}

async function checkSnapshotLayout(page) {
  for (const width of [1440, 720, 390]) {
    await page.setViewportSize({width, height: 900});
    const layout = await page.locator("#snapshot").evaluate(snapshot => {
      const bounds = snapshot.getBoundingClientRect();
      const inspector = snapshot.closest(".workspace");
      const fields = Array.from(snapshot.querySelectorAll("dt, dd"))
        .filter(field => field.getClientRects().length)
        .map(field => {
          const text = document.createRange();
          text.selectNodeContents(field);
          return {name: field.id || field.textContent, lines: Array.from(text.getClientRects(), line => line.toJSON())};
        });
      return {
        left: bounds.left,
        right: bounds.right,
        inspectorClientWidth: inspector.clientWidth,
        inspectorScrollWidth: inspector.scrollWidth,
        fields,
      };
    });
    assert.equal(layout.inspectorScrollWidth, layout.inspectorClientWidth,
      `Inspector should have no horizontal overflow at viewport width ${width}`);
    for (const {name, lines} of layout.fields) {
      assert.ok(lines.length > 0, `${name} should have visible text at viewport width ${width}`);
      assert.ok(lines.every(line => line.left >= layout.left - 1 && line.right <= layout.right + 1),
        `${name} should wrap within the snapshot at viewport width ${width}`);
    }
  }
}

// Route the actual production modules against an in-memory manager.
test("independent creation survives a failed request, another selection, and reload", async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH || undefined});
  try {
    const page = await browser.newPage({hasTouch:true, viewport:{width:1440, height:900}});
    const errors = [];
    const creates = [];
    const trees = new Map();
    const workspace = {id: "a".repeat(32), trees: []};
    let releaseCreate;
    let failNext = false;
    const noiseError = "Fixture noise preview failed. " + "long-noise-field-details".repeat(40);
    const prompt = "A ceramic teapot in warm window light with blue glaze and detailed reflections. " +
      "unbrokenprompttoken".repeat(10);
    const model = "krea2" + "longmodelidentifier".repeat(5);
    const seed = 9007199254740991;
    page.on("pageerror", error => errors.push(error.message));
    await page.route("http://lab.test/**", async route => {
      const path = new URL(route.request().url()).pathname.slice(root.length);
      const data = route.request().postDataJSON();
      if (path.startsWith("/ui")) {
        const file = path.slice(4) || "index.html";
        const types = {js:"text/javascript", css:"text/css", html:"text/html"};
        return route.fulfill({body:await readFile(new URL(file, assetDir)), contentType:types[file.split(".").pop()]});
      }
      if (path === "/options") return route.fulfill({json:{models:[{id:model, name:"Krea 2", profiles:[], adapters:[]}]}});
      if (path.endsWith("/preview.png")) return route.fulfill({body:png, contentType:"image/png"});
      if (path.endsWith("/noise-preview")) return route.fulfill({status:503,json:{error:{message:noiseError}}});
      if (path === "/workspaces" || path === "/workspaces/" + workspace.id) return route.fulfill({json:workspace});
      if (path === "/workspaces/" + workspace.id + "/trees") {
        creates.push(data);
        if (data.prompt === "slow root") await new Promise(resolve => { releaseCreate = resolve; });
        if (failNext) {
          failNext = false;
          return route.fulfill({status:503, json:{error:{message:"Fixture worker is busy"}}});
        }
        const id = String(trees.size+1).padStart(32,"0");
        const rev = "b".repeat(31) + (trees.size+1);
        const revision = {id:rev, step:0, total_steps:8, action:"create", parent:null, child_count:0,
          address:"R@0", preview_kind:"initial_noise", settings:{...data,adapters:[]},
          preview:root + "/" + id + "/artifacts/" + rev + "/preview.png"};
        trees.set(id,{id, head:rev, locked:false, source:null, revisions:[revision]});
        workspace.trees.push({id, x:data.x ?? 0, y:data.y ?? trees.size*400});
        return route.fulfill({json:{...workspace,command_tree:id}});
      }
      if (trees.has(path.slice(1))) return route.fulfill({json:trees.get(path.slice(1))});
      return route.fulfill({status:404,json:{error:{message:"Unexpected fixture path "+path}}});
    });
    await page.goto("http://lab.test"+root+"/ui");
    await page.locator("#prompt").fill(prompt);
    await page.locator("#seed").fill(String(seed));
    await page.locator("#create").click();
    await page.waitForFunction(() => location.hash.endsWith("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb1"));
    assert.equal(creates[0].size, undefined);
    await page.locator("#snapshot").waitFor();
    const promptField = page.locator("#prompt");
    assert.equal(await page.getByText("Prompt used", {exact:true}).count(), 0);
    assert.equal(await promptField.getAttribute("placeholder"), prompt);
    assert.equal(await promptField.getAttribute("title"), "Original prompt: " + prompt);
    assert.equal(await page.locator("#used-seed").textContent(), String(seed));
    assert.ok((await page.locator("#used-setup").textContent()).includes(model));
    await checkSnapshotLayout(page);
    await page.setViewportSize({width:1440, height:900});
    await page.locator("#new-tree").click();
    assert.equal(await promptField.inputValue(), "");
    assert.equal(await promptField.getAttribute("placeholder") || "", "");
    assert.equal(await promptField.getAttribute("title") || "", "");
    await page.locator("#prompt").fill("independent glass teapot");
    const resolution = page.getByLabel("Resolution", {exact:true});
    await resolution.selectOption("custom");
    await page.locator("#resolution-width").fill("2050");
    await page.locator("#resolution-height").fill("1024");
    await page.locator("#create").click();
    await page.locator("#error").filter({hasText:/16|2048/}).waitFor();
    assert.equal(creates.length, 1);
    await resolution.selectOption("2048x2048");
    const beforeFailure = await geometry(page);
    failNext = true;
    await page.locator("#create").click();
    const retry = page.getByRole("button",{name:/retry/i}).first();
    await retry.waitFor();
    assert.deepEqual(await geometry(page), beforeFailure);
    await retry.click();
    await page.waitForFunction(() => location.hash.includes("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb2"));
    assert.deepEqual(await geometry(page), beforeFailure);
    assert.equal(trees.size,2);
    assert.equal(creates.at(-1).idempotency_key, creates.at(-2).idempotency_key);
    assert.equal(creates.at(-1).size, "2048x2048");
    assert.equal(creates.at(-2).size, "2048x2048");
    assert.equal(creates.at(-1).from_tree,undefined);
    assert.equal(creates.at(-1).from_revision,undefined);
    const url = page.url();
    await page.reload();
    await page.locator("#copy-tree").waitFor({state:"visible"});
    assert.equal(page.url(),url);
    assert.match(await page.locator("#used-resolution").textContent(), /2048\s*×\s*2048/);
    await page.locator("#copy-tree").click();
    assert.equal(await resolution.inputValue(), "2048x2048");
    await page.locator("#cancel-draft").click();
    await page.locator("#new-tree").click();
    assert.equal(await resolution.inputValue(), "");
    await resolution.selectOption("1536x2048");
    await page.locator("#prompt").fill("slow root");
    await page.locator("#create").click();
    await page.locator("#new-tree").click();
    await page.locator("#prompt").fill("quick root");
    await resolution.selectOption("2048x1536");
    const beforeJobs = await geometry(page);
    await page.locator("#create").click();
    await page.waitForFunction(() => location.hash.endsWith("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb3"));
    const focused = page.url();
    assert.equal(typeof releaseCreate,"function");
    assert.equal(creates.find(request => request.prompt === "slow root").size, "1536x2048");
    assert.equal(creates.find(request => request.prompt === "quick root").size, "2048x1536");
    assert.deepEqual(await geometry(page), beforeJobs);
    releaseCreate();
    await page.waitForResponse(r => r.url().endsWith("00000000000000000000000000000004"));
    await page.waitForFunction(() => !document.querySelector("#operations li"));
    assert.deepEqual(await geometry(page), beforeJobs);
    assert.equal(page.url(),focused);

    await page.setViewportSize({width:390,height:740});
    await page.locator("#noise-inspector summary").tap();
    await page.locator("#noise-enabled").check();
    const beforeNoise = await geometry(page);
    await page.locator("#preview-noise").tap();
    const alert = page.getByRole("alert");
    await alert.waitFor();
    assert.equal(await alert.textContent(), noiseError);
    assert.deepEqual(await geometry(page), beforeNoise);
    const notice = page.locator(".canvas-notices");
    const noticeBounds = await notice.boundingBox();
    assert.ok(noticeBounds.width <= beforeNoise.viewport.width);
    assert.ok(noticeBounds.height < beforeNoise.viewport.height);
    assert.equal(await notice.evaluate(node => node.scrollWidth), Math.round(noticeBounds.width));

    await page.locator("#new-tree").tap();
    await page.locator("#prompt").fill("dismiss this tree");
    const beforeDismiss = await geometry(page);
    failNext = true;
    await page.locator("#create").tap();
    const dismiss = page.getByRole("button",{name:/dismiss/i});
    await dismiss.waitFor();
    assert.deepEqual(await geometry(page), beforeDismiss);
    await dismiss.tap();
    await page.waitForFunction(() => !document.querySelector("#operations li"));
    assert.deepEqual(await geometry(page), beforeDismiss);
    assert.deepEqual(errors,[]);
  } finally {
    await browser.close();
  }
});
