import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import test from "node:test";
import {chromium} from "playwright-core";

const root = "/v1/experiments";
const assetDir = new URL("../../assets/experiments/", import.meta.url);

const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aDrsAAAAASUVORK5CYII=", "base64");

// Route the actual production modules against an in-memory manager.
test("independent creation survives a failed request, another selection, and reload", async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH || undefined});
  try {
    const page = await browser.newPage();
    const errors = [];
    const creates = [];
    const trees = new Map();
    const workspace = {id: "a".repeat(32), trees: []};
    let releaseCreate;
    let failNext = false;
    page.on("pageerror", error => errors.push(error.message));
    await page.route("http://lab.test/**", async route => {
      const path = new URL(route.request().url()).pathname.slice(root.length);
      const data = route.request().postDataJSON();
      if (path.startsWith("/ui")) {
        const file = path.slice(4) || "index.html";
        const types = {js:"text/javascript", css:"text/css", html:"text/html"};
        return route.fulfill({body:await readFile(new URL(file, assetDir)), contentType:types[file.split(".").pop()]});
      }
      if (path === "/options") return route.fulfill({json:{models:[{id:"krea2", name:"Krea 2", profiles:[], adapters:[]}]}});
      if (path.endsWith("/preview.png")) return route.fulfill({body:png, contentType:"image/png"});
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
    await page.locator("#prompt").fill("ceramic teapot");
    await page.locator("#create").click();
    await page.waitForFunction(() => location.hash.endsWith("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb1"));
    await page.locator("#new-tree").click();
    assert.equal(await page.locator("#prompt").inputValue(), "");
    await page.locator("#prompt").fill("independent glass teapot");
    failNext = true;
    await page.locator("#create").click();
    await page.getByRole("button",{name:/retry/i}).first().click();
    await page.waitForFunction(() => location.hash.includes("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb2"));
    assert.equal(trees.size,2);
    assert.equal(creates.at(-1).idempotency_key, creates.at(-2).idempotency_key);
    assert.equal(creates.at(-1).from_tree,undefined);
    assert.equal(creates.at(-1).from_revision,undefined);
    const url = page.url();
    await page.reload();
    await page.locator("#copy-tree").waitFor({state:"visible"});
    assert.equal(page.url(),url);
    await page.locator("#new-tree").click();
    await page.locator("#prompt").fill("slow root");
    await page.locator("#create").click();
    await page.locator("#new-tree").click();
    await page.locator("#prompt").fill("quick root");
    await page.locator("#create").click();
    await page.waitForFunction(() => location.hash.endsWith("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb3"));
    const focused = page.url();
    assert.equal(typeof releaseCreate,"function");
    releaseCreate();
    await page.waitForResponse(r => r.url().endsWith("00000000000000000000000000000004"));
    await page.waitForFunction(() => !document.querySelector("#operations li"));
    assert.equal(page.url(),focused);
    assert.deepEqual(errors,[]);
  } finally {
    await browser.close();
  }
});
