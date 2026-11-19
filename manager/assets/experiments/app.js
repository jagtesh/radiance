import {createBranchCanvas} from "./canvas.js";
import {loadOperations, operationId, randomSeed, readLink, saveOperations, workspaceLink} from "./workspace.js";

const root = "/v1/experiments";
const tokenKey = "radiance-experiment-token";
/**
 * @typedef {"model" | "stack" | "comparison" | "placement"} SelectId
 * @typedef {"seed" | "token" | "noise-seed" | "noise-enabled" | "strength" | "grain" |
 *   "feather" | "mask-x" | "mask-y" | "mask-w" | "mask-h"} InputId
 * @typedef {"create" | "refresh" | "save-setup" | "copy-tree" | "continue" | "apply" |
 *   "restart" | "fork" | "enlarge-placement" | "preview-noise"} ButtonId
 */

/**
 * @template {string} T
 * @typedef {T extends SelectId ? HTMLSelectElement : T extends InputId ? HTMLInputElement :
 *   T extends ButtonId ? HTMLButtonElement : T extends "setup" | "inputs" | "noise-controls" ?
 *   HTMLFieldSetElement : T extends "auth" | "enlarged" ? HTMLDialogElement :
 *   T extends "prompt" ? HTMLTextAreaElement : T extends "step-progress" ? HTMLProgressElement :
 *   T extends `${string}-image` | "noise-mask" | "noise-field" ? HTMLImageElement : HTMLElement} LabElement
 */

/** @template {string} T @param {T} id @returns {LabElement<T>} */
const el = id => /** @type {LabElement<T>} */ (document.getElementById(id));
const previewNames = {
  initial_noise: "Initial noise",
  clean_estimate: "Clean-image estimate",
  final: "Final image",
};
const actionNames = {
  create: "Initial seed screen",
  edit: "Seed screen edit",
  advance: "Continue",
  continue: "Continue",
  restart: "Restart",
  fork: "Fork",
  "fork-restart": "Restart from checkpoint",
};
let token = sessionStorage.getItem(tokenKey) ?? "";
let models = [];
let workspace;
const trees = new Map();
let tree;
let selected;
let draft;
let viewVersion = 0;
let navigation = 0;
let workspaceOpening;
let comparisonId = "";
let noiseProposal;
let proposalVersion = 0;
let proposalPending = false;
let imageUrls = [];
let renderGeneration = 0;
let renderController;
const operations = loadOperations(sessionStorage);
const running = new Set();
const failures = new Map();

function setToken(value) {
  token = value;
  if (token) sessionStorage.setItem(tokenKey, token);
  else sessionStorage.removeItem(tokenKey);
}

function connectFromFragment() {
  const prefix = "#connect=";
  if (!location.hash.startsWith(prefix)) return;
  const encoded = location.hash.slice(prefix.length);
  history.replaceState(history.state, "", location.pathname + location.search);
  try {
    const key = decodeURIComponent(encoded).trim();
    if (!key) return;
    // Check the same header that fetch will send so an invalid fragment cannot break sign-in.
    new Headers({Authorization: `Bearer ${key}`});
    setToken(key);
  } catch {
    // Keep the current session; a 401 will open the manual sign-in dialog.
  }
}

/** @param {string} [path] @param {{body?: unknown, blob?: boolean, signal?: AbortSignal}} [options] */
async function api(path = "", {body, blob = false, signal} = {}) {
  const headers = new Headers();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (body !== undefined) headers.set("Content-Type", "application/json");
  const response = await fetch(root + path, {
    method: body === undefined ? "GET" : "POST",
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
    cache: "no-store",
    signal,
  });
  if (!response.ok) {
    if (response.status === 401 && !el("auth").open) el("auth").showModal();
    const data = await response.json().catch(() => null);
    const detail = typeof data?.error === "string" ? data.error : data?.error?.message ?? data?.message;
    throw new Error(detail || `Request failed (HTTP ${response.status}).`);
  }
  return blob ? response.blob() : response.json();
}

function notice(id, message = "") {
  el(id).textContent = message;
  el(id).hidden = !message;
}

function showError(error) {
  notice("error", error.message);
}

async function safely(work) {
  notice("error");
  try {
    await work();
  } catch (error) {
    showError(error);
  }
}

function option(value, label) {
  return new Option(label, value);
}

function modelInfo() {
  return models.find(model => model.id === el("model").value);
}

function modelSelect(value) {
  const select = el("model");
  select.replaceChildren(...models.map(model => option(model.id, model.name ?? model.id)));
  if (value && !models.some(model => model.id === value)) select.add(option(value, value));
  if (value) select.value = value;
}

function stackSelect(value = null) {
  const model = modelInfo();
  const select = el("stack");
  select.replaceChildren(option("default", "Configured default"), option("base", "Base · no LoRA"));
  for (const profile of model?.profiles ?? []) {
    if (profile.name !== "default" && profile.name !== "base") {
      select.add(option("profile:" + profile.name, profile.name));
    }
  }
  if (model?.adapters?.length || Array.isArray(value?.adapters)) select.add(option("custom", "Custom adapters"));
  if (typeof value === "string" && !["default", "base"].includes(value)) {
    const profile = "profile:" + value;
    if (![...select.options].some(entry => entry.value === profile)) select.add(option(profile, value));
    select.value = profile;
  } else {
    select.value = Array.isArray(value?.adapters) ? "custom" : value ?? "default";
  }
  el("adapters").replaceChildren();
  if (Array.isArray(value?.adapters)) for (const adapter of value.adapters) addAdapter(adapter);
  updateResolved();
}

function addAdapter(adapter) {
  const choices = modelInfo()?.adapters ?? [];
  const row = document.createElement("div");
  row.className = "adapter";
  const adapterLabel = document.createElement("label");
  adapterLabel.textContent = "Adapter";
  const select = document.createElement("select");
  for (const item of choices) select.add(option(item.name, item.name));
  if (adapter && !choices.some(item => item.name === adapter.name)) select.add(option(adapter.name, adapter.name));
  if (adapter) select.value = adapter.name;
  adapterLabel.append(select);
  const weightLabel = document.createElement("label");
  weightLabel.textContent = "Weight";
  const weight = document.createElement("input");
  weight.type = "number";
  weight.min = "-16";
  weight.max = "16";
  weight.step = "any";
  weight.value = String(adapter?.weight ?? choices[0]?.weight ?? 1);
  weightLabel.append(weight);
  select.addEventListener("change", () => {
    weight.value = String(choices.find(item => item.name === select.value)?.weight ?? 1);
    updateResolved();
  });
  weight.addEventListener("input", updateResolved);
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "quiet";
  remove.textContent = "×";
  remove.setAttribute("aria-label", "Remove adapter");
  remove.addEventListener("click", () => {
    row.remove();
    el("add-adapter").focus();
    updateResolved();
  });
  row.append(adapterLabel, weightLabel, remove);
  el("adapters").append(row);
  return select;
}

function readStack() {
  const key = el("stack").value;
  if (key !== "custom") return key.startsWith("profile:") ? key.slice(8) : key;
  const names = new Set();
  const adapters = Array.from(el("adapters").children, row => {
    const name = row.querySelector("select").value;
    const field = row.querySelector("input");
    const weight = field.valueAsNumber;
    if (!name || !Number.isFinite(weight) || weight === 0 || !field.checkValidity()) {
      throw new Error("Choose an adapter and enter a nonzero weight between −16 and 16.");
    }
    if (names.has(name)) throw new Error(`Choose each adapter once. ${name} appears more than once.`);
    names.add(name);
    return {name, weight};
  });
  if (!adapters.length) throw new Error("Add at least one adapter or select the base configuration.");
  return {adapters};
}

function updateResolved() {
  const model = modelInfo();
  el("custom").hidden = el("stack").value !== "custom";
  try {
    const stack = readStack();
    const previous = selected?.settings;
    const sameSetup = previous && previous.model === el("model").value &&
      JSON.stringify(previous.stack) === JSON.stringify(stack);
    const profile = stack === "default" ? model?.default_profile : stack;
    const adapters = (sameSetup ? previous.adapters : null) ??
      (typeof stack === "object" ? stack.adapters : null) ?? (profile === "base" ? [] :
        model?.profiles?.find(entry => entry.name === profile)?.adapters);
    const value = adapters?.length
      ? adapters.map(adapter => `${adapter.name} × ${adapter.weight}`).join(" · ")
      : adapters ? "No LoRA adapters" : "";
    notice("resolved", [tree?.locked ? "Locked for this tree" : "", value].filter(Boolean).join(" · "));
  } catch {
    notice("resolved");
  }
  updateControls();
}

/** @param {"seed" | "noise-seed"} id */
function readSeed(id) {
  const value = el(id).value.trim();
  const seed = Number(value);
  if (!/^\d+$/.test(value) || !Number.isSafeInteger(seed)) {
    throw new Error(`${id === "seed" ? "Seed" : "Noise seed"} must be a nonnegative integer up to ${Number.MAX_SAFE_INTEGER}.`);
  }
  return seed;
}

function conditioning() {
  const prompt = el("prompt").value;
  if (!prompt.trim()) throw new Error("Enter a prompt.");
  return {prompt, seed: readSeed("seed")};
}

function setup() {
  const model = el("model").value;
  if (!model) throw new Error("Choose a generation model.");
  return {...conditioning(), model, stack: readStack()};
}

function hasChanges() {
  if (!selected) return false;
  try {
    const saved = selected.settings;
    const edits = canEditSetup() ? setup() : conditioning();
    return Object.entries(edits).some(([key, value]) => JSON.stringify(value) !== JSON.stringify(saved[key] ?? "default"));
  } catch {
    return true;
  }
}

function canEditSetup() {
  return Boolean(draft || (selected && tree && !tree.locked &&
    selected.id === tree.head && selected.step === 0));
}

function parentAction() {
  return selected && [...operations.values()].some(operation =>
    operation.path.startsWith(treePath(tree.id) + "/") &&
    operation.body.expected_revision === selected.id);
}

function updateControls() {
  const hasRevision = Boolean(selected && tree);
  const inFlight = parentAction();
  const canBranch = hasRevision && selected.step < selected.total_steps;
  const canAdvance = canBranch && (selected.child_count ?? tree.revisions.filter(item => item.parent === selected.id).length) === 0;
  const changed = hasChanges();
  const injecting = el("noise-enabled").checked;
  const seedScreenEdited = canEditSetup() && changed;
  const lockedSeedChanged = Boolean(hasRevision && tree.locked && selected.step === 0 &&
    Number(el("seed").value) !== selected.settings.seed);
  el("setup").disabled = !canEditSetup() || inFlight;
  el("model").disabled = !models.length;
  el("stack").disabled = !models.length;
  el("inputs").disabled = (!draft && !hasRevision) || inFlight;
  el("suggest-glass").hidden = !/\bceramic\b/i.test(el("prompt").value) ||
    !/\bteapot\b/i.test(el("prompt").value);
  el("noise-controls").disabled = inFlight || !canBranch || seedScreenEdited;
  el("noise-inspector").hidden = !canBranch;
  el("noise-fields").hidden = !injecting;
  el("rectangle").hidden = el("placement").value === "whole";
  el("create").hidden = !draft;
  el("create").disabled = !models.length || Boolean(draft?.submitted);
  el("cancel-draft").hidden = !draft || !trees.size;
  el("copy-tree").disabled = !hasRevision || !models.length;
  el("refresh").disabled = !workspace && !tree && !trees.size;
  el("save-setup").hidden = !hasRevision || !canEditSetup() || !changed;
  el("save-setup").disabled = inFlight;
  el("continue").hidden = !canAdvance || changed || injecting;
  el("continue").disabled = inFlight;
  el("apply").hidden = !canAdvance || seedScreenEdited || (!changed && !injecting);
  el("apply").disabled = inFlight || lockedSeedChanged || (injecting && !noiseProposal);
  el("fork").hidden = !canBranch;
  el("fork").textContent = "Fork & advance";
  el("fork").className = canAdvance ? "quiet" : "primary";
  el("fork").disabled = inFlight || seedScreenEdited || lockedSeedChanged || (injecting && !noiseProposal);
  el("restart").hidden = !hasRevision || (!tree.locked && selected.step === 0);
  el("restart").disabled = inFlight;
  el("restart-help").hidden = !lockedSeedChanged;
  el("proposal-help").hidden = !injecting || Boolean(noiseProposal);
  el("preview-noise").disabled = proposalPending;
  el("enlarge-placement").disabled = !el("placement-image").getAttribute("src");
}

const treePath = id => "/" + encodeURIComponent(id);
const workspacePath = id => "/workspaces/" + encodeURIComponent(id);
const headRevision = value => value?.revisions.find(revision => revision.id === value.head);

function previewLabel(revision) {
  return previewNames[revision.preview_kind] ?? (revision.step === 0 ? "Initial noise" : "Preview");
}

function revisionEntry(id) {
  for (const value of trees.values()) {
    const revision = value.revisions.find(candidate => candidate.id === id);
    if (revision) return {tree: value, revision};
  }
}

function selectableTree() {
  return (tree && trees.get(tree.id)) ?? [...trees.values()].at(-1);
}

function openRevision(id, writeLink = true) {
  const entry = revisionEntry(id);
  if (!entry) return;
  ++viewVersion;
  expandInspector(true);
  if (el("enlarged").open) el("enlarged").close();
  draft = undefined;
  tree = entry.tree;
  selected = entry.revision;
  if (writeLink) writeWorkspaceLink();
  const settings = selected.settings;
  modelSelect(settings.model);
  stackSelect(settings.stack ?? "default");
  el("prompt").value = settings.prompt;
  el("seed").value = String(settings.seed);
  el("noise-seed").value = String(settings.seed);
  el("noise-enabled").checked = false;
  invalidateNoise();
  updateResolved();
  renderCanvas();
  renderRevision().catch(showError);
}

function writeWorkspaceLink() {
  if (!workspace) return;
  history.replaceState(null, "", workspaceLink(workspace.id, selected?.id));
}

function receiveTree(value) {
  if (!headRevision(value)) throw new Error("The saved tree has no current revision.");
  const old = trees.get(value.id);
  if (old && (old.revisions.length > value.revisions.length || (old.locked && !value.locked))) return old;
  trees.set(value.id, value);
  if (tree?.id === value.id) {
    tree = value;
    selected = value.revisions.find(revision => revision.id === selected?.id) ?? selected;
  }
  return value;
}

function maskDescription(mask) {
  const pct = value => `${Math.round(value * 100)}%`;
  return `rectangle at ${pct(mask.x)} left, ${pct(mask.y)} top, ${pct(mask.width)} wide, ${pct(mask.height)} tall, ${pct(mask.feather)} feather`;
}

function stepLabel(revision) {
  return `${revision.address ?? "Step " + revision.step}${revision.action === "edit" ? " · Seed screen edit" : ""}`;
}

function treeName(value) {
  const index = [...trees.keys()].indexOf(value.id);
  const prompt = value.revisions[0]?.settings.prompt.trim() || value.id;
  return `Tree ${index + 1} · ${prompt.length > 48 ? prompt.slice(0, 47) + "…" : prompt}`;
}

const canvas = createBranchCanvas(el("branch-canvas"), {
  onFocus: id => openRevision(id),
  onCompare: id => setComparison(id),
  onFork: id => {
    if (selected?.id !== id) openRevision(id);
    el("fork").focus();
  },
  onPlace: (id, x, y) => safely(() => placeTree(id, x, y)),
  loadThumbnail: (id, signal) => previewBlob(revisionEntry(id).revision, signal),
});

function renderCanvas() {
  canvas.update({
    treeId: workspace?.id ?? trees.keys().next().value ?? "",
    nodes: [...trees.values()].flatMap(value => value.revisions.map(revision => ({
      id: revision.id, parentId: revision.parent ?? null, step: revision.step,
      address: revision.address ?? stepLabel(revision), action: revision.action,
      treeId: value.id, independent: revision.action === "restart" || revision.action === "fork-restart",
    }))),
    placements: workspace?.trees ?? [],
    focusedId: selected?.id ?? null,
    comparisonId: comparisonId || null,
  });
}

function setComparison(id) {
  comparisonId = id === comparisonId ? "" : id;
  renderCanvas();
  if (selected) renderRevision().catch(showError);
}

function paintComparison() {
  const compare = el("comparison");
  compare.replaceChildren(option("", "Previous revision"));
  for (const value of trees.values()) {
    const choices = document.createElement("optgroup");
    choices.label = treeName(value);
    for (const revision of value.revisions) {
      if (revision.id !== selected.id || revision.id === comparisonId) {
        choices.append(option(revision.id, stepLabel(revision)));
      }
    }
    if (choices.children.length) compare.append(choices);
  }
  compare.value = comparisonId;
  el("compare-controls").hidden = compare.options.length < 2;
  el("compare-current").textContent = selected.id === comparisonId ? "Unpin comparison" : "Pin for comparison";
}

/** @param {"before" | "current"} name @param {string} message */
function emptyImage(name, message) {
  el("enlarge-" + name).hidden = true;
  el(name + "-image").removeAttribute("src");
  el(name + "-empty").textContent = message;
  el(name + "-empty").hidden = false;
}

function releaseImages() {
  ++renderGeneration;
  renderController?.abort();
  for (const url of imageUrls) URL.revokeObjectURL(url);
  imageUrls = [];
}

async function renderRevision() {
  releaseImages();
  const generation = renderGeneration;
  renderController = new AbortController();
  const {signal} = renderController;
  const pinned = comparisonId === selected.id ? undefined : revisionEntry(comparisonId);
  const previous = pinned?.revision ?? tree.revisions.find(revision => revision.id === selected.parent);
  el("progress").textContent = `${selected.address ? selected.address + " · " : ""}Step ${selected.step} of ${selected.total_steps}`;
  const progress = el("step-progress");
  progress.max = selected.total_steps;
  progress.value = selected.step;
  progress.hidden = false;
  el("snapshot").hidden = false;
  el("revision-actions").hidden = false;
  el("used-prompt").textContent = selected.settings.prompt;
  el("used-seed").textContent = selected.settings.seed;
  const adapters = selected.settings.adapters?.map(adapter => `${adapter.name} × ${adapter.weight}`).join(" · ");
  el("used-setup").textContent = [selected.settings.model, adapters || "No LoRA adapters",
    tree.locked ? "Locked" : "Editable"].join(" · ");
  const parent = tree.revisions.find(revision => revision.id === selected.parent);
  const changes = parent ? ["prompt", "seed", "model", "stack"].filter(key =>
    JSON.stringify(parent.settings[key]) !== JSON.stringify(selected.settings[key])) : [];
  el("used-action").textContent = [
    actionNames[selected.action] ?? selected.action,
    parent && "from " + stepLabel(parent),
    changes.length && "changed " + changes.join(", "),
  ].filter(Boolean).join(" · ");
  const noise = selected.noise;
  el("noise-summary").hidden = !noise;
  if (noise) {
    const details = [
      `Seed ${noise.seed}`,
      `strength ${noise.strength}×`,
      `grain ${noise.grain} latent cells`,
      noise.mask ? maskDescription(noise.mask) : "whole image",
      noise.version,
    ];
    el("used-noise").textContent = details.filter(Boolean).join(" · ");
  }
  el("placement-image").hidden = true;
  el("placement-image").removeAttribute("src");
  const beforeTitle = pinned ? `${treeName(pinned.tree)} · ${stepLabel(pinned.revision)}` : "Previous";
  el("before-label").textContent = previous ? `${beforeTitle} · ${previewLabel(previous)}` : "Previous";
  el("compare-prompt").hidden = !pinned;
  el("compare-prompt").textContent = pinned
    ? `“${pinned.revision.settings.prompt}” · Seed ${pinned.revision.settings.seed}`
    : "";
  el("current-label").textContent = `Current · ${previewLabel(selected)}`;
  emptyImage("before", previous ? "Loading preview…" : "This is the first revision.");
  emptyImage("current", "Loading preview…");
  paintComparison();
  updateControls();
  await Promise.allSettled([
    loadImage("before", previous, generation, signal),
    loadImage("current", selected, generation, signal),
  ]);
}

function previewBlob(revision, signal) {
  const url = new URL(revision.preview, location.origin);
  if (url.origin !== location.origin || !url.pathname.startsWith(root + "/")) throw new Error("Invalid preview URL.");
  return api(url.pathname.slice(root.length) + url.search, {blob: true, signal});
}

/** @param {"before" | "current"} name */
async function loadImage(name, revision, generation, signal) {
  if (!revision) return;
  try {
    const blob = await previewBlob(revision, signal);
    if (generation !== renderGeneration) return;
    const localUrl = URL.createObjectURL(blob);
    imageUrls.push(localUrl);
    const image = el(`${name}-image`);
    image.src = localUrl;
    image.alt = `${previewLabel(revision)} at step ${revision.step}`;
    await image.decode();
    if (generation !== renderGeneration) return;
    el("enlarge-" + name).hidden = false;
    el(name + "-empty").hidden = true;
    if (name === "current") {
      el("placement-image").src = localUrl;
      el("placement-image").hidden = false;
      updateControls();
    }
  } catch (error) {
    if (generation === renderGeneration) emptyImage(name, error.message);
  }
}

async function loadOptions() {
  const data = await api("/options", {signal: AbortSignal.timeout(8000)});
  const model = el("model").value;
  /** @type {ReturnType<typeof readStack>} */
  let stack = "default";
  try { stack = readStack() || stack; } catch { stack = selected?.settings.stack ?? stack; }
  models = data.models;
  modelSelect(model);
  stackSelect(stack);
}

async function loadLocation({preserveView = false} = {}) {
  const request = ++navigation;
  const beforeView = viewVersion;
  const link = readLink(location.hash);
  if (!link) return;
  if (link.kind === "tree") {
    const value = await api(treePath(link.id));
    if (request !== navigation) return;
    if (!workspace) {
      if (!trees.has(value.id)) trees.clear();
      receiveTree(value);
    }
    if (viewVersion === beforeView && !preserveView) openRevision(value.head, false);
    else repaint();
    return;
  }
  const value = await api(workspacePath(link.id));
  if (request !== navigation) return;
  if (workspace?.id !== value.id) {
    trees.clear();
    comparisonId = "";
    workspace = value;
    if (viewVersion === beforeView) { tree = undefined; selected = undefined; }
  } else {
    mergeWorkspace(value);
  }
  const results = await Promise.allSettled(value.trees.map(member => api(treePath(member.id))));
  if (request !== navigation) return;
  for (const result of results) {
    if (result.status === "fulfilled") receiveTree(result.value);
  }
  if (viewVersion === beforeView && !preserveView && trees.size) {
    openRevision(revisionEntry(link.revision)?.revision.id ?? selectableTree().head);
  } else {
    repaint();
  }
  const failure = results.find(result => result.status === "rejected");
  if (failure) throw failure.reason;
}

async function initialize() {
  const results = await Promise.allSettled([loadOptions(), loadLocation()]);
  const failure = results.find(result => result.status === "rejected");
  if (failure) throw failure.reason;
}

function mergeWorkspace(value, touchedTree) {
  if (!workspace || workspace.id !== value.id) {
    workspace = value;
    return;
  }
  for (const member of value.trees) {
    const index = workspace.trees.findIndex(entry => entry.id === member.id);
    if (index === -1) workspace.trees.push(member);
    else if (member.id === touchedTree) workspace.trees[index] = member;
  }
}

async function ensureWorkspace() {
  if (workspaceOpening) return workspaceOpening;
  if (workspace) return workspace;
  const existing = [...trees.keys()];
  const owner = existing[0] ?? "";
  const opening = (async () => {
    const key = "radiance-experiment-workspace:" + owner;
    const saved = sessionStorage.getItem(key);
    const idempotency_key = saved || operationId();
    sessionStorage.setItem(key, idempotency_key);
    const value = await api("/workspaces", {body: {idempotency_key}});
    for (const id of existing) {
      const attachKey = "radiance-experiment-attach:" + value.id + ":" + id;
      const attachment = sessionStorage.getItem(attachKey) ?? operationId();
      sessionStorage.setItem(attachKey, attachment);
      const attached = await api(workspacePath(value.id) + "/trees", {
        body: {tree_id: id, idempotency_key: attachment},
      });
      value.trees = attached.trees;
    }
    mergeWorkspace(value);
    sessionStorage.removeItem(key);
    for (const id of existing) sessionStorage.removeItem("radiance-experiment-attach:" + value.id + ":" + id);
    writeWorkspaceLink();
    repaint();
    return workspace;
  })();
  workspaceOpening = opening;
  try {
    return await opening;
  } finally {
    workspaceOpening = undefined;
  }
}

function paintOperations() {
  const list = el("operations");
  list.replaceChildren();
  const owner = workspace?.id ?? tree?.id ?? "";
  for (const [id, operation] of operations) {
    if (operation.owner && operation.owner !== owner && !trees.has(operation.owner)) continue;
    const row = document.createElement("li");
    const info = document.createElement("span");
    info.textContent = operation.label + (running.has(id) ? "…" :
      ` · ${failures.get(id) ?? "Request can be retried."}`);
    info.setAttribute("role", running.has(id) ? "status" : "alert");
    row.append(info);
    if (!running.has(id)) {
      const retry = document.createElement("button");
      retry.className = "quiet";
      retry.type = "button";
      retry.textContent = "Retry";
      retry.addEventListener("click", () => safely(() => dispatchOperation(id)));
      const dismiss = document.createElement("button");
      dismiss.className = "quiet";
      dismiss.type = "button";
      dismiss.textContent = "Dismiss";
      dismiss.addEventListener("click", () => safely(() => {
        forgetOperation(id);
        if (draft?.submitted === id) delete draft.submitted;
        updateControls();
      }));
      row.append(retry, dismiss);
    }
    list.append(row);
  }
  list.hidden = !list.children.length;
}

function forgetOperation(id) {
  operations.delete(id);
  failures.delete(id);
  saveOperations(sessionStorage, operations);
  paintOperations();
}

function repaint() {
  renderCanvas();
  paintOperations();
  if (selected) {
    paintComparison();
    const saved = selected.settings;
    if (tree.locked && el("setup").disabled === false) {
      modelSelect(saved.model);
      stackSelect(saved.stack);
    }
  }
  updateResolved();
}

function startOperation(path, body, label, owner, context) {
  const id = operationId();
  operations.set(id, {
    path, body: {...body, idempotency_key: id}, label, owner, context, created: Date.now(),
  });
  try {
    saveOperations(sessionStorage, operations);
  } catch (error) {
    operations.delete(id);
    throw error;
  }
  return id;
}

async function dispatchOperation(id) {
  if (running.has(id) || !operations.has(id)) return;
  const operation = operations.get(id);
  const context = operation.context ?? {};
  const beforeView = viewVersion;
  const scope = workspace?.id;
  const submittedDraft = draft?.submitted === id || (operation.path === "" && draft);
  running.add(id);
  failures.delete(id);
  paintOperations();
  updateControls();
  try {
    const value = await api(operation.path, {body: operation.body});
    if (scope !== workspace?.id) return;
    if (value.command_tree) {
      const isPlacement = operation.path.endsWith("/placement");
      const hasLaterPlacement = isPlacement && [...operations.values()].some(other =>
        other.path === operation.path && other.created > operation.created);
      if (!isPlacement || !hasLaterPlacement) mergeWorkspace(value, value.command_tree);
      if (!isPlacement) {
        const treeResult = await api(treePath(value.command_tree));
        if (scope !== workspace?.id) return;
        const newTree = receiveTree(treeResult);
        if (submittedDraft && viewVersion === beforeView) openRevision(newTree.head);
      }
    } else {
      receiveTree(value);
      const commandRevision = value.command_revision ?? value.head;
      if (viewVersion === beforeView && (submittedDraft ||
          (context.revision === selected?.id && tree?.id === value.id))) openRevision(commandRevision);
    }
    forgetOperation(id);
    if (submittedDraft && draft?.submitted === id) delete draft.submitted;
    writeWorkspaceLink();
    repaint();
  } catch (error) {
    failures.set(id, error.message);
    if (context.revision && tree?.id === operation.owner && !tree.locked) {
      const value = await api(treePath(operation.owner)).catch(() => null);
      if (value && trees.has(value.id)) receiveTree(value);
    }
  } finally {
    running.delete(id);
    repaint();
  }
}

async function newTree() {
  const current = draft;
  if (!current || current.submitted) return;
  const body = {...current.source, ...setup()};
  current.submitted = "opening";
  updateControls();
  try {
    const value = await ensureWorkspace();
    const placement = canvas.nextPlacement();
    const queued = [...operations.values()].filter(operation =>
      operation.path === workspacePath(value.id) + "/trees");
    for (const operation of queued) placement.y = Math.max(placement.y, Number(operation.body.y) + 240);
    const id = startOperation(workspacePath(value.id) + "/trees",
      {...body, ...placement}, "Create tree", value.id);
    current.submitted = id;
    await dispatchOperation(id);
  } catch (error) {
    delete current.submitted;
    throw error;
  } finally {
    updateControls();
  }
}

async function placeTree(id, x, y) {
  const value = await ensureWorkspace();
  const path = workspacePath(value.id) + "/trees/" + encodeURIComponent(id) + "/placement";
  const operation = startOperation(path, {x, y}, "Place tree", value.id);
  await dispatchOperation(operation);
}

function revisionCommand(action, values = {}, revision = selected) {
  const path = treePath(tree.id) + "/" + action;
  const id = startOperation(path, {expected_revision: revision.id, ...values},
    `${actionNames[action] ?? "Update seed screen"} · ${treeName(tree)} · ${stepLabel(revision)}`,
    tree.id, {revision: revision.id});
  return dispatchOperation(id);
}

function beginDraft(source) {
  ++viewVersion;
  expandInspector(true);
  if (el("enlarged").open) el("enlarged").close();
  draft = {previous: selected?.id ?? draft?.previous, source: source && {from_tree: tree.id, from_revision: selected.id}};
  tree = undefined;
  selected = undefined;
  releaseImages();
  writeWorkspaceLink();
  const settings = source ?? {stack: "default", prompt: "", seed: randomSeed()};
  modelSelect(settings.model ?? "");
  stackSelect(settings.stack ?? "default");
  el("prompt").value = settings.prompt;
  el("seed").value = String(settings.seed);
  el("noise-enabled").checked = false;
  invalidateNoise();
  el("step-progress").hidden = true;
  el("compare-controls").hidden = true;
  el("compare-prompt").hidden = true;
  el("snapshot").hidden = true;
  el("revision-actions").hidden = true;
  el("progress").textContent = "New tree";
  el("before-label").textContent = "Previous";
  el("current-label").textContent = "Current";
  el("placement-image").hidden = true;
  el("placement-image").removeAttribute("src");
  emptyImage("before", "The previous revision will appear here.");
  emptyImage("current", "Create the new tree to inspect its initial noise.");
  updateResolved();
  repaint();
  el("prompt").focus();
}

const maskDimensions = /** @type {const} */ (["mask-x", "mask-y", "mask-w", "mask-h"]);

function invalidateNoise() {
  ++proposalVersion;
  proposalPending = false;
  noiseProposal = undefined;
  el("noise-previews").hidden = true;
  el("strength-value").textContent = `${el("strength").value}×`;
  el("grain-value").textContent = `${el("grain").value} latent cells`;
  el("feather-value").textContent = `${el("feather").value}%`;
  const [left, top, width, height] = maskDimensions.map(id => Number(el(id).value));
  const outline = {
    left: `${left}%`,
    top: `${top}%`,
    width: `${Math.max(0, Math.min(100 - left, width))}%`,
    height: `${Math.max(0, Math.min(100 - top, height))}%`,
  };
  Object.assign(el("placement-outline").style, outline);
  Object.assign(el("enlarged-outline").style, outline);
  updateControls();
}

function noiseSettings() {
  const noise = {
    seed: readSeed("noise-seed"),
    strength: Number(el("strength").value),
    grain: Number(el("grain").value),
  };
  if (el("placement").value === "rectangle") {
    const [x, y, width, height] = maskDimensions.map(id => el(id).valueAsNumber);
    if (![x, y, width, height].every(Number.isFinite) ||
        x < 0 || y < 0 || width < 1 || height < 1 || x + width > 100 || y + height > 100) {
      throw new Error("Place the rectangle inside the preview. Width and height must be at least 1%.");
    }
    noise.mask = {
      x: x / 100,
      y: y / 100,
      width: width / 100,
      height: height / 100,
      feather: Number(el("feather").value) / 100,
    };
  }
  return noise;
}

async function proposeNoise() {
  const version = ++proposalVersion;
  const noise = noiseSettings();
  const path = treePath(tree.id) + "/noise-preview";
  const revision = selected.id;
  proposalPending = true;
  updateControls();
  try {
    const result = await api(path, {body: {expected_revision: revision, noise}});
    if (version !== proposalVersion) return;
    const field = new Image();
    const mask = new Image();
    field.src = "data:image/png;base64," + result.preview_b64;
    mask.src = "data:image/png;base64," + result.mask_b64;
    await Promise.all([field.decode(), mask.decode()]);
    if (version !== proposalVersion) return;
    el("noise-field").src = field.src;
    el("noise-mask").src = mask.src;
    el("noise-previews").hidden = false;
    noiseProposal = noise;
  } catch (error) {
    if (version === proposalVersion) throw error;
  } finally {
    if (version === proposalVersion) {
      proposalPending = false;
      updateControls();
    }
  }
}

function drawRectangle(surface, enabled) {
  let drag;
  function position(event) {
    const bounds = surface.getBoundingClientRect();
    return [
      Math.round(Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)) * 100),
      Math.round(Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height)) * 100),
    ];
  }
  surface.addEventListener("pointerdown", event => {
    if (!enabled() || event.button !== 0 || drag) return;
    surface.setPointerCapture(event.pointerId);
    drag = {id: event.pointerId, start: position(event)};
  });
  surface.addEventListener("pointermove", event => {
    if (drag?.id !== event.pointerId || !enabled()) return;
    const [startX, startY] = drag.start;
    const [endX, endY] = position(event);
    const left = Math.min(startX, endX, 99);
    const top = Math.min(startY, endY, 99);
    const values = [left, top, Math.max(1, Math.max(startX, endX) - left), Math.max(1, Math.max(startY, endY) - top)];
    for (const [index, id] of maskDimensions.entries()) el(id).value = String(values[index]);
    invalidateNoise();
  });
  surface.addEventListener("lostpointercapture", () => { drag = undefined; });
}

drawRectangle(el("placement-preview"), () => !parentAction() && !el("placement-image").hidden);
drawRectangle(el("enlarged-frame"), () => !parentAction() && !el("enlarged-outline").hidden);

/** @param {"before" | "current"} name */
function enlarge(name, draw = false) {
  const source = el(`${name}-image`);
  if (!source.getAttribute("src")) return;
  const image = el("enlarged-image");
  image.src = source.src;
  image.alt = source.alt;
  el("enlarged-title").textContent = draw ? "Place noise rectangle" : el(name + "-label").textContent;
  el("enlarged-frame").classList.toggle("mask-drawing", draw);
  el("enlarged-outline").hidden = !draw;
  el("enlarged-mask-help").hidden = !draw;
  el("enlarged").showModal();
}

function expandInspector(expanded) {
  el("toggle-inspector").setAttribute("aria-expanded", String(expanded));
}
el("toggle-inspector").addEventListener("click", () =>
  expandInspector(el("toggle-inspector").getAttribute("aria-expanded") !== "true"));

el("close-enlarged").addEventListener("click", () => el("enlarged").close());
el("enlarged").addEventListener("close", () => el("enlarged-image").removeAttribute("src"));
el("enlarge-before").addEventListener("click", () => enlarge("before"));
el("enlarge-current").addEventListener("click", () => enlarge("current"));
el("enlarge-placement").addEventListener("click", () => enlarge("current", true));

el("comparison").addEventListener("change", () => setComparison(el("comparison").value));
el("compare-current").addEventListener("click", () => setComparison(selected.id));
el("suggest-glass").addEventListener("click", () => {
  const prompt = el("prompt");
  prompt.value = prompt.value.replace(/\bceramic\b/gi, match =>
    match === match.toUpperCase() ? "GLASS" : match[0] === "C" ? "Glass" : "glass");
  prompt.focus();
  updateControls();
});
el("model").addEventListener("change", () => stackSelect());
el("stack").addEventListener("change", () => {
  if (el("stack").value === "custom" && !el("adapters").children.length) addAdapter();
  updateResolved();
});
el("add-adapter").addEventListener("click", () => {
  addAdapter().focus();
  updateResolved();
});
for (const id of ["prompt", "seed"]) el(id).addEventListener("input", updateControls);
for (const id of ["noise-enabled", "noise-seed", "strength", "grain", "placement", "feather", ...maskDimensions]) {
  el(id).addEventListener("input", invalidateNoise);
}
el("randomize").addEventListener("click", () => {
  el("seed").value = String(randomSeed());
  updateControls();
});
el("access").addEventListener("click", () => el("auth").showModal());
el("auth").addEventListener("close", () => { el("token").value = ""; });
el("cancel-auth").addEventListener("click", () => el("auth").close());
el("auth-form").addEventListener("submit", event => {
  event.preventDefault();
  setToken(el("token").value.trim());
  el("auth").close();
  safely(initialize);
});
el("new-tree").addEventListener("click", () => safely(() => beginDraft()));
el("create").addEventListener("click", () => safely(newTree));
el("copy-tree").addEventListener("click", () => safely(() => beginDraft(selected.settings)));
el("cancel-draft").addEventListener("click", () => {
  const current = revisionEntry(draft?.previous)?.revision ?? headRevision(selectableTree());
  if (current) openRevision(current.id);
});
el("save-setup").addEventListener("click", () => safely(() => revisionCommand("edit", setup())));
el("continue").addEventListener("click", () => safely(() => revisionCommand("continue")));
el("apply").addEventListener("click", () => safely(() => revisionCommand("continue", nextSettings())));
el("fork").addEventListener("click", () => safely(() => revisionCommand("fork", nextSettings())));
el("restart").addEventListener("click", () => safely(() =>
  revisionCommand(selected.id === tree.head ? "restart" : "fork-restart", conditioning())));
el("refresh").addEventListener("click", () => safely(() => loadLocation({preserveView: true})));
el("preview-noise").addEventListener("click", () => safely(proposeNoise));
window.addEventListener("hashchange", () => safely(loadLocation));

function nextSettings() {
  const values = conditioning();
  if (el("noise-enabled").checked) values.noise = noiseProposal;
  return values;
}

connectFromFragment();
if (!readLink(location.hash)) beginDraft();
else {
  invalidateNoise();
  repaint();
}
safely(initialize);
