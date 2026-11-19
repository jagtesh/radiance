const root = "/v1/experiments";
const tokenKey = "radiance-experiment-token";
const pendingCreateKey = "radiance-experiment-create";
const createLifetime = 24 * 60 * 60 * 1000;
const el = id => document.getElementById(id);
const previewNames = {
  initial_noise: "Initial noise",
  clean_estimate: "Clean-image estimate",
  final: "Final image",
};
let token = sessionStorage.getItem(tokenKey) ?? "";
let models = [];
let tree;
let selected;
let busy = false;
let pending;
let pendingCreate = readPendingCreate();
let copySource;
let comparisonId = "";
let noiseProposal;
let imageUrls = [];
let renderGeneration = 0;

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

async function api(path = "", {body, blob = false, signal} = {}) {
  const headers = {};
  if (token) headers.Authorization = `Bearer ${token}`;
  if (body !== undefined) headers["Content-Type"] = "application/json";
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
    const error = new Error(detail || `Request failed (HTTP ${response.status}).`);
    error.status = response.status;
    throw error;
  }
  return blob ? response.blob() : response.json();
}

function notice(id, message = "") {
  el(id).textContent = message;
  el(id).hidden = !message;
}

async function run(message, work) {
  if (busy) return;
  busy = true;
  notice("error");
  notice("status", message);
  updateControls();
  try {
    await work();
  } catch (error) {
    notice("error", error.message);
  } finally {
    busy = false;
    notice("status");
    updateControls();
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
  weight.value = adapter?.weight ?? choices[0]?.weight ?? 1;
  weightLabel.append(weight);
  select.addEventListener("change", () => {
    weight.value = choices.find(item => item.name === select.value)?.weight ?? 1;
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
      stack?.adapters ?? (profile === "base" ? [] :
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
  return !tree || (!tree.locked && selected?.id === tree.head && selected.step === 0);
}

function updateControls() {
  const atHead = Boolean(selected && selected.id === tree.head);
  const canAdvance = atHead && selected.step < selected.total_steps;
  const changed = hasChanges();
  const injecting = el("noise-enabled").checked;
  const seedScreenEdited = canEditSetup() && changed;
  const lockedSeedChanged = Boolean(atHead && tree.locked && selected.step === 0 &&
    Number(el("seed").value) !== selected.settings.seed);
  const recovering = Boolean(!tree && pendingCreate);
  el("setup").disabled = busy || recovering || !canEditSetup();
  el("model").disabled = !models.length;
  el("stack").disabled = !models.length;
  el("inputs").disabled = busy || recovering || (Boolean(tree) && !atHead);
  el("suggest-glass").hidden = !/\bceramic\b/i.test(el("prompt").value) ||
    !/\bteapot\b/i.test(el("prompt").value) || (Boolean(tree) && !atHead);
  el("comparison").disabled = busy;
  el("noise-controls").disabled = busy || !canAdvance || seedScreenEdited;
  el("noise-inspector").hidden = !canAdvance;
  el("noise-fields").hidden = !injecting;
  el("rectangle").hidden = el("placement").value === "whole";
  el("create").hidden = Boolean(tree);
  el("create").disabled = busy || (!models.length && !recovering);
  el("create").textContent = recovering ? "Retry creating tree" : "Create tree";
  el("dismiss-create").hidden = !recovering;
  el("dismiss-create").disabled = busy;
  el("copy-tree").disabled = busy || !selected || !models.length;
  el("refresh").disabled = busy || !tree;
  el("access").disabled = busy;
  el("save-setup").hidden = !tree || !canEditSetup() || !changed;
  el("continue").hidden = !canAdvance || changed || injecting;
  el("continue").disabled = busy || changed || injecting;
  el("apply").hidden = !canAdvance || seedScreenEdited || (!changed && !injecting);
  el("apply").disabled = busy || lockedSeedChanged || (injecting && !noiseProposal);
  el("restart").hidden = !atHead || (!tree.locked && selected.step === 0);
  el("restart").disabled = busy;
  el("restart-help").hidden = !lockedSeedChanged;
  el("proposal-help").hidden = !injecting || Boolean(noiseProposal);
  for (const id of ["save-setup", "preview-noise"]) el(id).disabled = busy;
  for (const button of el("revisions").querySelectorAll("button")) button.disabled = busy;
}

const revisionPath = () => "/" + encodeURIComponent(tree.id);
const browserTree = () => location.hash.slice(1);
const headRevision = () => tree.revisions.find(revision => revision.id === tree.head);

function previewLabel(revision) {
  return previewNames[revision.preview_kind] ?? (revision.step === 0 ? "Initial noise" : "Preview");
}

function showRevision(revision) {
  selected = revision;
  const settings = selected.settings;
  modelSelect(settings.model);
  stackSelect(settings.stack ?? "default");
  el("prompt").value = settings.prompt;
  el("seed").value = settings.seed;
  el("noise-seed").value = settings.seed;
  el("noise-enabled").checked = false;
  invalidateNoise();
  updateResolved();
  renderRevision().catch(error => notice("error", error.message));
}

function useTree(value) {
  if (tree?.id !== value.id) comparisonId = "";
  tree = value;
  if (!headRevision()) throw new Error("The saved tree has no current revision.");
  history.replaceState(null, "", "#" + encodeURIComponent(tree.id));
  showRevision(headRevision());
}

function maskDescription(mask) {
  const pct = value => `${Math.round(value * 100)}%`;
  return `rectangle at ${pct(mask.x)} left, ${pct(mask.y)} top, ${pct(mask.width)} wide, ${pct(mask.height)} tall, ${pct(mask.feather)} feather`;
}

function trajectories() {
  const runs = [];
  for (const revision of tree.revisions) {
    if (!runs.length || (revision.step === 0 && revision.action !== "edit")) runs.push([]);
    runs.at(-1).push(revision);
  }
  return runs;
}

function stepLabel(revision) {
  return revision.action === "edit" ? "Seed screen edit" : `Step ${revision.step}`;
}

function paintHistory(runs) {
  const list = el("revisions");
  const compare = el("comparison");
  compare.replaceChildren(option("", "Previous revision"));
  list.replaceChildren(...runs.map((revisions, index) => {
    const name = `Run ${index + 1}`;
    const group = document.createElement("li");
    const label = document.createElement("span");
    const steps = document.createElement("ol");
    label.textContent = name;
    steps.setAttribute("aria-label", name);
    const choices = document.createElement("optgroup");
    choices.label = name;
    for (const revision of revisions) {
      const row = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "quiet";
      button.textContent = stepLabel(revision);
      button.title = revision.action + " · " + revision.settings.prompt;
      if (revision.id === selected.id) button.setAttribute("aria-current", "true");
      button.addEventListener("click", () => {
        notice("error");
        showRevision(revision);
        el("revisions").querySelector('[aria-current="true"]')?.focus();
      });
      row.append(button);
      steps.append(row);
      if (revision.id !== selected.id) choices.append(option(revision.id, stepLabel(revision)));
    }
    if (choices.children.length) compare.append(choices);
    group.append(label, steps);
    return group;
  }));
  compare.value = comparisonId;
  el("compare-controls").hidden = tree.revisions.length < 2;
}

function emptyImage(name, message) {
  const image = el(name + "-image");
  image.hidden = true;
  image.removeAttribute("src");
  el(name + "-empty").textContent = message;
  el(name + "-empty").hidden = false;
}

async function renderRevision() {
  const generation = ++renderGeneration;
  for (const url of imageUrls) URL.revokeObjectURL(url);
  imageUrls = [];
  const runs = trajectories();
  const comparison = tree.revisions.find(revision => revision.id === comparisonId && revision.id !== selected.id);
  if (!comparison) comparisonId = "";
  const previous = comparison ?? tree.revisions.find(revision => revision.id === selected.parent);
  const historical = selected.id === tree.head ? "" : " · History";
  el("progress").textContent = `Step ${selected.step} of ${selected.total_steps}${historical}`;
  const progress = el("step-progress");
  progress.max = selected.total_steps;
  progress.value = selected.step;
  progress.hidden = false;
  el("snapshot").hidden = false;
  el("used-prompt").textContent = selected.settings.prompt;
  el("used-seed").textContent = selected.settings.seed;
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
  const beforeTitle = comparison
    ? `Run ${runs.findIndex(run => run.includes(comparison)) + 1} · ${stepLabel(comparison)}`
    : "Previous";
  el("before-label").textContent = previous ? `${beforeTitle} · ${previewLabel(previous)}` : "Previous";
  el("compare-prompt").hidden = !comparison;
  el("compare-prompt").textContent = comparison
    ? `“${comparison.settings.prompt}” · Seed ${comparison.settings.seed}`
    : "";
  el("current-label").textContent = `Current · ${previewLabel(selected)}`;
  emptyImage("before", previous ? "Loading preview…" : "This is the first revision.");
  emptyImage("current", "Loading preview…");
  paintHistory(runs);
  updateControls();
  await Promise.allSettled([
    loadImage("before", previous, generation),
    loadImage("current", selected, generation),
  ]);
}

async function loadImage(name, revision, generation) {
  if (!revision) return;
  try {
    const url = new URL(revision.preview, location.origin);
    if (url.origin !== location.origin || !url.pathname.startsWith(root + "/")) throw new Error("Invalid preview URL.");
    const blob = await api(url.pathname.slice(root.length) + url.search, {blob: true});
    if (generation !== renderGeneration) return;
    const localUrl = URL.createObjectURL(blob);
    imageUrls.push(localUrl);
    const image = el(name + "-image");
    image.src = localUrl;
    image.alt = `${previewLabel(revision)} at step ${revision.step}`;
    await image.decode();
    if (generation !== renderGeneration) return;
    image.hidden = false;
    el(name + "-empty").hidden = true;
    if (name === "current") {
      el("placement-image").src = localUrl;
      el("placement-image").hidden = false;
    }
  } catch (error) {
    if (generation === renderGeneration) emptyImage(name, error.message);
  }
}

async function loadOptions() {
  const data = await api("/options", {signal: AbortSignal.timeout(8000)});
  models = data.models;
  const current = selected?.settings ?? pendingCreate?.body;
  modelSelect(current?.model ?? (el("model").value || undefined));
  stackSelect(current?.stack ?? "default");
}

async function openTree() {
  const id = browserTree();
  if (id) useTree(await api("/" + encodeURIComponent(id)));
}

async function initialize() {
  const opening = browserTree() ? openTree() : resumeCreation();
  const [catalog, saved] = await Promise.allSettled([loadOptions(), opening]);
  const failures = [];
  if (catalog.status === "rejected") failures.push("Model catalog unavailable. " + catalog.reason.message);
  if (saved.status === "rejected") failures.push(saved.reason.message);
  if (failures.length) throw new Error(failures.join(" "));
}

function readPendingCreate() {
  try {
    const saved = JSON.parse(sessionStorage.getItem(pendingCreateKey));
    if (saved?.expires > Date.now() && saved.body?.idempotency_key) return saved;
    sessionStorage.removeItem(pendingCreateKey);
  } catch {
    // Storage may be disabled or contain an incomplete entry.
  }
}

function clearPendingCreate() {
  pendingCreate = undefined;
  sessionStorage.removeItem(pendingCreateKey);
}

function randomId() {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  return Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join("");
}

function restoreCreationDraft(body) {
  modelSelect(body.model);
  stackSelect(body.stack);
  el("prompt").value = body.prompt;
  el("seed").value = body.seed;
  updateControls();
}

async function resumeCreation() {
  if (!pendingCreate) return;
  if (pendingCreate.expires <= Date.now()) {
    clearPendingCreate();
    throw new Error("The saved creation request expired. Create a tree to start again.");
  }
  const {body} = pendingCreate;
  restoreCreationDraft(body);
  try {
    useTree(await api("", {body}));
    clearPendingCreate();
    copySource = undefined;
  } catch (error) {
    if (error.status === 400 || error.status === 409 || error.status === 422) clearPendingCreate();
    else throw new Error("Tree creation is pending. " + error.message);
    throw error;
  }
}

function newTree() {
  if (!pendingCreate) {
    const body = {...copySource, ...setup(), idempotency_key: randomId()};
    pendingCreate = {body, expires: Date.now() + createLifetime};
    try {
      sessionStorage.setItem(pendingCreateKey, JSON.stringify(pendingCreate));
    } catch {
      pendingCreate = undefined;
      throw new Error("This tab could not store the creation request. Check that session storage is available.");
    }
  }
  return resumeCreation();
}

function command(action, values) {
  const path = revisionPath() + "/" + action;
  return sendCommand(path, {expected_revision: selected.id, ...values}).then(useTree).catch(async error => {
    if (action === "advance" && !tree.locked) {
      const updated = await api(revisionPath()).catch(() => null);
      if (updated?.locked && updated.head === tree.head) {
        tree.locked = true;
        updateResolved();
      }
    }
    throw error;
  });
}

function sendCommand(path, body) {
  const fingerprint = JSON.stringify({path, body});
  if (pending?.fingerprint !== fingerprint) {
    pending = {fingerprint, idempotencyKey: randomId()};
  }
  return api(path, {body: {...body, idempotency_key: pending.idempotencyKey}})
    .then(result => {
      pending = undefined;
      return result;
    });
}

function resetForCopy() {
  const saved = selected.settings;
  const draft = {
    model: el("model").value || saved.model,
    stack: readStack(),
    prompt: el("prompt").value,
    seed: el("seed").value,
  };
  copySource = {from_tree: tree.id, from_revision: selected.id};
  tree = undefined;
  selected = undefined;
  comparisonId = "";
  el("step-progress").hidden = true;
  el("compare-controls").hidden = true;
  el("compare-prompt").hidden = true;
  ++renderGeneration;
  for (const url of imageUrls) URL.revokeObjectURL(url);
  imageUrls = [];
  history.replaceState(null, "", location.pathname + location.search);
  modelSelect(draft.model);
  stackSelect(draft.stack);
  el("prompt").value = draft.prompt;
  el("seed").value = draft.seed;
  el("snapshot").hidden = true;
  el("progress").textContent = "New tree";
  el("before-label").textContent = "Previous";
  el("current-label").textContent = "Current";
  emptyImage("before", "The previous revision will appear here.");
  emptyImage("current", "Create the new tree to inspect its initial noise.");
  const row = document.createElement("li");
  row.id = "history-empty";
  row.textContent = "Revisions appear as you advance or restart.";
  el("revisions").replaceChildren(row);
  el("noise-enabled").checked = false;
  invalidateNoise();
  updateResolved();
  el("model").focus();
}

const maskDimensions = ["mask-x", "mask-y", "mask-w", "mask-h"];

function invalidateNoise() {
  noiseProposal = undefined;
  el("noise-previews").hidden = true;
  el("strength-value").textContent = `${el("strength").value}×`;
  el("grain-value").textContent = `${el("grain").value} latent cells`;
  el("feather-value").textContent = `${el("feather").value}%`;
  const [left, top, width, height] = maskDimensions.map(id => Number(el(id).value));
  Object.assign(el("placement-outline").style, {
    left: `${left}%`,
    top: `${top}%`,
    width: `${Math.max(0, Math.min(100 - left, width))}%`,
    height: `${Math.max(0, Math.min(100 - top, height))}%`,
  });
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

function proposeNoise() {
  return run("Inspecting the proposed noise…", async () => {
    const noise = noiseSettings();
    const result = await api(revisionPath() + "/noise-preview", {
      body: {expected_revision: selected.id, noise},
    });
    const field = el("noise-field");
    const mask = el("noise-mask");
    field.src = "data:image/png;base64," + result.preview_b64;
    mask.src = "data:image/png;base64," + result.mask_b64;
    await Promise.all([field.decode(), mask.decode()]);
    el("noise-previews").hidden = false;
    noiseProposal = noise;
  });
}

const placement = el("placement-preview");
let drag;
function position(event) {
  const bounds = placement.getBoundingClientRect();
  return [
    Math.round(Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)) * 100),
    Math.round(Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height)) * 100),
  ];
}
placement.addEventListener("pointerdown", event => {
  if (busy || event.button !== 0 || drag || el("placement-image").hidden) return;
  placement.setPointerCapture(event.pointerId);
  drag = {id: event.pointerId, start: position(event)};
});
placement.addEventListener("pointermove", event => {
  if (drag?.id !== event.pointerId || busy) return;
  const [startX, startY] = drag.start;
  const [endX, endY] = position(event);
  const left = Math.min(startX, endX, 99);
  const top = Math.min(startY, endY, 99);
  const values = [left, top, Math.max(1, Math.max(startX, endX) - left), Math.max(1, Math.max(startY, endY) - top)];
  for (const [index, id] of maskDimensions.entries()) el(id).value = values[index];
  invalidateNoise();
});
placement.addEventListener("lostpointercapture", () => { drag = undefined; });

el("comparison").addEventListener("change", () => {
  comparisonId = el("comparison").value;
  renderRevision().catch(error => notice("error", error.message));
});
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
  const [high, low] = crypto.getRandomValues(new Uint32Array(2));
  el("seed").value = (high & 0x1fffff) * 2 ** 32 + low;
  updateControls();
});
el("access").addEventListener("click", () => el("auth").showModal());
el("auth").addEventListener("close", () => { el("token").value = ""; });
el("cancel-auth").addEventListener("click", () => el("auth").close());
el("auth-form").addEventListener("submit", event => {
  event.preventDefault();
  setToken(el("token").value.trim());
  el("auth").close();
  run("Connecting…", initialize);
});
el("create").addEventListener("click", () => run("Creating the seed screen…", newTree));
el("dismiss-create").addEventListener("click", () => {
  clearPendingCreate();
  notice("error");
  updateControls();
});
el("copy-tree").addEventListener("click", () => run("Copying settings…", resetForCopy));
el("save-setup").addEventListener("click", () => run("Updating the seed screen…", () => command("edit", setup())));
el("continue").addEventListener("click", () => run("Advancing one step…", () => command("advance")));
el("apply").addEventListener("click", () => run("Applying settings and advancing one step…", () => {
  const values = conditioning();
  if (el("noise-enabled").checked) values.noise = noiseProposal;
  return command("advance", values);
}));
el("restart").addEventListener("click", () => run("Generating initial noise for the new run…", () => command("restart", conditioning())));
el("refresh").addEventListener("click", () => run("Refreshing revision history…", openTree));
el("preview-noise").addEventListener("click", proposeNoise);

invalidateNoise();
connectFromFragment();
run("Loading experiment options…", initialize);
