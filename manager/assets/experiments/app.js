import {createBranchCanvas} from "./canvas.js";
import {createDetailEditor} from "./detail.js";
import {createImageViewer} from "./image-viewer.js";
import {createPreviewCache} from "./preview-cache.js";
import {loadOperations, operationId, randomSeed, readLink, saveOperations, workspaceLink} from "./workspace.js";

const root = "/v1/experiments";
const previews = createPreviewCache((path, signal) => api(path, {blob: true, signal}));
const tokenKey = "radiance-experiment-token";
const lastWorkspaceKey = "radiance-experiment-last-workspace";
const standardOpeningSteps = 2;
/**
 * @typedef {"model" | "stack" | "resolution" | "opening-pace" | "comparison" | "placement"} SelectId
 * @typedef {"seed" | "token" | "noise-seed" | "noise-enabled" | "strength" | "grain" |
 *   "feather" | "mask-x" | "mask-y" | "mask-w" | "mask-h" | "resolution-width" | "resolution-height" |
 *   "new-workspace-name" | "rename-workspace" | "workspace-filter"} InputId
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
  refined_image: "Refined image",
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
let workspaceVersion = 0;
const workspaceMutationVersions = new Map();
let pickerVersion = 0;
let pickerListVersion = 0;
let pickerBusy = false;
const workspaceNameRequests = new Map();
const placementsInFlight = new Map();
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
let enlargementVersion = 0;
let enlargementController;
let enlargedPreviewUrl;
let lastDecodedEnlargement;
let enlargedHistory;
const operations = loadOperations(sessionStorage);
const running = new Set();
const queued = new Set();
const failures = new Map();

function setToken(value) {
  if (token !== value) {
    previews.clear();
    canvas.clearThumbnails();
    releaseImages();
    if (el("enlarged").open) closeEnlargement();
    clearDecodedEnlargement();
    if (selected) {
      emptyImage("before", "Loading preview…");
      emptyImage("current", "Loading preview…");
      el("placement-image").hidden = true;
      el("placement-image").removeAttribute("src");
      updateControls();
    }
  }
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
    throw Object.assign(new Error(detail || `Request failed (HTTP ${response.status}).`),
      {type: data?.error?.type, status:response.status});
  }
  return blob ? response.blob() : response.json();
}

function notice(id, message = "") {
  const target = el(id);
  if (target.textContent !== message) target.textContent = message;
  if (id !== "status" && id !== "error") target.hidden = !message;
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

function resolutionLabel(size) {
  return typeof size === "string" && /^\d+x\d+$/.test(size) ? size.replace("x", " × ") : "";
}

function selectResolution(size) {
  const select = el("resolution");
  const [width = "", height = ""] = resolutionLabel(size) ? size.split("x") : [];
  select.value = "";
  if (width && height) {
    select.value = [...select.options].some(entry => entry.value === size) ? size : "custom";
  }
  el("resolution-width").value = width;
  el("resolution-height").value = height;
}

function resolutionChoice() {
  const size = el("resolution").value;
  if (size !== "custom") return size;
  return `${el("resolution-width").value}x${el("resolution-height").value}`;
}

function validCanvasSide(side) {
  return side >= 16 && side <= 2048 && side % 16 === 0;
}

function readResolution() {
  if (el("resolution").value !== "custom") return resolutionChoice();
  const width = el("resolution-width").valueAsNumber;
  const height = el("resolution-height").valueAsNumber;
  if (![width, height].every(validCanvasSide)) {
    throw new Error("Enter a width and height from 16 to 2048 pixels in multiples of 16.");
  }
  return `${width}x${height}`;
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
  return {...conditioning(), model, stack: readStack(), opening_steps: Number(el("opening-pace").value)};
}

function hasChanges() {
  if (!selected) return false;
  try {
    const saved = selected.settings;
    const edits = canEditSetup() ? setup() : conditioning();
    return Object.entries(edits).some(([key, value]) => JSON.stringify(value) !==
      JSON.stringify(saved[key] ?? (key === "opening_steps" ? standardOpeningSteps : "default")));
  } catch {
    return true;
  }
}

function canEditSetup() {
  return Boolean(draft || (selected && tree && !tree.locked &&
    selected.id === tree.head && selected.step === 0));
}

function hasDraftChanges() {
  return Boolean(draft && (el("prompt").value.trim() || el("seed").value !== draft.initialSeed ||
    el("model").value !== (draft.initialModel || models[0]?.id || "") || el("stack").value !== "default" ||
    resolutionChoice() !== draft.initialResolution || el("opening-pace").value !== draft.initialOpeningPace));
}

function parentAction(entry = selected && {tree, revision: selected}) {
  return Boolean(entry && [...operations.values()].some(operation =>
    operationInWorkspace(operation) && !operation.context?.stale &&
    operation.path.startsWith(treePath(entry.tree.id) + "/") &&
    operation.body.expected_revision === entry.revision.id));
}

function checkpointActions(entry) {
  if (!entry) return {};
  const {tree: target, revision} = entry;
  const head = headRevision(target);
  // A seed screen saved before setup was finalized can use a different recipe.
  const compatible = target.locked
    ? (head.settings.opening_steps ?? standardOpeningSteps) ===
      (revision.settings.opening_steps ?? standardOpeningSteps) &&
      ["model", "stack", "adapters", "size", "steps"].every(key =>
      JSON.stringify(head.settings[key]) === JSON.stringify(revision.settings[key]))
    : revision.id === target.head;
  const canBranch = compatible;
  const refining = revision.step >= revision.total_steps;
  const canAdvance = canBranch && !target.revisions.some(item =>
    item.parent === revision.id && ["advance", "continue"].includes(item.action));
  const editing = revision.id === selected?.id;
  const changed = editing && hasChanges();
  const injecting = editing && el("noise-enabled").checked;
  const seedScreenEdited = editing && canEditSetup() && changed;
  const lockedSeedChanged = editing && target.locked && revision.step === 0 &&
    Number(el("seed").value) !== revision.settings.seed;
  const inFlight = parentAction(entry);
  const canSwitchInspector = !hasDraftChanges() &&
    !(selected && !parentAction() && ((editing ? changed : hasChanges()) || el("noise-enabled").checked));
  const ready = canBranch && !inFlight && !seedScreenEdited && !lockedSeedChanged &&
    (!injecting || Boolean(noiseProposal));
  return {
    canBranch, canAdvance, changed, injecting, seedScreenEdited, lockedSeedChanged, inFlight,
    preview: Boolean(revision.preview), detail: canRefineArea(revision),
    compare: true, copy: Boolean(models.length) && canSwitchInspector,
    continuation: canAdvance && ready, fork: ready,
    forkLabel: refining ? "Fork & refine" : "Fork & advance",
    noise: canBranch && !inFlight && !seedScreenEdited && (editing || canSwitchInspector),
    continuationLabel: refining
      ? (changed || injecting ? "Apply & refine" : "Refine")
      : (changed || injecting ? "Apply & continue" : "Continue"),
  };
}

function updateControls() {
  const hasRevision = Boolean(selected && tree);
  const {canBranch, canAdvance, changed, injecting = el("noise-enabled").checked,
    seedScreenEdited, lockedSeedChanged, inFlight, continuation, fork, noise} =
    checkpointActions(hasRevision && {tree, revision: selected});
  el("setup").disabled = !canEditSetup() || inFlight;
  el("model").disabled = !models.length;
  el("stack").disabled = !models.length;
  el("resolution-setting").hidden = !draft;
  el("opening-pace-setting").hidden = !canEditSetup();
  el("opening-pace-summary").hidden = canEditSetup();
  const draftOptionsDisabled = !models.length || Boolean(draft?.submitted);
  el("opening-pace").disabled = draftOptionsDisabled || inFlight;
  el("resolution").disabled = draftOptionsDisabled;
  el("custom-resolution").hidden = el("resolution").value !== "custom";
  el("resolution-width").disabled = draftOptionsDisabled;
  el("resolution-height").disabled = draftOptionsDisabled;
  if (draft) {
    const [width, height] = resolutionChoice().split("x").map(Number);
    const finalSize = [width, height].every(validCanvasSide) ? ` Final image ${width * 2} × ${height * 2}.` : "";
    const resolutionHelp = finalSize
      ? `Generation canvas.${finalSize}`
      : "The canvas sets the generation size. Krea2 doubles each side of the final image.";
    notice("final-resolution", resolutionHelp);
  }
  el("inputs").disabled = (!draft && !hasRevision) || inFlight;
  el("suggest-glass").hidden = !/\bceramic\b/i.test(el("prompt").value) ||
    !/\bteapot\b/i.test(el("prompt").value);
  el("noise-controls").disabled = !noise;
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
  el("continue").disabled = !continuation;
  el("apply").hidden = !canAdvance || seedScreenEdited || (!changed && !injecting);
  el("apply").disabled = !continuation;
  const refining = hasRevision && selected.step >= selected.total_steps;
  el("continue").textContent = refining ? "Refine" : "Continue";
  el("apply").textContent = refining ? "Apply & refine" : "Apply & continue";
  el("fork").hidden = !canBranch;
  el("fork").textContent = refining ? "Fork & refine" : "Fork & advance";
  el("fork").className = canAdvance ? "quiet" : "primary";
  el("fork").disabled = !fork;
  el("restart").hidden = !hasRevision || (!tree.locked && selected.step === 0);
  el("restart").disabled = inFlight;
  el("restart-help").hidden = !lockedSeedChanged;
  el("refinement-help").hidden = !refining;
  el("proposal-help").hidden = !injecting || Boolean(noiseProposal);
  el("preview-noise").disabled = proposalPending;
  el("enlarge-placement").disabled = !el("placement-image").getAttribute("src");
  canvas.refreshActions?.();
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

function loadPrompt(original) {
  const field = el("prompt");
  field.value = original;
  field.placeholder = original;
  field.title = original ? `Original prompt: ${original}` : "";
}

function openRevision(id, writeLink = true) {
  const entry = revisionEntry(id);
  if (!entry) return;
  ++viewVersion;
  expandInspector(true);
  closeEnlargement();
  draft = undefined;
  tree = entry.tree;
  selected = entry.revision;
  if (writeLink) writeWorkspaceLink();
  const settings = selected.settings;
  el("opening-pace").value = String(settings.opening_steps ?? standardOpeningSteps);
  modelSelect(settings.model);
  stackSelect(settings.stack ?? "default");
  loadPrompt(settings.prompt);
  el("seed").value = String(settings.seed);
  el("noise-seed").value = String(settings.seed);
  el("noise-enabled").checked = false;
  el("strength").value = el("strength").defaultValue;
  el("grain").value = el("grain").defaultValue;
  el("placement").selectedIndex = 0;
  el("feather").value = el("feather").defaultValue;
  for (const id of maskDimensions) el(id).value = el(id).defaultValue;
  invalidateNoise();
  updateResolved();
  renderCanvas();
  paintOperations();
  renderRevision().catch(showError);
}

function writeWorkspaceLink() {
  if (!workspace) return;
  sessionStorage.setItem(lastWorkspaceKey, workspace.id);
  if (selected) sessionStorage.setItem(workspaceFocusKey(workspace.id), selected.id);
  history.replaceState(null, "", workspaceLink(workspace.id, selected?.id));
}

const workspaceFocusKey = id => "radiance-experiment-workspace-focus:" + id;
const workspaceName = value => value.name?.trim() || "Workspace " + value.id.slice(0, 8);

function paintWorkspaceTitle() {
  el("workspace-title").textContent = workspace ? workspaceName(workspace) : "Workspaces";
  if (workspace) el("workspaces").setAttribute("aria-label", "Workspaces, current workspace " + workspaceName(workspace));
  else el("workspaces").removeAttribute("aria-label");
}

function receiveTree(value) {
  if (!headRevision(value)) throw new Error("The saved tree has no current revision.");
  const old = trees.get(value.id);
  if (old && (old.revisions.length > value.revisions.length || (old.locked && !value.locked))) return old;
  const revisions = new Map(old?.revisions.map(revision => [revision.id, revision.detail]));
  for (const revision of value.revisions) {
    const latest = revisions.get(revision.id);
    if ((latest?.version ?? 0) > (revision.detail?.version ?? 0)) revision.detail = latest;
  }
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

const canRefineArea = revision => ["final", "refined_image"].includes(revision?.preview_kind);
const imagePath = revision => revision.detail?.canvas ?? revision.preview;
const thumbnailPath = revision => revision.detail?.thumbnail ?? revision.thumbnail ?? revision.preview;
const detail = createDetailEditor({
  request: api,
  image: previewBlob,
  changed: ({id}, state) => {
    const entry = revisionEntry(id);
    if (!entry || (entry.revision.detail?.version ?? 0) >= state.version) return;
    entry.revision.detail = {version:state.version, layer_count:state.layers.length,
      canvas:state.canvas, thumbnail:state.thumbnail};
    renderCanvas();
    if (selected?.id === id || selected?.parent === id || comparisonId === id) renderRevision().catch(showError);
    const history = enlargedHistory;
    if (history?.items[history.requested]?.id === id) showEnlargedCheckpoint(history, history.requested).catch(showError);
  },
});

function refineArea(id) {
  const entry = revisionEntry(id);
  if (!canRefineArea(entry?.revision)) return;
  return detail.open({
    id, label: `${treeName(entry.tree)} · ${stepLabel(entry.revision)}`,
    path: treePath(entry.tree.id) + "/detail/" + encodeURIComponent(id),
  });
}

const canvas = createBranchCanvas(el("branch-canvas"), {
  onFocus: id => selected?.id === id ? expandInspector(true) : openRevision(id),
  onCompare: id => setComparison(id),
  actions: id => checkpointActions(revisionEntry(id)),
  onContinue: id => safely(() => checkpointCommand(id, "continue")),
  onFork: id => safely(() => checkpointCommand(id, "fork")),
  onEnlarge: (id, source) => safely(() => previewCheckpoint(id, source)),
  onDetail: id => safely(() => refineArea(id)),
  onCopy: id => safely(() => {
    const entry = revisionEntry(id);
    if (checkpointActions(entry).copy) beginDraft(entry);
  }),
  onNoise: id => safely(() => openNoiseControls(id)),
  onPlace: (id, x, y) => safely(() => placeTree(id, x, y)),
  loadThumbnail: (id, signal) => {
    const {revision} = revisionEntry(id);
    return previewBlob(thumbnailPath(revision), signal);
  },
});

function incomingEdit(revision, parent) {
  const changes = parent ? ["prompt", "seed", "model", "stack"].filter(key =>
    JSON.stringify(parent.settings[key]) !== JSON.stringify(revision.settings[key])) : [];
  if (parent && (parent.settings.opening_steps ?? standardOpeningSteps) !==
      (revision.settings.opening_steps ?? standardOpeningSteps)) changes.push("opening pace");
  if (revision.noise) changes.push("noise");
  return changes;
}

function edgeEdit(revision, parent) {
  const changes = incomingEdit(revision, parent);
  if (!changes.length) return undefined;
  return {
    address: revision.address ?? stepLabel(revision),
    prompt: revision.settings.prompt,
    previousPrompt: changes.includes("prompt") ? parent.settings.prompt : undefined,
    changes: changes.filter(key => key !== "prompt").map(key =>
      key === "seed" ? "Seed " + revision.settings.seed :
      key === "noise" ? "Added noise" : key === "stack" ? "LoRA stack changed" :
      key === "opening pace" ? "Opening pace changed" : "Model changed"),
  };
}

function renderCanvas() {
  const nodes = [...trees.values()].flatMap(value => {
    const revisions = new Map(value.revisions.map(revision => [revision.id, revision]));
    return value.revisions.map(revision => ({
      id: revision.id, parentId: revision.parent ?? null, step: revision.step,
      address: revision.address ?? stepLabel(revision), action: revision.action,
      treeId: value.id, independent: revision.action === "restart" || revision.action === "fork-restart",
      rootTitle: revision.parent ? undefined : treeName(value),
      thumbnailKey: thumbnailPath(revision),
      layerCount: revision.detail?.layer_count ?? 0,
      incomingEdit: edgeEdit(revision, revisions.get(revision.parent)),
    }));
  });
  const placements = (workspace?.trees ?? []).map(member =>
    placementsInFlight.get(member.id)?.position ?? member);
  for (const [id, operation] of operations) {
    if (!operationInWorkspace(operation) || isLegacyRebuild(operation) || operation.context?.stale) continue;
    const parent = operation.body.expected_revision;
    const entry = typeof parent === "string" ? revisionEntry(parent) : undefined;
    const action = operation.path.split("/").at(-1);
    if (entry && ["continue", "fork", "restart", "fork-restart"].includes(action)) {
      const step = action.endsWith("restart") ? 0 : entry.revision.step + 1;
      nodes.push({
        id: "pending-" + id, parentId: entry.revision.id, step, treeId: entry.tree.id,
        address: `Step ${step}`, action, pending: true, failure: failures.get(id),
        independent: action.endsWith("restart"), rootTitle: undefined, incomingEdit: undefined,
      });
    } else if (workspace && operation.path === workspacePath(workspace.id) + "/trees") {
      const temporaryId = "pending-" + id;
      placements.push({id: temporaryId, x: Number(operation.body.x), y: Number(operation.body.y)});
      nodes.push({
        id: temporaryId, parentId: null, step: 0, treeId: temporaryId,
        address: "Step 0", action: "Create tree", pending: true, failure: failures.get(id),
        independent: false, rootTitle: String(operation.body.prompt), incomingEdit: undefined,
      });
    }
  }
  canvas.update({
    treeId: workspace?.id ?? trees.keys().next().value ?? "",
    nodes, placements,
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
  const progressLabel = selected.step > selected.total_steps
    ? `Step ${selected.step} · Refinement ${selected.step - selected.total_steps}`
    : `Step ${selected.step} of ${selected.total_steps}`;
  el("progress").textContent = `${selected.address ? selected.address + " · " : ""}${progressLabel}`;
  const progress = el("step-progress");
  progress.max = selected.total_steps;
  progress.value = Math.min(selected.step, selected.total_steps);
  progress.hidden = selected.step >= selected.total_steps;
  el("snapshot").hidden = false;
  const provenance = selected.provenance;
  el("generation-details").hidden = false;
  el("build-warning-label").hidden = !showGenerationWarnings("build-warning", selected.warnings);
  el("missing-provenance").hidden = Boolean(provenance);
  el("generation-provenance").hidden = !provenance;
  const generatedAt = provenance?.generated_at;
  const timestamp = /** @type {HTMLTimeElement} */ (el("generated-at"));
  timestamp.textContent = generatedAt ?? "Unavailable";
  if (generatedAt) timestamp.dateTime = generatedAt;
  else timestamp.removeAttribute("datetime");
  el("manager-sha256").textContent = provenance?.manager_sha256 ?? "Unavailable";
  el("engine-sha256").textContent = provenance?.engine_sha256 ?? "Unavailable";
  el("revision-actions").hidden = false;
  el("refine-detail").hidden = !canRefineArea(selected);
  el("used-seed").textContent = selected.settings.seed;
  el("used-resolution").textContent = resolutionLabel(selected.settings.size) || "Model default";
  const openingSteps = selected.settings.opening_steps ?? standardOpeningSteps;
  el("used-opening-pace").textContent = openingSteps === standardOpeningSteps
    ? "Standard · 2 steps" : `Slower · ${openingSteps} steps`;
  const adapters = selected.settings.adapters?.map(adapter => `${adapter.name} × ${adapter.weight}`).join(" · ");
  el("used-setup").textContent = [selected.settings.model, adapters || "No LoRA adapters",
    tree.locked ? "Locked" : "Editable"].join(" · ");
  const parent = tree.revisions.find(revision => revision.id === selected.parent);
  const changes = incomingEdit(selected, parent);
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

function previewPath(path) {
  const url = new URL(path, location.origin);
  if (url.origin !== location.origin || !url.pathname.startsWith(root + "/")) throw new Error("Invalid preview URL.");
  return url.pathname.slice(root.length) + url.search;
}

function previewBlob(path, signal) {
  return previews.get(previewPath(path), signal);
}

function cachedPreviewBlob(path) {
  return path ? previews.peek(previewPath(path)) : undefined;
}

/** @param {"before" | "current"} name */
async function loadImage(name, revision, generation, signal) {
  if (!revision) return;
  try {
    const blob = await previewBlob(imagePath(revision), signal);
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
      let placementUrl = localUrl;
      if (imagePath(revision) !== revision.preview) {
        const checkpoint = await previewBlob(revision.preview, signal).catch(() => null);
        if (generation !== renderGeneration || !checkpoint) return;
        placementUrl = URL.createObjectURL(checkpoint);
        imageUrls.push(placementUrl);
      }
      el("placement-image").src = placementUrl;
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

async function loadLocation({preserveView = false, link = readLink(location.hash), push = false,
  picker = 0, newWorkspace = undefined} = {}) {
  const request = ++navigation;
  const beforeView = viewVersion;
  if (!link) {
    if (!workspace && !trees.size) return;
    workspace = undefined;
    trees.clear();
    comparisonId = "";
    draft = undefined;
    tree = undefined;
    selected = undefined;
    paintWorkspaceTitle();
    beginDraft();
    return;
  }
  if (link.kind === "tree") {
    const value = await api(treePath(link.id));
    if (request !== navigation) return;
    const switching = workspace || !trees.has(value.id);
    if (switching) {
      trees.clear();
      workspace = undefined;
      comparisonId = "";
      paintWorkspaceTitle();
    }
    receiveTree(value);
    if (switching || (viewVersion === beforeView && !preserveView)) openRevision(value.head, false);
    else repaint();
    return;
  }
  const beforeWorkspace = workspaceVersion;
  const mutationVersion = workspaceMutationVersions.get(link.id);
  const value = newWorkspace ?? await api(workspacePath(link.id));
  if (request !== navigation || (picker && !pickerIsOpen(picker))) return;
  const results = await Promise.allSettled(value.trees.map(member => api(treePath(member.id))));
  if (request !== navigation || (picker && !pickerIsOpen(picker))) return;
  // An operation may finish while the target workspace and its trees are loading.
  if (mutationVersion !== workspaceMutationVersions.get(link.id)) {
    return loadLocation({preserveView, link, push, picker});
  }
  const switching = workspace?.id !== value.id;
  if (switching) {
    trees.clear();
    comparisonId = "";
    workspace = value;
    draft = undefined;
    tree = undefined;
    selected = undefined;
  } else if (workspaceVersion === beforeWorkspace) {
    workspace = value;
  } else {
    mergeWorkspace(value);
  }
  if (push) history.pushState(null, "", workspaceLink(value.id));
  paintWorkspaceTitle();
  for (const result of results) {
    if (result.status === "fulfilled") receiveTree(result.value);
  }
  if ((switching || (viewVersion === beforeView && !preserveView)) && trees.size) {
    const savedFocus = sessionStorage.getItem(workspaceFocusKey(value.id));
    openRevision((revisionEntry(link.revision) ?? revisionEntry(savedFocus))?.revision.id ?? selectableTree().head, false);
  } else if (!trees.size && !draft) {
    beginDraft();
  } else {
    repaint();
  }
  writeWorkspaceLink();
  const failure = results.find(result => result.status === "rejected");
  if (failure) throw failure.reason;
}

function pickerIsOpen(version) {
  return version === pickerVersion && el("workspace-picker").matches(":popover-open");
}

/** @returns {HTMLButtonElement[]} */
function visibleWorkspaceButtons() {
  return [...el("workspace-list").querySelectorAll("li:not([hidden]) button")].filter(button =>
    button instanceof HTMLButtonElement);
}

function filterWorkspaceList() {
  const list = el("workspace-list");
  const query = el("workspace-filter").value.trim().toLocaleLowerCase();
  for (const item of list.querySelectorAll("li")) {
    const name = item.querySelector(".workspace-row-name");
    item.hidden = !name.textContent.toLocaleLowerCase().includes(query);
  }
  const buttons = visibleWorkspaceButtons();
  const entryPoint = buttons.find(button => button.getAttribute("aria-current") === "true") ?? buttons[0];
  for (const button of list.querySelectorAll("button")) {
    button.tabIndex = button === entryPoint ? 0 : -1;
  }
  list.scrollTop = 0;
  const message = list.childElementCount ? "No workspaces match your filter." : "No workspaces yet.";
  notice("workspace-status", buttons.length ? "" : message);
}

async function loadWorkspacePicker(version) {
  const request = ++pickerListVersion;
  notice("workspace-status", "Loading workspaces…");
  try {
    const {workspaces} = await api("/workspaces");
    if (request !== pickerListVersion || !pickerIsOpen(version)) return;
    const list = el("workspace-list");
    list.replaceChildren(...workspaces.map(value => {
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "quiet";
      const current = workspace?.id === value.id;
      if (current) button.setAttribute("aria-current", "true");
      const check = document.createElement("span");
      check.className = "workspace-row-check";
      check.setAttribute("aria-hidden", "true");
      if (current) check.textContent = "✓";
      const name = document.createElement("span");
      name.className = "workspace-row-name";
      name.textContent = workspaceName(value);
      const count = document.createElement("span");
      count.textContent = `${value.tree_count} ${value.tree_count === 1 ? "tree" : "trees"}`;
      button.append(check, name, count);
      button.addEventListener("click", () => changeWorkspace(async current => {
        if (workspace?.id === value.id) {
          el("workspace-picker").hidePopover();
        } else if (confirmWorkspaceChange()) {
          await selectWorkspace(value.id, current);
        }
      }));
      item.append(button);
      return item;
    }));
    const filterRow = el("workspace-filter-row");
    filterRow.hidden = workspaces.length <= 7;
    if (filterRow.hidden) el("workspace-filter").value = "";
    filterWorkspaceList();
    if (!filterRow.hidden && document.activeElement === el("close-workspaces")) el("workspace-filter").focus();
  } catch (error) {
    if (request !== pickerListVersion || !pickerIsOpen(version)) return;
    notice("workspace-status");
    notice("workspace-error", error.message);
  }
}

function positionWorkspacePicker() {
  const anchor = el("workspaces").getBoundingClientRect();
  const picker = el("workspace-picker");
  picker.style.setProperty("--workspace-picker-anchor-right", anchor.right + "px");
  picker.style.setProperty("--workspace-picker-top", "calc(" + anchor.bottom + "px + .35rem)");
}

function showWorkspaceForm(form) {
  const creating = form === "create";
  const renaming = form === "rename";
  el("create-workspace-form").hidden = !creating;
  el("rename-workspace-form").hidden = !renaming;
  el("new-workspace-action").setAttribute("aria-expanded", String(creating));
  el("rename-workspace-action").setAttribute("aria-expanded", String(renaming));
  if (creating) el("new-workspace-name").focus();
  if (renaming) {
    el("rename-workspace").value = workspace ? workspaceName(workspace) : "";
    el("rename-workspace").select();
    el("rename-workspace").focus();
  }
}

function openWorkspacePicker() {
  const version = ++pickerVersion;
  notice("workspace-error");
  el("workspace-list").replaceChildren();
  el("workspace-filter-row").hidden = true;
  el("workspace-filter").value = "";
  el("rename-workspace-action").hidden = !workspace;
  el("new-workspace-name").value = "";
  showWorkspaceForm(undefined);
  positionWorkspacePicker();
  void loadWorkspacePicker(version);
}

async function changeWorkspace(change) {
  if (pickerBusy) return;
  const version = pickerVersion;
  pickerBusy = true;
  el("workspace-picker").setAttribute("aria-busy", "true");
  notice("workspace-error");
  try {
    await change(version);
  } catch (error) {
    if (pickerIsOpen(version)) notice("workspace-error", error.message);
  } finally {
    pickerBusy = false;
    el("workspace-picker").removeAttribute("aria-busy");
  }
}

function confirmWorkspaceChange() {
  const dirtyDraft = !draft?.submitted && hasDraftChanges();
  const dirtyRevision = selected && !parentAction() && (hasChanges() || el("noise-enabled").checked);
  return !(dirtyDraft || dirtyRevision) || window.confirm("Discard unsaved edits and switch workspaces?");
}

async function selectWorkspace(id, picker, newWorkspace) {
  if (!pickerIsOpen(picker)) return;
  await loadLocation({link: {kind: "workspace", id}, push: true, picker, newWorkspace});
  if (pickerIsOpen(picker) && workspace?.id === id) el("workspace-picker").hidePopover();
}

async function saveWorkspaceName(path, name) {
  if (!name) throw new Error("Enter a workspace name.");
  if ([...name].length > 80) throw new Error("Use at most 80 characters for a workspace name.");
  const key = path + ":" + name;
  const idempotency_key = workspaceNameRequests.get(key) ?? operationId();
  workspaceNameRequests.set(key, idempotency_key);
  const value = await api(path, {body: {name, idempotency_key}});
  workspaceNameRequests.delete(key);
  return value;
}

async function initialize() {
  const results = await Promise.allSettled([loadOptions(), loadLocation()]);
  const failure = results.find(result => result.status === "rejected");
  if (failure) throw failure.reason;
}

function mergeWorkspace(value, touchedTree) {
  ++workspaceVersion;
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
  const previousNavigation = navigation;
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
    if (navigation !== previousNavigation) throw new Error("The workspace changed. Open the intended workspace and try again.");
    mergeWorkspace(value);
    paintWorkspaceTitle();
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
  const rows = new Map(Array.from(list.querySelectorAll("li"), row => [row.dataset.operation, row]));
  const focused = list.contains(document.activeElement) ? document.activeElement : null;
  const announcements = [];
  const owner = workspace?.id ?? tree?.id ?? "";
  for (const [id, operation] of operations) {
    if (!operationInWorkspace(operation)) continue;
    if (operation.owner && operation.owner !== owner && !trees.has(operation.owner)) continue;
    const previous = rows.get(id);
    rows.delete(id);
    const info = document.createElement("span");
    const active = running.has(id) || queued.has(id);
    const legacy = isLegacyRebuild(operation);
    const stale = operation.context?.stale;
    const canRetry = !active && !stale;
    if (legacy && !active && !failures.has(id)) {
      info.textContent = "An earlier rebuild is pending. Refresh the workspace to see saved results.";
    } else {
      info.textContent = operation.label + (active ? "…" :
        ` · ${failures.get(id) ?? stale ?? "Request can be retried."}`);
    }
    if (previous?.firstElementChild?.textContent === info.textContent &&
        Boolean(previous.querySelector("[data-retry]")) === canRetry) continue;
    announcements.push(info.textContent);
    const row = document.createElement("li");
    row.dataset.operation = id;
    row.append(info);
    if (!active) {
      if (canRetry) {
        const retry = document.createElement("button");
        retry.className = "quiet";
        retry.type = "button";
        retry.dataset.retry = "";
        retry.textContent = legacy ? "Refresh workspace" : "Retry";
        if (!legacy) retry.setAttribute("aria-label", `Retry: ${operation.label}`);
        retry.addEventListener("click", () => safely(() => dispatchOperation(id)));
        row.append(retry);
      }
      const dismiss = document.createElement("button");
      dismiss.className = "quiet";
      dismiss.type = "button";
      dismiss.textContent = "Dismiss";
      dismiss.setAttribute("aria-label", `Dismiss: ${operation.label}`);
      dismiss.addEventListener("click", () => safely(() => {
        forgetOperation(id);
        if (draft?.submitted === id) delete draft.submitted;
        repaint();
      }));
      row.append(dismiss);
    }
    if (previous) previous.replaceWith(row);
    else list.append(row);
  }
  for (const row of rows.values()) row.remove();
  list.hidden = !list.children.length;
  if (announcements.length) el("operation-announcement").textContent = announcements.join(" ");
  if (focused && !focused.isConnected) {
    const next = list.querySelector("button") ?? document.querySelector(".branch-viewport");
    if (next instanceof HTMLElement) next.focus({preventScroll: true});
  }
}

function operationInWorkspace(operation) {
  return !operation.context?.workspace || operation.context.workspace === workspace?.id;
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
    path, body: {...body, idempotency_key: id}, label, owner,
    context: {...context, workspace: workspace?.id}, created: Date.now(),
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
  const operation = operations.get(id);
  if (!operation || running.has(id) || operation.context?.stale) return;
  const context = operation.context ?? {};
  const beforeView = viewVersion;
  const beforeNavigation = navigation;
  const sameView = () => viewVersion === beforeView && navigation === beforeNavigation;
  const camera = canvas.cameraVersion();
  const scope = context.workspace ?? workspace?.id;
  const locationAtStart = readLink(location.hash)?.id;
  const sameScope = () => scope === workspace?.id && locationAtStart === readLink(location.hash)?.id;
  const submittedDraft = draft?.submitted === id || (operation.path === "" && draft);
  running.add(id);
  failures.delete(id);
  repaint();
  try {
    if (isLegacyRebuild(operation)) {
      await loadLocation({preserveView: true});
      if (sameScope() && navigation === beforeNavigation + 1) forgetOperation(id);
      return;
    }
    const value = await api(operation.path, {body: operation.body});
    if (typeof scope === "string") {
      workspaceMutationVersions.set(scope, (workspaceMutationVersions.get(scope) ?? 0) + 1);
    }
    if (!sameScope()) {
      forgetOperation(id);
      return;
    }
    if (value.command_tree) {
      const isPlacement = operation.path.endsWith("/placement");
      mergeWorkspace(value, value.command_tree);
      if (!isPlacement) {
        const treeResult = await api(treePath(value.command_tree));
        if (!sameScope()) { forgetOperation(id); return; }
        const newTree = receiveTree(treeResult);
        if (sameView() && submittedDraft) {
          openRevision(newTree.head);
          if (canvas.cameraVersion() === camera) canvas.reveal(newTree.head);
        }
      }
    } else {
      receiveTree(value);
      const commandRevision = value.command_revision ?? value.head;
      if (sameView() && (submittedDraft ||
          (context.revision === selected?.id && tree?.id === value.id))) openRevision(commandRevision);
    }
    forgetOperation(id);
    if (submittedDraft && draft?.submitted === id) delete draft.submitted;
  } catch (error) {
    failures.set(id, error.message);
    const conflict = error.type === "conflict_error";
    if (sameScope() && context.revision && trees.has(operation.owner) &&
        (conflict || !trees.get(operation.owner).locked)) {
      const value = await api(treePath(operation.owner)).catch(() => null);
      if (sameScope() && value && trees.has(value.id)) {
        receiveTree(value);
        if (conflict && operationIsStale(operation, trees.get(value.id))) {
          operation.context = {...context, stale: error.message};
          saveOperations(sessionStorage, operations);
        }
      }
    }
  } finally {
    running.delete(id);
    repaint();
  }
}

function isLegacyRebuild(operation) {
  return operation.body.rebuild === true && /^\/workspaces\/[^/]+\/trees$/.test(operation.path);
}

function operationIsStale(operation, value) {
  const parent = operation.body.expected_revision;
  const action = operation.path.split("/").at(-1);
  if (!value.revisions.some(revision => revision.id === parent)) return true;
  if (action === "continue") {
    return value.revisions.some(revision => revision.parent === parent &&
      ["advance", "continue"].includes(revision.action));
  }
  return !["fork", "fork-restart"].includes(action) && value.head !== parent;
}

async function newTree() {
  const current = draft;
  if (!current || current.submitted) return;
  const size = readResolution();
  const body = {...current.source, ...setup(), ...(size || current.source ? {size: size || "auto"} : {})};
  current.submitted = "opening";
  updateControls();
  try {
    const value = await ensureWorkspace();
    const placement = canvas.nextPlacement();
    const queued = [...operations.values()].filter(operation =>
      operation.path === workspacePath(value.id) + "/trees" && !isLegacyRebuild(operation));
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
  queued.add(operation);
  const previous = placementsInFlight.get(id)?.completion ?? Promise.resolve();
  const completion = previous.catch(() => {}).then(() => {
    queued.delete(operation);
    // A later requested move will supersede earlier failed requests to the same path.
    for (const [id, pending] of operations) {
      if (pending.path === path && failures.has(id)) forgetOperation(id);
    }
    return dispatchOperation(operation);
  });
  placementsInFlight.set(id, {position: {id, x, y}, completion});
  repaint();
  try {
    await completion;
  } finally {
    if (placementsInFlight.get(id)?.completion === completion) placementsInFlight.delete(id);
    repaint();
  }
}

function revisionCommand(action, values = {}, entry = {tree, revision: selected}) {
  const {tree: target, revision} = entry;
  const path = treePath(target.id) + "/" + action;
  const id = startOperation(path, {expected_revision: revision.id, ...values},
    `${actionNames[action] ?? "Update seed screen"} · ${treeName(target)} · ${stepLabel(revision)}`,
    target.id, {revision: revision.id});
  return dispatchOperation(id);
}

/** @param {string} id @param {"continue" | "fork"} action */
function checkpointCommand(id, action) {
  const entry = revisionEntry(id);
  const capabilities = checkpointActions(entry);
  if (!(action === "continue" ? capabilities.continuation : capabilities.fork)) return;
  const values = id === selected?.id ? nextSettings() : {};
  return revisionCommand(action, values, entry);
}

function beginDraft(entry) {
  ++viewVersion;
  expandInspector(true);
  closeEnlargement();
  const source = entry && {from_tree: entry.tree.id, from_revision: entry.revision.id};
  const settings = entry?.revision.settings ?? {stack: "default", prompt: "", seed: randomSeed()};
  selectResolution(settings.size);
  el("opening-pace").value = String(settings.opening_steps ?? standardOpeningSteps);
  draft = {previous: selected?.id ?? draft?.previous, source,
    initialResolution: resolutionChoice(), initialOpeningPace: el("opening-pace").value,
    initialModel: settings.model || models[0]?.id || "", initialSeed: String(settings.seed)};
  tree = undefined;
  selected = undefined;
  releaseImages();
  writeWorkspaceLink();
  modelSelect(settings.model ?? "");
  stackSelect(settings.stack ?? "default");
  loadPrompt(settings.prompt);
  el("seed").value = String(settings.seed);
  el("noise-enabled").checked = false;
  invalidateNoise();
  el("step-progress").hidden = true;
  el("compare-controls").hidden = true;
  el("compare-prompt").hidden = true;
  el("snapshot").hidden = true;
  el("generation-details").hidden = true;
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
  showGenerationWarnings("proposal-warning");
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

function showGenerationWarnings(id, warnings) {
  const messages = (warnings ?? []).map(warning => warning.message).filter(Boolean);
  notice(id, messages.join(" "));
  return messages.length > 0;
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
    showGenerationWarnings("proposal-warning", result.warnings);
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

function drawRectangle(surface, enabled, canStart = event => true) {
  let drag;
  function position(event) {
    const bounds = surface.getBoundingClientRect();
    return [
      Math.round(Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)) * 100),
      Math.round(Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height)) * 100),
    ];
  }
  surface.addEventListener("pointerdown", event => {
    if (!enabled() || !canStart(event) || event.button !== 0 || drag) return;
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
drawRectangle(el("enlarged-content"), () => !parentAction() && !el("enlarged-outline").hidden,
  event => !event.shiftKey && event.isPrimary);

const imageViewer = createImageViewer(el, {
  close: closeEnlargement,
  move: delta => safely(() => moveEnlargement(delta)),
});

async function decodeEnlargement(source) {
  const image = new Image();
  image.src = source;
  await image.decode();
  return image;
}

function releaseEnlargedPreview() {
  if (enlargedPreviewUrl && enlargedPreviewUrl !== lastDecodedEnlargement?.image.src) {
    URL.revokeObjectURL(enlargedPreviewUrl);
  }
  enlargedPreviewUrl = undefined;
}

function clearDecodedEnlargement() {
  if (lastDecodedEnlargement) URL.revokeObjectURL(lastDecodedEnlargement.image.src);
  lastDecodedEnlargement = undefined;
}

function enlargementGuard() {
  const request = ++enlargementVersion;
  const view = viewVersion;
  return () => request === enlargementVersion && view === viewVersion;
}

async function enlargePlacement() {
  const source = el("placement-image");
  if (!source.getAttribute("src")) return;
  enlargementController?.abort();
  enlargedHistory = undefined;
  paintEnlargementNavigation();
  const isCurrent = enlargementGuard();
  imageViewer.show({title: "Place noise rectangle", alt: source.alt, draw: true});
  releaseEnlargedPreview();
  imageViewer.present(source);
  const decoded = await decodeEnlargement(source.src);
  if (isCurrent()) imageViewer.present(decoded);
}

function checkpointHistory({tree: target, revision}) {
  const byId = new Map();
  const children = new Map();
  for (const item of target.revisions) {
    byId.set(item.id, item);
    if (!item.parent || item.action === "restart" || item.action === "fork-restart") continue;
    const siblings = children.get(item.parent) ?? [];
    siblings.push(item);
    children.set(item.parent, siblings);
  }
  const ancestors = [];
  for (let item = revision; item; item = byId.get(item.parent)) {
    if (item.preview) ancestors.push(item);
    if (item.action === "restart" || item.action === "fork-restart") break;
  }
  const items = ancestors.reverse();
  const index = items.length - 1;
  for (let item = revision; item;) {
    const candidates = children.get(item.id) ?? [];
    item = candidates.find(child => child.action !== "fork") ?? candidates[0];
    if (item?.preview) items.push(item);
  }
  return {items, index, requested: index};
}

function paintEnlargementNavigation() {
  const history = enlargedHistory;
  const prev = el("enlarged-prev");
  const next = el("enlarged-next");
  prev.hidden = next.hidden = !history || history.items.length < 2;
  el("enlarged-detail").hidden = !canRefineArea(history?.items[history.requested]);
  prev.setAttribute("aria-disabled", String(!history || history.requested === 0));
  next.setAttribute("aria-disabled", String(!history || history.requested === history.items.length - 1));
}

async function showEnlargedCheckpoint(history, index, fallback) {
  enlargementController?.abort();
  const controller = new AbortController();
  enlargementController = controller;
  const isCurrent = enlargementGuard();
  const retain = enlargedHistory === history && history.requested === index;
  enlargedHistory = history;
  history.requested = index;
  const revision = history.items[index];
  const label = previewLabel(revision);
  imageViewer.show({title: `${stepLabel(revision)} · ${label}`,
    alt: `${label} at step ${revision.step}`, retain});
  if (!retain) releaseEnlargedPreview();
  paintEnlargementNavigation();

  const path = imagePath(revision);
  if (lastDecodedEnlargement?.path === path) {
    enlargedPreviewUrl = lastDecodedEnlargement.image.src;
    imageViewer.present(lastDecodedEnlargement.image);
    imageViewer.message("");
    enlargementController = undefined;
    return;
  }

  let fullReady = false;
  async function present(blob, full) {
    if (!isCurrent() || fullReady) return;
    const url = URL.createObjectURL(blob);
    try {
      const decoded = await decodeEnlargement(url);
      if (!isCurrent() || fullReady) return;
      releaseEnlargedPreview();
      imageViewer.present(decoded);
      enlargedPreviewUrl = url;
      if (full) {
        clearDecodedEnlargement();
        lastDecodedEnlargement = {path, image: decoded};
        fullReady = true;
        imageViewer.message("");
      }
    } finally {
      if (enlargedPreviewUrl !== url) URL.revokeObjectURL(url);
    }
  }

  const cachedFull = cachedPreviewBlob(path);
  const thumbnail = thumbnailPath(revision);
  if (!retain && fallback instanceof HTMLImageElement && fallback.naturalWidth) {
    imageViewer.present(fallback);
  } else if (!retain && !cachedFull && thumbnail && thumbnail !== path) {
    const still = fallback instanceof Blob ? fallback : cachedPreviewBlob(thumbnail);
    const awaitingThumbnail = still ?? previewBlob(thumbnail, controller.signal);
    void Promise.resolve(awaitingThumbnail).then(blob => present(blob, false)).catch(() => {});
  }
  try {
    await present(cachedFull ?? await previewBlob(path, controller.signal), true);
  } catch (error) {
    if (!isCurrent()) return;
    imageViewer.message(error instanceof Error ? error.message : "Full image could not be loaded.");
  } finally {
    if (enlargementController === controller) enlargementController = undefined;
  }
}

async function previewCheckpoint(id, source) {
  const entry = revisionEntry(id);
  if (!entry?.revision.preview) return;
  const history = checkpointHistory(entry);
  await showEnlargedCheckpoint(history, history.index, source);
}

function moveEnlargement(delta) {
  const history = enlargedHistory;
  if (!history || !el("enlarged").open) return;
  const index = history.requested + delta;
  if (index >= 0 && index < history.items.length) return showEnlargedCheckpoint(history, index);
}

function closeEnlargement() {
  ++enlargementVersion;
  enlargementController?.abort();
  enlargedHistory = undefined;
  imageViewer.reset();
  releaseEnlargedPreview();
  paintEnlargementNavigation();
}

function openNoiseControls(id) {
  if (!checkpointActions(revisionEntry(id)).noise) return;
  if (selected?.id !== id) openRevision(id);
  expandInspector(true);
  el("noise-inspector").setAttribute("open", "");
  if (!el("noise-enabled").checked) {
    el("noise-enabled").checked = true;
    invalidateNoise();
  }
  const button = el("preview-noise");
  button.scrollIntoView({block: "center", inline: "nearest"});
  button.focus({preventScroll: true});
}

function expandInspector(expanded) {
  el("toggle-inspector").setAttribute("aria-expanded", String(expanded));
}
el("toggle-inspector").addEventListener("click", () =>
  expandInspector(el("toggle-inspector").getAttribute("aria-expanded") !== "true"));

el("enlarged-prev").addEventListener("click", () => safely(() => moveEnlargement(-1)));
el("enlarged-next").addEventListener("click", () => safely(() => moveEnlargement(1)));
el("enlarge-before").addEventListener("click", () => safely(() => {
  const pinned = comparisonId === selected?.id ? undefined : revisionEntry(comparisonId);
  return previewCheckpoint(pinned?.revision.id ?? selected?.parent, el("before-image"));
}));
el("enlarge-current").addEventListener("click", () => safely(() => previewCheckpoint(selected?.id, el("current-image"))));
el("refine-detail").addEventListener("click", () => safely(() => refineArea(selected?.id)));
el("enlarged-detail").addEventListener("click", () => safely(() =>
  refineArea(enlargedHistory?.items[enlargedHistory.requested]?.id)));
el("enlarge-placement").addEventListener("click", () => safely(enlargePlacement));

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
for (const id of ["prompt", "seed", "resolution-width", "resolution-height"]) {
  el(id).addEventListener("input", updateControls);
}
el("resolution").addEventListener("change", updateControls);
el("opening-pace").addEventListener("change", updateControls);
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
el("workspace-picker").addEventListener("beforetoggle", event => {
  if (event.newState === "open") openWorkspacePicker();
});
window.addEventListener("resize", () => {
  if (pickerIsOpen(pickerVersion)) positionWorkspacePicker();
});
el("close-workspaces").addEventListener("click", () => el("workspace-picker").hidePopover());
el("workspace-filter").addEventListener("input", filterWorkspaceList);
el("workspace-filter").addEventListener("keydown", event => {
  if (event.key !== "ArrowDown") return;
  const first = visibleWorkspaceButtons()[0];
  if (!first) return;
  event.preventDefault();
  first.focus();
});
el("workspace-picker").addEventListener("keydown", event => {
  const input = el("workspace-filter");
  if (event.key !== "Escape" || !input.value ||
      (document.activeElement !== input && !el("workspace-list").contains(document.activeElement))) return;
  event.preventDefault();
  input.value = "";
  filterWorkspaceList();
  input.focus();
});
el("workspace-list").addEventListener("focusin", event => {
  if (!(event.target instanceof HTMLButtonElement)) return;
  const previous = el("workspace-list").querySelector("button[tabindex='0']");
  if (previous instanceof HTMLButtonElement) previous.tabIndex = -1;
  event.target.tabIndex = 0;
});
el("workspace-list").addEventListener("keydown", event => {
  const buttons = visibleWorkspaceButtons();
  const index = buttons.indexOf(/** @type {HTMLButtonElement} */ (event.target));
  if (index === -1) return;
  let next;
  if (event.key === "ArrowDown") next = Math.min(index + 1, buttons.length - 1);
  if (event.key === "ArrowUp") next = Math.max(index - 1, 0);
  if (event.key === "Home") next = 0;
  if (event.key === "End") next = buttons.length - 1;
  if (next === undefined) return;
  event.preventDefault();
  buttons[next].focus();
});
for (const [id, form] of [["new-workspace-action", "create"], ["rename-workspace-action", "rename"]]) {
  el(id).addEventListener("click", () => {
    const expanded = el(id).getAttribute("aria-expanded") === "true";
    showWorkspaceForm(expanded ? undefined : form);
  });
}
el("create-workspace-form").addEventListener("submit", event => {
  event.preventDefault();
  void changeWorkspace(async version => {
    if (!confirmWorkspaceChange()) return;
    const value = await saveWorkspaceName("/workspaces", el("new-workspace-name").value.trim());
    await selectWorkspace(value.id, version, value);
  });
});
el("rename-workspace-form").addEventListener("submit", event => {
  event.preventDefault();
  void changeWorkspace(async version => {
    const id = workspace?.id;
    if (!id) return;
    const value = await saveWorkspaceName(workspacePath(id) + "/name", el("rename-workspace").value.trim());
    if (workspace?.id === id) {
      workspace.name = value.name;
      ++workspaceVersion;
      paintWorkspaceTitle();
    }
    if (pickerIsOpen(version)) {
      showWorkspaceForm(undefined);
      el("workspace-filter").value = "";
      el("rename-workspace-action").focus();
      await loadWorkspacePicker(version);
    }
  });
});
el("new-tree").addEventListener("click", () => safely(() => beginDraft()));
el("create").addEventListener("click", () => safely(newTree));
el("copy-tree").addEventListener("click", () => safely(() => beginDraft({tree, revision: selected})));
el("cancel-draft").addEventListener("click", () => {
  const current = revisionEntry(draft?.previous)?.revision ?? headRevision(selectableTree());
  if (current) openRevision(current.id);
});
el("save-setup").addEventListener("click", () => safely(() => revisionCommand("edit", setup())));
el("continue").addEventListener("click", () => safely(() => checkpointCommand(selected?.id, "continue")));
el("apply").addEventListener("click", () => safely(() => checkpointCommand(selected?.id, "continue")));
el("fork").addEventListener("click", () => safely(() => checkpointCommand(selected?.id, "fork")));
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
const lastWorkspace = sessionStorage.getItem(lastWorkspaceKey);
if (!readLink(location.hash) && lastWorkspace) {
  history.replaceState(null, "", workspaceLink(lastWorkspace));
}
if (!readLink(location.hash)) beginDraft();
else {
  invalidateNoise();
  repaint();
}
safely(initialize);
