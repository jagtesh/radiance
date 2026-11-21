// @ts-check
import {createEdgeNotes} from "./edge-notes.js";
import {
  boundsOf, CARD_HEIGHT, CARD_WIDTH, COLUMN_PITCH, displayCards, intersects, isForkPoint, layoutNodes, positionTreeBands, subtreeRows,
} from "./canvas-layout.js";

/** @typedef {import("./canvas-layout.js").CanvasNode} CanvasNode */
/** @typedef {import("./canvas-layout.js").Rect} Rect */
/** @typedef {import("./canvas-layout.js").Placement} Placement */
/** @typedef {import("./canvas-layout.js").CanvasCard} CanvasCard */
/** @typedef {{treeId: string, nodes: CanvasNode[], focusedId: string|null, comparisonId: string|null, placements?: Placement[]}} CanvasState */
/** @typedef {{preview?: boolean, detail?: boolean, compare?: boolean, continuation?: boolean, continuationLabel?: string, fork?: boolean, forkLabel?: string, copy?: boolean, noise?: boolean}} NodeActions */
/** @typedef {"preview"|"detail"|"compare"|"continuation"|"fork"|"copy"|"noise"} NodeAction */
/** @typedef {{onFocus: (id: string) => void, onCompare: (id: string) => void, onFork: (id: string) => void, onEnlarge?: (id: string, thumbnail?: Blob) => void, onDetail?: (id: string) => void, onContinue?: (id: string) => void, onCopy?: (id: string) => void, onNoise?: (id: string) => void, actions?: (id: string) => NodeActions, loadThumbnail: (id: string, signal: AbortSignal) => Promise<Blob>, onPlace?: (treeId: string, x: number, y: number) => void}} CanvasOptions */
/** @typedef {{button: HTMLButtonElement, image: HTMLImageElement, move: HTMLButtonElement|null, toggle: HTMLButtonElement|null, controller?: AbortController, url?: string, thumbnail?: Blob, requested?: boolean, nodeId: string, thumbnailKey?: string}} MountedCard */
/** @typedef {{x: number, y: number}} Point */

const minimumZoom = 0.001;
const maximumZoom = 2;
const svgNamespace = "http://www.w3.org/2000/svg";

/** @template {keyof HTMLElementTagNameMap} K @param {K} tag @param {string} [className] */
function element(tag, className = "") {
  const node = document.createElement(tag);
  node.className = className;
  return node;
}

/** @param {string} label @param {() => void} action */
function toolbarButton(label, action) {
  const button = element("button");
  button.type = "button";
  button.textContent = label;
  button.addEventListener("click", action);
  return button;
}

/** @param {Point} a @param {Point} b */
function midpoint(a, b) {
  return {x: (a.x + b.x) / 2, y: (a.y + b.y) / 2};
}

/** @param {Point} a @param {Point} b */
function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/** @param {HTMLElement} host @param {CanvasOptions} options */
export function createBranchCanvas(host, options) {
  const toolbar = element("div", "branch-toolbar");
  toolbar.setAttribute("role", "group");
  toolbar.setAttribute("aria-label", "Canvas controls");
  const viewport = element("div", "branch-viewport");
  viewport.tabIndex = 0;
  viewport.setAttribute("role", "region");
  viewport.setAttribute("aria-label", "Experiment branches");
  viewport.setAttribute("aria-keyshortcuts", "ArrowLeft ArrowRight ArrowUp ArrowDown Home End + - C");
  const world = element("div", "branch-world");
  const edges = document.createElementNS(svgNamespace, "svg");
  edges.classList.add("branch-edges");
  edges.setAttribute("aria-hidden", "true");
  const edgeNotes = createEdgeNotes(viewport);
  const cardsLayer = element("div", "branch-cards");
  world.append(edges, cardsLayer);
  const continuationGhost = toolbarButton("+", invokeGhostContinuation);
  const ghostMark = element("span", "branch-ghost-mark");
  ghostMark.textContent = "+";
  const ghostLabel = element("span", "branch-ghost-label");
  continuationGhost.replaceChildren(ghostMark, ghostLabel);
  continuationGhost.className = "branch-continuation-ghost";
  continuationGhost.tabIndex = -1;
  continuationGhost.hidden = true;
  world.append(continuationGhost);
  const continuationEdge = toolbarButton("+", invokeGhostContinuation);
  continuationEdge.className = "branch-continuation-edge";
  continuationEdge.tabIndex = -1;
  continuationEdge.hidden = true;
  const empty = element("p", "branch-empty");
  empty.textContent = "Create a tree to start an experiment.";
  const actionsTrigger = toolbarButton("Actions", () => {
    if (state.focusedId) openActions(state.focusedId, "explicit");
  });
  actionsTrigger.className = "branch-actions-trigger";
  actionsTrigger.setAttribute("aria-expanded", "false");
  actionsTrigger.hidden = true;
  const actionTray = element("div", "branch-action-tray");
  actionTray.setAttribute("role", "group");
  actionTray.setAttribute("aria-label", "Node actions");
  actionTray.hidden = true;
  /** @type {Record<NodeAction, HTMLButtonElement>} */
  const actionButtons = {
    preview: toolbarButton("Preview", () => invokeAction("preview")),
    detail: toolbarButton("Refine area", () => invokeAction("detail")),
    compare: toolbarButton("Pin for compare", () => invokeAction("compare")),
    continuation: toolbarButton("Continue", () => invokeAction("continuation")),
    fork: toolbarButton("Fork & advance", () => invokeAction("fork")),
    copy: toolbarButton("Copy settings", () => invokeAction("copy")),
    noise: toolbarButton("Add noise…", () => invokeAction("noise")),
  };
  actionButtons.copy.title = "Copy settings into a new tree draft";
  actionTray.append(...Object.values(actionButtons));
  viewport.append(world, empty, actionsTrigger, actionTray, continuationEdge);

  /** @type {CanvasState} */
  let state = {treeId: "", nodes: [], focusedId: null, comparisonId: null};
  let layout = layoutNodes([], "");
  /** @type {Set<string>} */
  let collapsedRows = new Set();
  let display = displayCards(layout.byId, collapsedRows);
  let displayDirty = true;
  let scale = 1;
  let offset = {x: 30, y: 30};
  let fitPending = true;
  let frame = 0;
  let activeLoads = 0;
  let destroyed = false;
  let suppressClick = false;
  let keyboardFocus = false;
  let storedCamera = "";
  let cameraVersion = 0;
  /** @type {{id: string, mode: "hover"|"focus"|"explicit"}|null} */
  let actionAnchor = null;
  let actionTimer = 0;
  let focusTray = false;
  const hoverInput = window.matchMedia("(any-hover: hover)");
  const touchInput = window.matchMedia("(any-pointer: coarse)");
  let usingTouchActions = touchInput.matches;
  /** @type {HTMLButtonElement|null} */
  let outlinedCard = null;
  /** @type {Map<string, MountedCard>} */
  const mounted = new Map();
  /** @type {Map<number, Point>} */
  const pointers = new Map();
  /** @type {{treeId: string, start: Point, origin: Point, position: Point} | null} */
  let moving = null;
  /** @type {Map<string, Rect> | null} */
  let dragBands = null;
  /** @type {Point|null} */
  let dragStart = null;

  const zoomOut = toolbarButton("−", () => zoomAt(scale / 1.25, center()));
  zoomOut.setAttribute("aria-label", "Zoom out");
  const zoomIn = toolbarButton("+", () => zoomAt(scale * 1.25, center()));
  zoomIn.setAttribute("aria-label", "Zoom in");
  const zoomLevel = element("output", "branch-zoom");
  zoomLevel.setAttribute("aria-label", "Canvas zoom");
  const fitTree = toolbarButton("Fit tree", () => {
    const focused = state.focusedId && layout.byId.get(state.focusedId);
    if (focused) {
      cameraVersion++;
      fit(focused.treeId);
    }
  });
  const fitAll = toolbarButton("Fit all", () => {
    cameraVersion++;
    fit();
  });
  const collapseAll = toolbarButton("Collapse all", () => setCollapsedRows(rowIds(), true));
  const expandAll = toolbarButton("Expand all", () => setCollapsedRows(collapsedRows, false));
  toolbar.append(zoomOut, zoomLevel, zoomIn, fitTree, fitAll, collapseAll, expandAll);
  host.replaceChildren(toolbar, viewport);

  const resize = new ResizeObserver(scheduleRender);
  resize.observe(viewport);
  viewport.addEventListener("wheel", wheel, {passive: false});
  viewport.addEventListener("keydown", keydown);
  viewport.addEventListener("pointerdown", pointerDown);
  viewport.addEventListener("pointermove", pointerMove);
  viewport.addEventListener("pointerup", pointerEnd);
  viewport.addEventListener("pointercancel", pointerEnd);
  viewport.addEventListener("lostpointercapture", pointerEnd);
  actionTray.addEventListener("pointerenter", cancelActionDismissal);
  actionTray.addEventListener("pointerleave", dismissHoverActions);
  for (const control of [continuationGhost, continuationEdge]) {
    control.addEventListener("pointerenter", cancelActionDismissal);
    control.addEventListener("pointerleave", event => {
      if (!isActionControl(event.relatedTarget) && event.relatedTarget !== outlinedCard) dismissHoverActions();
    });
  }
  actionTray.addEventListener("focusin", cancelActionDismissal);
  actionTray.addEventListener("focusout", event => {
    if (!isActionControl(event.relatedTarget) && actionAnchor?.mode !== "hover") closeActions();
    else if (!isActionControl(event.relatedTarget)) dismissHoverActions();
  });
  actionsTrigger.addEventListener("keydown", event => {
    if (event.key === "Enter" || event.key === " ") focusTray = true;
  });
  document.addEventListener("pointerdown", dismissOutsideActions);
  viewport.addEventListener("click", event => {
    if (!suppressClick || event.detail === 0) return;
    event.stopPropagation();
    event.preventDefault();
  }, true);

  /** @param {EventTarget|null} target */
  function isActionControl(target) {
    return target instanceof Element &&
      (actionTray.contains(target) || actionsTrigger.contains(target) ||
        continuationGhost.contains(target) || continuationEdge.contains(target));
  }

  /** @param {string} id */
  function capabilities(id) {
    const requested = options.actions?.(id);
    return {
      preview: Boolean(options.onEnlarge && (requested?.preview ?? !requested)),
      detail: Boolean(options.onDetail && requested?.detail),
      compare: requested?.compare ?? !requested,
      continuation: Boolean(options.onContinue && requested?.continuation),
      continuationLabel: requested?.continuationLabel ?? "Continue",
      fork: requested?.fork ?? !requested,
      forkLabel: requested?.forkLabel ?? "Fork & advance",
      copy: Boolean(options.onCopy && requested?.copy),
      noise: Boolean(options.onNoise && requested?.noise),
    };
  }

  /** @param {string} id @param {"hover"|"focus"|"explicit"} mode */
  function openActions(id, mode) {
    if (!Object.values(capabilities(id)).includes(true)) return;
    cancelActionDismissal();
    actionAnchor = {id, mode};
    scheduleRender();
  }

  function cancelActionDismissal() {
    window.clearTimeout(actionTimer);
    actionTimer = 0;
  }

  function dismissHoverActions() {
    if (actionAnchor?.mode !== "hover" || actionTray.contains(document.activeElement)) return;
    cancelActionDismissal();
    actionTimer = window.setTimeout(closeActions, 160);
  }

  function closeActions() {
    cancelActionDismissal();
    if (!actionAnchor) return;
    actionAnchor = null;
    focusTray = false;
    scheduleRender();
  }

  /** @param {PointerEvent} event */
  function dismissOutsideActions(event) {
    if (!actionAnchor || isActionControl(event.target)) return;
    const target = event.target;
    const covering = target instanceof Element ? target.closest(".branch-card") : null;
    if (covering instanceof HTMLElement && covering.dataset.nodeId === actionAnchor.id) return;
    closeActions();
  }

  /** @param {NodeAction} key */
  function invokeAction(key) {
    const id = actionAnchor?.id;
    if (!id || !capabilities(id)[key]) return;
    if (key === "compare") {
      options.onCompare(id);
      return;
    }
    if (actionTray.contains(document.activeElement)) focusActionAnchor(id);
    closeActions();
    if (key === "preview") {
      enlargeCard(id);
    } else {
      const handler = {
        detail: options.onDetail, continuation: options.onContinue, fork: options.onFork,
        copy: options.onCopy, noise: options.onNoise,
      }[key];
      handler?.(id);
    }
  }

  function invokeGhostContinuation() {
    const id = actionAnchor?.id;
    const source = id && actionRect(id);
    if (!id || !source || !capabilities(id).continuation) return;
    const nextRight = source.x + COLUMN_PITCH * scale + source.width;
    if (nextRight > viewport.clientWidth - 8) {
      offset.x -= nextRight - viewport.clientWidth + 8;
      cameraVersion++;
    }
    invokeAction("continuation");
  }

  /** @param {string} id */
  function actionCard(id) {
    const card = display.forNode.get(id);
    return card ? mounted.get(card.id)?.button : undefined;
  }

  /** @param {string} id */
  function focusActionAnchor(id) {
    (actionCard(id) ?? viewport).focus({preventScroll: true});
  }

  /** @param {string|null} id */
  function actionRect(id) {
    const card = id ? display.forNode.get(id) : undefined;
    if (!card || card.collapsed || card.item.node.pending || card.item.node.failure) return null;
    const rect = cardRect(card);
    const width = rect.width * scale;
    const height = rect.height * scale;
    const screen = {x: rect.x * scale + offset.x, y: rect.y * scale + offset.y, width, height};
    return intersects(screen, {x: 0, y: 0, width: viewport.clientWidth, height: viewport.clientHeight}) ? screen : null;
  }

  /** @param {HTMLElement} control @param {number} x @param {number} y */
  function positionActionControl(control, x, y) {
    const left = Math.max(4, Math.min(x, viewport.clientWidth - control.offsetWidth - 4));
    const top = Math.max(4, Math.min(y, viewport.clientHeight - control.offsetHeight - 4));
    control.style.transform = `translate(${left}px, ${top}px)`;
  }

  function renderActions() {
    const id = actionAnchor?.id ?? null;
    const rect = actionRect(id);
    const available = id && rect ? capabilities(id) : null;
    actionTray.hidden = !available || !Object.values(available).includes(true);
    const selection = actionRect(state.focusedId);
    actionsTrigger.hidden = (hoverInput.matches && !usingTouchActions) ||
      !actionTray.hidden || !selection || !state.focusedId ||
      !Object.values(capabilities(state.focusedId)).includes(true);
    actionsTrigger.setAttribute("aria-expanded", String(!actionTray.hidden && actionAnchor?.mode === "explicit"));
    if (selection && !actionsTrigger.hidden) {
      positionActionControl(actionsTrigger, selection.x + selection.width - actionsTrigger.offsetWidth, selection.y + selection.height);
    }
    const nextOutline = id && !actionTray.hidden ? actionCard(id) ?? null : null;
    if (outlinedCard !== nextOutline) {
      outlinedCard?.classList.remove("has-actions");
      outlinedCard = nextOutline;
      outlinedCard?.classList.add("has-actions");
    }
    const source = id && display.forNode.get(id);
    continuationGhost.hidden = !(actionAnchor?.mode === "hover" && available?.continuation && source);
    continuationEdge.hidden = true;
    if (!continuationGhost.hidden && source && available && rect) {
      const {x, y} = cardRect(source);
      continuationGhost.style.transform = `translate(${x + COLUMN_PITCH}px, ${y}px)`;
      continuationGhost.style.setProperty("--branch-continuation-gap", `${COLUMN_PITCH - CARD_WIDTH}px`);
      continuationGhost.setAttribute("aria-label", available.continuationLabel);
      continuationGhost.title = available.continuationLabel;
      ghostLabel.textContent = available.continuationLabel;
      const thumbnail = mounted.get(source.id)?.url;
      continuationGhost.style.setProperty("--source-thumbnail", thumbnail ? `url("${thumbnail}")` : "none");
      if (rect.x + COLUMN_PITCH * scale + rect.width > viewport.clientWidth - 8) {
        continuationEdge.hidden = false;
        continuationEdge.setAttribute("aria-label", available.continuationLabel);
        continuationEdge.title = available.continuationLabel;
        positionActionControl(continuationEdge, rect.x + rect.width - continuationEdge.offsetWidth / 2,
          rect.y + (rect.height - continuationEdge.offsetHeight) / 2);
      }
    }
    if (!rect || !available || actionTray.hidden) return;
    outlinedCard?.style.setProperty("--branch-action-ring", `${Math.max(2, 1.5 / scale)}px`);
    for (const key of /** @type {NodeAction[]} */ (Object.keys(actionButtons))) {
      actionButtons[key].hidden = !available[key];
    }
    const compareLabel = id === state.comparisonId ? "Unpin comparison" : "Pin for compare";
    if (actionButtons.compare.textContent !== compareLabel) actionButtons.compare.textContent = compareLabel;
    if (actionButtons.continuation.textContent !== available.continuationLabel) {
      actionButtons.continuation.textContent = available.continuationLabel;
    }
    if (actionButtons.fork.textContent !== available.forkLabel) actionButtons.fork.textContent = available.forkLabel;
    const bottom = rect.y + rect.height;
    const roomBelow = viewport.clientHeight - bottom - 4;
    const roomAbove = rect.y - 4;
    actionTray.style.maxHeight = "";
    const preferBelow = actionTray.offsetHeight <= roomBelow || roomBelow >= roomAbove;
    const roomVertical = preferBelow ? roomBelow : roomAbove;
    const roomRight = viewport.clientWidth - (rect.x + rect.width) - 4;
    const roomLeft = rect.x - 4;
    if (actionTray.offsetHeight > roomVertical && Math.max(roomRight, roomLeft) >= actionTray.offsetWidth) {
      const x = roomRight >= roomLeft ? rect.x + rect.width : rect.x - actionTray.offsetWidth;
      positionActionControl(actionTray, x, rect.y);
    } else {
      if (roomVertical >= 48) actionTray.style.maxHeight = `${roomVertical}px`;
      const y = preferBelow ? bottom : rect.y - actionTray.offsetHeight;
      positionActionControl(actionTray, rect.x, y);
    }
    if (focusTray) {
      focusTray = false;
      Object.values(actionButtons).find(button => !button.hidden)?.focus({preventScroll: true});
    }
  }

  function center() {
    return {x: viewport.clientWidth / 2, y: viewport.clientHeight / 2};
  }

  /** @param {MouseEvent} event */
  function localPoint(event) {
    const rect = viewport.getBoundingClientRect();
    return {x: event.clientX - rect.left, y: event.clientY - rect.top};
  }

  /** @param {number} next @param {Point} anchor @param {Point} [destination] */
  function zoomAt(next, anchor, destination = anchor) {
    cameraVersion++;
    const applied = Math.max(minimumZoom, Math.min(maximumZoom, next));
    offset = {
      x: destination.x - (anchor.x - offset.x) * applied / scale,
      y: destination.y - (anchor.y - offset.y) * applied / scale,
    };
    scale = applied;
    scheduleRender();
  }

  /** @param {Rect} rect */
  function fitScale(rect) {
    return Math.min(1, (viewport.clientWidth - 42) / rect.width, (viewport.clientHeight - 42) / rect.height);
  }

  /** @param {string} [treeId] */
  function fit(treeId) {
    if (!viewport.clientWidth || !viewport.clientHeight) return;
    updateDisplay();
    const rect = boundsOf(display.cards
      .filter(card => !treeId || card.item.treeId === treeId).map(cardRect));
    if (!rect) return;
    scale = Math.max(minimumZoom, fitScale(rect));
    const point = center();
    offset = {
      x: point.x - (rect.x + rect.width / 2) * scale,
      y: point.y - (rect.y + rect.height / 2) * scale,
    };
    scheduleRender();
  }


  /** @param {string} id */
  function moveTo(id) {
    const item = layout.byId.get(id);
    if (!item) return;
    cameraVersion++;
    const point = center();
    updateDisplay();
    let card = display.forNode.get(id);
    let parentId = item.parentId;
    while (!card && parentId) {
      card = display.forNode.get(parentId);
      parentId = layout.byId.get(parentId)?.parentId ?? null;
    }
    offset = {
      x: point.x - ((card?.x ?? item.x) + CARD_WIDTH / 2) * scale,
      y: point.y - ((card?.first.y ?? item.y) + CARD_HEIGHT / 2) * scale,
    };
    scheduleRender();
  }

  function scheduleRender() {
    if (!frame && !destroyed) frame = requestAnimationFrame(render);
  }

  function rowIds() {
    return new Set([...layout.byId.values()].filter(item => !item.node.pending && !item.node.failure)
      .map(item => item.rowId));
  }

  function collapseKey() {
    return `radiance-experiment-collapsed:${state.treeId}`;
  }

  function restoreCollapse() {
    collapsedRows = new Set();
    if (!state.treeId) return;
    try {
      const saved = JSON.parse(sessionStorage.getItem(collapseKey()) ?? "[]");
      if (Array.isArray(saved)) collapsedRows = new Set(saved.filter(id => typeof id === "string"));
    } catch {
      // An unavailable store leaves the rows expanded.
    }
  }

  /** @param {Iterable<string>} rows @param {boolean} collapse @param {string} [anchorId] */
  function setCollapsedRows(rows, collapse, anchorId) {
    updateDisplay();
    const id = anchorId ?? state.focusedId;
    const anchor = id ? display.forNode.get(id) : undefined;
    const visible = anchor && intersects(cardRect(anchor), {
      x: -offset.x / scale, y: -offset.y / scale,
      width: viewport.clientWidth / scale, height: viewport.clientHeight / scale,
    });
    for (const row of collapse ? rows : subtreeRows(layout.byId, rows)) {
      if (collapse) collapsedRows.add(row);
      else collapsedRows.delete(row);
    }
    displayDirty = true;
    updateDisplay();
    const updated = id ? display.forNode.get(id) : undefined;
    if (anchor && visible && updated) offset.x += (anchor.x - updated.x) * scale;
    cameraVersion++;
    try {
      if (state.treeId) sessionStorage.setItem(collapseKey(), JSON.stringify([...collapsedRows]));
    } catch {
      // Folding remains available without session storage.
    }
    scheduleRender();
  }

  function cameraKey() {
    return `radiance-experiment-camera:${state.treeId}`;
  }

  function restoreCamera() {
    storedCamera = "";
    if (!state.treeId) return false;
    try {
      const raw = sessionStorage.getItem(cameraKey()) ?? "";
      const camera = JSON.parse(raw);
      if (!Number.isFinite(camera.x) || !Number.isFinite(camera.y) ||
          !(camera.scale >= minimumZoom && camera.scale <= maximumZoom)) return false;
      offset = {x: camera.x, y: camera.y};
      scale = camera.scale;
      storedCamera = raw;
      return true;
    } catch {
      return false;
    }
  }

  function storeCamera() {
    if (!state.treeId || !state.nodes.length) return;
    const raw = JSON.stringify({...offset, scale});
    if (storedCamera === raw) return;
    storedCamera = raw;
    try {
      sessionStorage.setItem(cameraKey(), raw);
    } catch {
      // Navigation remains available if session storage is disabled.
    }
  }

  /** @param {CanvasCard} card */
  function cardRect(card) {
    const {y, treeId} = card.item;
    const preview = dragBands?.get(treeId);
    const tree = layout.trees.get(treeId);
    return {
      x: card.x + (preview && tree ? preview.x - tree.x : 0),
      y: y + (preview && tree ? preview.y - tree.y : 0),
      width: CARD_WIDTH, height: CARD_HEIGHT,
    };
  }

  /** @param {MountedCard} card */
  function clearThumbnail(card) {
    card.controller?.abort();
    card.controller = undefined;
    card.requested = false;
    card.thumbnail = undefined;
    if (card.url) URL.revokeObjectURL(card.url);
    card.url = undefined;
    card.image.removeAttribute("src");
  }

  /** @param {MountedCard} card */
  function cleanCard(card) {
    clearThumbnail(card);
    card.button.remove();
    card.move?.remove();
    card.toggle?.remove();
  }

  /** @param {string} id */
  function enlargeCard(id) {
    const card = display.forNode.get(id);
    const entry = card && mounted.get(card.id);
    const node = layout.byId.get(id)?.node;
    const thumbnail = entry?.nodeId === id && entry.thumbnailKey === node?.thumbnailKey
      ? entry.thumbnail : undefined;
    options.onEnlarge?.(id, thumbnail);
  }

  function updateDisplay() {
    if (!displayDirty) return;
    display = displayCards(layout.byId, collapsedRows);
    displayDirty = false;
  }

  function render() {
    frame = 0;
    if (!viewport.clientWidth || !viewport.clientHeight) return;
    if (fitPending && layout.byId.size) {
      fitPending = false;
      fit();
    }
    updateDisplay();
    dragBands = moving && suppressClick ? positionTreeBands(layout.sizes, [
      ...(state.placements ?? []), {id: moving.treeId, ...moving.position},
    ]).trees : null;

    viewport.classList.toggle("is-dragging", suppressClick && pointers.size > 0);
    storeCamera();
    world.style.transform = `translate(${offset.x}px, ${offset.y}px) scale(${scale})`;
    zoomLevel.textContent = `${Math.round(scale * 100)}%`;
    zoomOut.disabled = scale <= minimumZoom;
    zoomIn.disabled = scale >= maximumZoom;
    empty.hidden = layout.byId.size > 0;
    fitTree.disabled = !state.focusedId;
    fitAll.disabled = !layout.byId.size;
    const rows = rowIds();
    collapseAll.disabled = ![...rows].some(id => !collapsedRows.has(id));
    expandAll.disabled = !collapsedRows.size;

    const overscan = 72;
    const visible = {
      x: (-offset.x - overscan) / scale,
      y: (-offset.y - overscan) / scale,
      width: (viewport.clientWidth + 2 * overscan) / scale,
      height: (viewport.clientHeight + 2 * overscan) / scale,
    };
    const seen = new Set();
    const visibleNotes = new Set();
    const edgePaths = document.createDocumentFragment();
    for (const card of display.cards) {
      const rect = cardRect(card);
      if (intersects(rect, visible)) {
        seen.add(card.id);
        renderCard(card, rect);
      }
      if (card.first.parentId) {
        const parent = display.forNode.get(card.first.parentId);
        if (parent && parent !== card) renderEdge(edgePaths, cardRect(parent), rect, visible, card.first.node, visibleNotes);
      }
    }
    for (const [id, entry] of mounted) {
      if (seen.has(id)) continue;
      if (entry.button === document.activeElement || entry.move === document.activeElement ||
          entry.toggle === document.activeElement) {
        viewport.focus({preventScroll: true});
      }
      cleanCard(entry);
      mounted.delete(id);
    }
    edges.replaceChildren(edgePaths);
    edgeNotes.prune(visibleNotes);
    if (keyboardFocus && state.focusedId) {
      const card = display.forNode.get(state.focusedId);
      if (card) mounted.get(card.id)?.button.focus({preventScroll: true});
      keyboardFocus = false;
    }
    renderActions();
    loadVisibleThumbnails();
  }

  /** @param {DocumentFragment} paths @param {Rect} parent @param {Rect} child @param {Rect} visible @param {CanvasNode} node @param {Set<string>} visibleNotes */
  function renderEdge(paths, parent, child, visible, node, visibleNotes) {
    const from = {x: parent.x + parent.width, y: parent.y + 54};
    const to = {x: child.x, y: child.y + 54};
    const edgeBounds = {x: from.x, y: Math.min(from.y, to.y),
      width: Math.max(0, to.x - from.x), height: Math.abs(to.y - from.y)};
    if (!intersects(edgeBounds, visible)) return;
    const bend = (from.x + to.x) / 2;
    const path = document.createElementNS(svgNamespace, "path");
    path.setAttribute("d", `M ${from.x} ${from.y} C ${bend} ${from.y}, ${bend} ${to.y}, ${to.x} ${to.y}`);
    path.setAttribute("vector-effect", "non-scaling-stroke");
    paths.append(path);
    if (node.incomingEdit && scale >= 0.52) {
      const x = bend * scale + offset.x;
      const y = (from.y + to.y) / 2 * scale + offset.y;
      if (x >= 0 && x <= viewport.clientWidth && y >= 0 && y <= viewport.clientHeight) {
        edgeNotes.place(node.id, node.incomingEdit, x, y);
        visibleNotes.add(node.id);
      }
    }
  }

  /** @param {CanvasCard} card @param {Rect} rect */
  function renderCard(card, rect) {
    const {node, children, treeId} = card.item;
    const origin = card.first;
    let entry = mounted.get(card.id);
    const previouslyFocused = entry &&
      (entry.toggle === document.activeElement ? "toggle" :
        entry.button === document.activeElement ? "button" : null);
    if (entry && entry.nodeId !== node.id) {
      cleanCard(entry);
      mounted.delete(card.id);
      entry = undefined;
    }
    if (!entry) {
      const button = element("button", "branch-card");
      button.type = "button";
      button.dataset.nodeId = node.id;
      button.addEventListener("pointerenter", event => {
        if (event.pointerType === "touch" || pointers.size) return;
        usingTouchActions = false;
        if (display.forNode.get(card.id)?.collapsed) {
          scheduleRender();
          return;
        }
        openActions(node.id, "hover");
      });
      button.addEventListener("pointerleave", event => {
        if (actionAnchor?.id === node.id && !isActionControl(event.relatedTarget)) dismissHoverActions();
      });
      button.addEventListener("focus", () => {
        if (button.matches(":focus-visible") && !display.forNode.get(card.id)?.collapsed) openActions(node.id, "focus");
      });
      button.addEventListener("blur", event => {
        if (actionAnchor?.mode === "focus" && actionAnchor.id === node.id && !isActionControl(event.relatedTarget)) closeActions();
      });
      const image = element("img", "branch-thumbnail");
      image.alt = "";
      image.draggable = false;
      const label = element("span", "branch-address");
      const detail = element("span", "branch-card-detail");
      button.append(image, label, detail);
      button.addEventListener("click", event => {
        const current = display.forNode.get(card.id);
        if (!current || event.detail > 1) return;
        const id = current.item.node.id;
        if (current.collapsed) {
          setCollapsedRows([current.first.rowId], false, current.first.node.id);
        } else if (event.shiftKey) {
          if (capabilities(id).compare) options.onCompare(id);
        } else {
          options.onFocus(id);
          if (capabilities(id).preview) enlargeCard(id);
        }
      });
      let move = null;
      if (!origin.parentId && origin.row === 0 && options.onPlace && !origin.node.pending && !origin.node.failure) {
        move = toolbarButton("↕", () => {});
        move.className = "branch-move";
        move.dataset.treeMove = treeId;
        move.setAttribute("aria-label", "Move tree with the arrow keys or drag");
      }
      let toggle = null;
      if (origin.node.id === origin.rowId && !origin.node.pending && !origin.node.failure) {
        toggle = toolbarButton("−", () => {
          setCollapsedRows([origin.rowId], !collapsedRows.has(origin.rowId), origin.node.id);
        });
        toggle.className = "branch-row-toggle";
        toggle.dataset.rowId = origin.rowId;
      }
      entry = {button, image, move, toggle, nodeId: node.id, thumbnailKey: node.thumbnailKey};
      mounted.set(card.id, entry);
      cardsLayer.append(button);
      if (move) cardsLayer.append(move);
      if (toggle) cardsLayer.append(toggle);
      if (previouslyFocused) entry[previouslyFocused]?.focus({preventScroll: true});
    }
    if (entry.thumbnailKey !== node.thumbnailKey) {
      clearThumbnail(entry);
      entry.thumbnailKey = node.thumbnailKey;
    }
    const {button, move, toggle} = entry;
    button.style.transform = `translate(${rect.x}px, ${rect.y}px)`;
    if (move) move.style.transform = `translate(${rect.x + CARD_WIDTH - 30}px, ${rect.y + 7}px)`;
    if (toggle) {
      toggle.style.transform = `translate(${rect.x + 7}px, ${rect.y + 7}px)`;
      toggle.textContent = card.collapsed ? "+" : "−";
      toggle.title = `${card.collapsed ? "Expand" : "Collapse"} subtree ${origin.node.address}`;
      toggle.setAttribute("aria-label", toggle.title);
      toggle.setAttribute("aria-expanded", String(!card.collapsed));
    }
    const unavailable = Boolean(node.pending || node.failure);
    button.disabled = unavailable;
    button.classList.toggle("is-pending", Boolean(node.pending));
    button.classList.toggle("is-failure", Boolean(node.failure));
    const forkPoint = isForkPoint(card.item, layout.byId);
    button.classList.toggle("is-fork", forkPoint);
    button.classList.toggle("is-stack", card.collapsed);
    const selected = state.focusedId ? display.forNode.get(state.focusedId) : undefined;
    const compared = state.comparisonId ? display.forNode.get(state.comparisonId) : undefined;
    button.classList.toggle("is-comparison", card === compared);
    button.setAttribute("aria-current", String(card === selected));
    if (card.collapsed) button.setAttribute("aria-expanded", "false");
    else button.removeAttribute("aria-expanded");
    button.tabIndex = card.collapsed || card === selected || (!state.focusedId && node.id === state.nodes[0]?.id) ? 0 : -1;
    const address = node.address;
    const description = card.collapsed ? `${card.count} ${card.count === 1 ? "step" : "steps"} · Expand subtree` :
      forkPoint ? `${children.length} ${children.length === 1 ? "child" : "children"}` :
      node.action ?? `Step ${node.step}`;
    const rootTitle = !origin.parentId && origin.node.rootTitle;
    const operation = card.operation;
    const operationStatus = operation?.failure ?? (operation?.pending ? "Generating…" : "");
    const layerCount = node.layerCount ? `${node.layerCount} detail ${node.layerCount === 1 ? "layer" : "layers"}` : "";
    const detail = [layerCount, rootTitle, description, operationStatus].filter(Boolean).join(" · ");
    if (button.children[1].textContent !== address) button.children[1].textContent = address;
    if (button.children[2].textContent !== detail) button.children[2].textContent = detail;
    button.title = `${address} · ${detail}`;
    button.setAttribute("aria-label", button.title);
  }

  function loadVisibleThumbnails() {
    if (scale < 0.15) return;
    for (const entry of mounted.values()) {
      if (activeLoads >= 4) return;
      if (entry.requested || entry.button.disabled) continue;
      entry.requested = true;
      activeLoads++;
      const controller = new AbortController();
      entry.controller = controller;
      Promise.resolve().then(() => options.loadThumbnail(entry.nodeId, controller.signal)).then(blob => {
        if (controller.signal.aborted) return;
        if (entry.url) URL.revokeObjectURL(entry.url);
        entry.thumbnail = blob;
        entry.url = URL.createObjectURL(blob);
        entry.image.src = entry.url;
        entry.image.classList.remove("is-missing");
      }).catch(() => {
        if (!controller.signal.aborted) entry.image.classList.add("is-missing");
      }).finally(() => {
        activeLoads--;
        scheduleRender();
      });
    }
  }

  /** @param {WheelEvent} event */
  function wheel(event) {
    if (isActionControl(event.target)) return;
    event.preventDefault();
    const multiplier = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? viewport.clientHeight : 1;
    if (event.shiftKey && !event.ctrlKey) {
      cameraVersion++;
      offset.x -= (event.deltaX || event.deltaY) * multiplier;
      scheduleRender();
    } else {
      zoomAt(scale * Math.exp(-event.deltaY * multiplier * 0.0016), localPoint(event));
    }
  }

  /** @param {KeyboardEvent} event */
  function keydown(event) {
    updateDisplay();
    const target = event.target;
    const focusedId = (target instanceof HTMLElement && target.dataset.nodeId) ||
      state.focusedId || state.nodes[0]?.id;
    const current = focusedId ? layout.byId.get(focusedId) : undefined;
    const arrows = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]};
    const direction = arrows[/** @type {keyof typeof arrows} */ (event.key)];
    if (event.key === "Escape" && actionAnchor) {
      const {id} = actionAnchor;
      const inTray = isActionControl(target);
      closeActions();
      if (inTray) {
        focusActionAnchor(id);
        closeActions();
      }
      event.preventDefault();
      return;
    }
    if (isActionControl(target)) return;
    if (event.key === "Tab" && !event.shiftKey &&
        target instanceof HTMLElement && target.dataset.nodeId &&
        !target.classList.contains("is-stack")) {
      openActions(target.dataset.nodeId, "focus");
      renderActions();
      const firstAction = Object.values(actionButtons).find(button => !button.hidden);
      if (firstAction && !actionTray.hidden && actionAnchor?.id === target.dataset.nodeId) {
        keyboardFocus = false;
        firstAction.focus({preventScroll: true});
        event.preventDefault();
        return;
      }
    }
    if (direction && target instanceof HTMLElement && target.dataset.treeMove) {
      const id = target.dataset.treeMove;
      const tree = state.placements?.find(placement => placement.id === id) ?? layout.trees.get(id);
      if (tree) options.onPlace?.(id, tree.x + 20 * direction[0], tree.y + 20 * direction[1]);
      event.preventDefault();
      return;
    }

    if (event.key === "Enter" && target instanceof HTMLElement && target.classList.contains("is-stack")) return;
    if (event.key === "Enter" && current && capabilities(current.node.id).preview &&
        (target === viewport || target instanceof HTMLElement && target.classList.contains("branch-card"))) {
      enlargeCard(current.node.id);
    } else if (event.key === "+" || event.key === "=") zoomAt(scale * 1.25, center());
    else if (event.key === "-") zoomAt(scale / 1.25, center());
    else if (event.key.toLowerCase() === "c" && current) options.onCompare(current.node.id);
    else if (event.key === "Escape" && moving) {
      moving = null;
      pointers.clear();
      scheduleRender();
    } else if (direction || event.key === "Home" || event.key === "End") {
      let next;
      if (event.key === "Home") next = state.nodes[0]?.id;
      else if (event.key === "End") next = state.nodes.slice().reverse().find(node =>
        !node.pending && !node.failure && display.forNode.has(node.id))?.id;
      else if (current && direction) {
        if (direction[0] < 0) next = current.parentId;
        if (direction[0] > 0) next = current.children.find(id => {
          const node = layout.byId.get(id);
          return node?.row === current.row && !node.node.pending && !node.node.failure;
        }) ?? current.children.find(id => {
          const node = layout.byId.get(id)?.node;
          return !node?.pending && !node?.failure && display.forNode.has(id);
        });
        if (direction[1]) {
          let best = Infinity;
          for (const candidate of layout.byId.values()) {
            if (candidate.node.pending || candidate.node.failure || !display.forNode.has(candidate.node.id)) continue;
            const dy = candidate.y - current.y;
            if (direction[1] * dy <= 0) continue;
            const score = Math.abs(dy) * 2 + Math.abs(candidate.x - current.x);
            if (score >= best) continue;
            best = score;
            next = candidate.node.id;
          }
        }
        if (!next && target === viewport) {
          cameraVersion++;
          offset.x -= 80 * direction[0];
          offset.y -= 80 * direction[1];
          scheduleRender();
        }
      }
      if (next) {
        keyboardFocus = true;
        options.onFocus(next);
        moveTo(next);
      }
    } else return;
    event.preventDefault();
  }

  /** @param {PointerEvent} event */
  function pointerDown(event) {
    if (event.button !== 0 && event.button !== 1) return;
    const target = event.target;
    if (!(target instanceof Element)) return;
    if (event.pointerType === "touch") {
      usingTouchActions = true;
      if (actionAnchor?.mode === "hover") closeActions();
      scheduleRender();
    }
    if (isActionControl(target)) {
      suppressClick = false;
      return;
    }
    const point = localPoint(event);
    if (!pointers.size) {
      suppressClick = false;
      dragStart = point;
      const move = target.closest("[data-tree-move]");
      if (move instanceof HTMLElement && move.dataset.treeMove) {
        const treeId = move.dataset.treeMove;
        const tree = layout.trees.get(treeId);
        if (tree) moving = {treeId, start: point, origin: tree, position: {x: tree.x, y: tree.y}};
      }
    } else {
      moving = null;
    }
    pointers.set(event.pointerId, point);
    target.setPointerCapture(event.pointerId);
  }

  /** @param {PointerEvent} event */
  function pointerMove(event) {
    const previous = pointers.get(event.pointerId);
    if (!previous) return;
    const point = localPoint(event);
    const other = [...pointers].find(([id]) => id !== event.pointerId)?.[1];
    pointers.set(event.pointerId, point);
    if (other) {
      closeActions();
      for (const id of pointers.keys()) viewport.setPointerCapture(id);
      suppressClick = true;
      zoomAt(scale * distance(point, other) / Math.max(1, distance(previous, other)),
        midpoint(previous, other), midpoint(point, other));
    } else if (dragStart && (suppressClick || distance(point, dragStart) > 5)) {
      closeActions();
      viewport.setPointerCapture(event.pointerId);
      const origin = suppressClick ? previous : dragStart;
      suppressClick = true;
      if (moving) {
        moving.position.x = moving.origin.x + (point.x - moving.start.x) / scale;
        const dy = (point.y - moving.start.y) / scale;
        // A horizontal move preserves the stored vertical order, even for displaced trees.
        moving.position.y = dy ? moving.origin.y + dy :
          (state.placements?.find(placement => placement.id === moving.treeId)?.y ?? moving.origin.y);
      } else {
        cameraVersion++;
        offset.x += point.x - origin.x;
        offset.y += point.y - origin.y;
      }
      scheduleRender();
    }
  }

  /** @param {PointerEvent} event */
  function pointerEnd(event) {
    if (event.type === "lostpointercapture" && viewport.hasPointerCapture(event.pointerId)) return;
    if (!pointers.delete(event.pointerId)) return;
    dragStart = pointers.values().next().value ?? null;
    if (moving && !pointers.size) {
      const {treeId, position} = moving;
      if (event.type === "pointerup" && suppressClick && layout.trees.has(treeId)) {
        options.onPlace?.(treeId, position.x, position.y);
      }
      moving = null;
    }
    scheduleRender();
  }

  return {
    /** @param {CanvasState} next */
    update(next) {
      const newWorkspace = state.treeId !== next.treeId;
      if (newWorkspace) {
        moving = null;
        dragBands = null;
        closeActions();
        storeCamera();
        for (const entry of mounted.values()) cleanCard(entry);
        mounted.clear();
      }
      state = {...next};
      if (newWorkspace) {
        restoreCollapse();
        fitPending = !restoreCamera();
      }
      layout = layoutNodes(next.nodes, next.treeId, next.placements);
      displayDirty = true;
      scheduleRender();
    },
    fit,
    clearThumbnails() {
      for (const entry of mounted.values()) clearThumbnail(entry);
    },
    refreshActions: scheduleRender,
    cameraVersion: () => cameraVersion,
    /** @param {string} id */
    reveal: id => moveTo(id),
    nextPlacement: () => ({...layout.nextPlacement}),
    destroy() {
      storeCamera();
      destroyed = true;
      cancelAnimationFrame(frame);
      resize.disconnect();
      edgeNotes.destroy();
      cancelActionDismissal();
      document.removeEventListener("pointerdown", dismissOutsideActions);
      for (const entry of mounted.values()) cleanCard(entry);
      mounted.clear();
      host.replaceChildren();
    },
  };
}
