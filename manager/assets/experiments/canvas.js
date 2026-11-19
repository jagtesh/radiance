// @ts-check
import {
  boundsOf, CARD_HEIGHT, CARD_WIDTH, COLLAPSE_ZOOM, displayCards, intersects, layoutNodes,
} from "./canvas-layout.js";

/** @typedef {import("./canvas-layout.js").CanvasNode} CanvasNode */
/** @typedef {import("./canvas-layout.js").Rect} Rect */
/** @typedef {import("./canvas-layout.js").Placement} Placement */
/** @typedef {import("./canvas-layout.js").CanvasCard} CanvasCard */
/** @typedef {{treeId: string, nodes: CanvasNode[], focusedId: string|null, comparisonId: string|null, placements?: Placement[]}} CanvasState */
/** @typedef {{onFocus: (id: string) => void, onCompare: (id: string) => void, onFork: (id: string) => void, loadThumbnail: (id: string, signal: AbortSignal) => Promise<Blob>, onPlace?: (treeId: string, x: number, y: number) => void}} CanvasOptions */
/** @typedef {{button: HTMLButtonElement, image: HTMLImageElement, move: HTMLButtonElement|null, controller?: AbortController, url?: string, requested?: boolean, nodeId: string}} MountedCard */
/** @typedef {{x: number, y: number}} Point */

const minimumZoom = 0.015;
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
  const cardsLayer = element("div", "branch-cards");
  world.append(edges, cardsLayer);
  const empty = element("p", "branch-empty");
  empty.textContent = "Create a tree to start an experiment.";
  viewport.append(world, empty);

  /** @type {CanvasState} */
  let state = {treeId: "", nodes: [], focusedId: null, comparisonId: null};
  let layout = layoutNodes([], "");
  let display = displayCards(layout.byId, false, new Set());
  let displayDirty = true;
  let collapsed = false;
  let scale = 1;
  let offset = {x: 30, y: 30};
  let fitPending = true;
  let frame = 0;
  let activeLoads = 0;
  let destroyed = false;
  let suppressClick = false;
  let keyboardFocus = false;
  /** @type {Map<string, MountedCard>} */
  const mounted = new Map();
  /** @type {Map<number, Point>} */
  const pointers = new Map();
  /** @type {{treeId: string, start: Point, delta: Point} | null} */
  let moving = null;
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
    if (focused) fitRect(layout.trees.get(focused.treeId) ?? null);
  });
  const fitAll = toolbarButton("Fit all", fit);
  const compare = toolbarButton("Compare", () => {
    if (state.focusedId) options.onCompare(state.focusedId);
  });
  const fork = toolbarButton("Fork", () => {
    if (state.focusedId) options.onFork(state.focusedId);
  });
  toolbar.append(zoomOut, zoomLevel, zoomIn, fitTree, fitAll, compare, fork);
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
  viewport.addEventListener("click", event => {
    if (!suppressClick || event.detail === 0) return;
    event.stopPropagation();
    event.preventDefault();
  }, true);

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
    const applied = Math.max(minimumZoom, Math.min(maximumZoom, next));
    offset = {
      x: destination.x - (anchor.x - offset.x) * applied / scale,
      y: destination.y - (anchor.y - offset.y) * applied / scale,
    };
    scale = applied;
    scheduleRender();
  }

  /** @param {Rect|null} rect */
  function fitRect(rect) {
    if (!rect || !viewport.clientWidth || !viewport.clientHeight) return;
    scale = Math.max(minimumZoom, Math.min(1,
      (viewport.clientWidth - 42) / rect.width, (viewport.clientHeight - 42) / rect.height));
    const point = center();
    offset = {
      x: point.x - (rect.x + rect.width / 2) * scale,
      y: point.y - (rect.y + rect.height / 2) * scale,
    };
    scheduleRender();
  }

  function fit() {
    fitRect(boundsOf(layout.trees.values()));
  }

  /** @param {string} id @param {boolean} [reveal] */
  function moveTo(id, reveal = false) {
    const item = layout.byId.get(id);
    if (!item) return;
    const point = center();
    if (reveal) scale = Math.max(scale, COLLAPSE_ZOOM + 0.06);
    offset = {
      x: point.x - (item.x + CARD_WIDTH / 2) * scale,
      y: point.y - (item.y + CARD_HEIGHT / 2) * scale,
    };
    scheduleRender();
  }

  function scheduleRender() {
    if (!frame && !destroyed) frame = requestAnimationFrame(render);
  }

  /** @param {CanvasCard} card */
  function cardRect(card) {
    const {x, y, treeId} = card.item;
    const delta = moving?.treeId === treeId ? moving.delta : {x: 0, y: 0};
    return {x: x + delta.x, y: y + delta.y, width: CARD_WIDTH, height: CARD_HEIGHT};
  }

  /** @param {MountedCard} card */
  function cleanCard(card) {
    card.controller?.abort();
    if (card.url) URL.revokeObjectURL(card.url);
    card.button.remove();
    card.move?.remove();
  }

  function render() {
    frame = 0;
    if (!viewport.clientWidth || !viewport.clientHeight) return;
    if (fitPending && layout.byId.size) {
      fitPending = false;
      fit();
    }
    const nextCollapsed = scale < COLLAPSE_ZOOM;
    if (displayDirty || collapsed !== nextCollapsed) {
      const pinned = new Set();
      if (state.focusedId) pinned.add(state.focusedId);
      if (state.comparisonId) pinned.add(state.comparisonId);
      display = displayCards(layout.byId, nextCollapsed, pinned);
      displayDirty = false;
      collapsed = nextCollapsed;
    }

    viewport.classList.toggle("is-dragging", suppressClick && pointers.size > 0);
    world.style.transform = `translate(${offset.x}px, ${offset.y}px) scale(${scale})`;
    zoomLevel.textContent = `${Math.round(scale * 100)}%`;
    zoomOut.disabled = scale <= minimumZoom;
    zoomIn.disabled = scale >= maximumZoom;
    empty.hidden = layout.byId.size > 0;
    fitTree.disabled = !state.focusedId;
    fitAll.disabled = !layout.byId.size;
    compare.disabled = !state.focusedId;
    fork.disabled = !state.focusedId;

    const overscan = 72;
    const visible = {
      x: (-offset.x - overscan) / scale,
      y: (-offset.y - overscan) / scale,
      width: (viewport.clientWidth + 2 * overscan) / scale,
      height: (viewport.clientHeight + 2 * overscan) / scale,
    };
    const seen = new Set();
    const edgePaths = document.createDocumentFragment();
    for (const card of display.cards) {
      const rect = cardRect(card);
      if (intersects(rect, visible)) {
        seen.add(card.id);
        renderCard(card, rect);
      }
      if (card.first.parentId) {
        const parent = display.forNode.get(card.first.parentId);
        if (parent && parent !== card) renderEdge(edgePaths, cardRect(parent), rect, visible);
      }
    }
    for (const [id, entry] of mounted) {
      if (seen.has(id)) continue;
      if (entry.button === document.activeElement || entry.move === document.activeElement) {
        viewport.focus({preventScroll: true});
      }
      cleanCard(entry);
      mounted.delete(id);
    }
    edges.replaceChildren(edgePaths);
    if (keyboardFocus && state.focusedId) {
      mounted.get(state.focusedId)?.button.focus({preventScroll: true});
      keyboardFocus = false;
    }
    loadVisibleThumbnails();
  }

  /** @param {DocumentFragment} paths @param {Rect} parent @param {Rect} child @param {Rect} visible */
  function renderEdge(paths, parent, child, visible) {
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
  }

  /** @param {CanvasCard} card @param {Rect} rect */
  function renderCard(card, rect) {
    const {node, children, treeId} = card.item;
    let entry = mounted.get(card.id);
    if (entry && entry.nodeId !== node.id) {
      cleanCard(entry);
      mounted.delete(card.id);
      entry = undefined;
    }
    if (!entry) {
      const button = element("button", "branch-card");
      button.type = "button";
      const image = element("img", "branch-thumbnail");
      image.alt = "";
      image.draggable = false;
      const label = element("span", "branch-address");
      const detail = element("span", "branch-card-detail");
      button.append(image, label, detail);
      button.addEventListener("click", event => {
        const current = display.forNode.get(card.id);
        if (!current) return;
        if (current.count > 1) {
          moveTo(current.item.node.id, true);
        } else if (event.shiftKey) {
          options.onCompare(current.item.node.id);
        } else {
          options.onFocus(current.item.node.id);
        }
      });
      let move = null;
      if (!card.item.parentId && card.item.row === 0 && options.onPlace) {
        move = toolbarButton("↕", () => {});
        move.className = "branch-move";
        move.dataset.treeMove = treeId;
        move.setAttribute("aria-label", "Move tree with the arrow keys or drag");
      }
      entry = {button, image, move, nodeId: node.id};
      mounted.set(card.id, entry);
      cardsLayer.append(button);
      if (move) cardsLayer.append(move);
    }
    const {button, move} = entry;
    button.style.transform = `translate(${rect.x}px, ${rect.y}px)`;
    if (move) move.style.transform = `translate(${rect.x + CARD_WIDTH - 30}px, ${rect.y + 7}px)`;
    button.classList.toggle("is-fork", children.length > 1);
    button.classList.toggle("is-range", card.count > 1);
    button.classList.toggle("is-comparison", node.id === state.comparisonId);
    button.setAttribute("aria-current", node.id === state.focusedId ? "true" : "false");
    button.tabIndex = (node.id === state.focusedId || (!state.focusedId && node.id === state.nodes[0]?.id)) ? 0 : -1;
    const address = card.count > 1 ? `Steps ${card.first.node.step}–${node.step}` : node.address;
    const detail = card.count > 1 ? `${card.count} steps · Zoom in` :
      children.length > 1 ? `${children.length} children` :
      node.action ?? `Step ${node.step}`;
    if (button.children[1].textContent !== address) button.children[1].textContent = address;
    if (button.children[2].textContent !== detail) button.children[2].textContent = detail;
    button.title = `${address} · ${detail}`;
    button.setAttribute("aria-label", button.title);
  }

  function loadVisibleThumbnails() {
    if (scale < 0.15) return;
    for (const entry of mounted.values()) {
      if (activeLoads >= 4) return;
      if (entry.requested) continue;
      entry.requested = true;
      activeLoads++;
      const controller = new AbortController();
      entry.controller = controller;
      Promise.resolve().then(() => options.loadThumbnail(entry.nodeId, controller.signal)).then(blob => {
        if (controller.signal.aborted) return;
        entry.url = URL.createObjectURL(blob);
        entry.image.src = entry.url;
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
    event.preventDefault();
    const multiplier = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? viewport.clientHeight : 1;
    if (event.shiftKey && !event.ctrlKey) {
      offset.x -= (event.deltaX || event.deltaY) * multiplier;
      scheduleRender();
    } else {
      zoomAt(scale * Math.exp(-event.deltaY * multiplier * 0.0016), localPoint(event));
    }
  }

  /** @param {KeyboardEvent} event */
  function keydown(event) {
    const focusedId = state.focusedId ?? state.nodes[0]?.id;
    const current = focusedId ? layout.byId.get(focusedId) : undefined;
    const target = event.target;
    const arrows = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]};
    const direction = arrows[/** @type {keyof typeof arrows} */ (event.key)];
    if (direction && target instanceof HTMLElement && target.dataset.treeMove) {
      const id = target.dataset.treeMove;
      const tree = layout.trees.get(id);
      if (tree) options.onPlace?.(id, tree.x + 20 * direction[0], tree.y + 20 * direction[1]);
      event.preventDefault();
      return;
    }

    if (event.key === "+" || event.key === "=") zoomAt(scale * 1.25, center());
    else if (event.key === "-") zoomAt(scale / 1.25, center());
    else if (event.key.toLowerCase() === "c" && current) options.onCompare(current.node.id);
    else if (event.key === "Escape" && moving) {
      moving = null;
      pointers.clear();
      scheduleRender();
    } else if (direction || event.key === "Home" || event.key === "End") {
      let next;
      if (event.key === "Home") next = state.nodes[0]?.id;
      else if (event.key === "End") next = state.nodes.at(-1)?.id;
      else if (current && direction) {
        if (direction[0] < 0) next = current.parentId;
        if (direction[0] > 0) next = current.children[0];
        if (direction[1]) {
          let best = Infinity;
          for (const candidate of layout.byId.values()) {
            const dy = candidate.y - current.y;
            if (direction[1] * dy <= 0) continue;
            const score = Math.abs(dy) * 2 + Math.abs(candidate.x - current.x);
            if (score >= best) continue;
            best = score;
            next = candidate.node.id;
          }
        }
        if (!next && target === viewport) {
          offset.x -= 80 * direction[0];
          offset.y -= 80 * direction[1];
          scheduleRender();
        }
      }
      if (next) {
        keyboardFocus = true;
        moveTo(next);
        options.onFocus(next);
      }
    } else return;
    event.preventDefault();
  }

  /** @param {PointerEvent} event */
  function pointerDown(event) {
    if (event.button !== 0 && event.button !== 1) return;
    const target = event.target;
    if (!(target instanceof Element)) return;
    const point = localPoint(event);
    if (!pointers.size) {
      suppressClick = false;
      dragStart = point;
      const move = target.closest("[data-tree-move]");
      if (move instanceof HTMLElement && move.dataset.treeMove) {
        moving = {treeId: move.dataset.treeMove, start: point, delta: {x: 0, y: 0}};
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
      for (const id of pointers.keys()) viewport.setPointerCapture(id);
      suppressClick = true;
      zoomAt(scale * distance(point, other) / Math.max(1, distance(previous, other)),
        midpoint(previous, other), midpoint(point, other));
    } else if (dragStart && (suppressClick || distance(point, dragStart) > 5)) {
      viewport.setPointerCapture(event.pointerId);
      const origin = suppressClick ? previous : dragStart;
      suppressClick = true;
      if (moving) {
        moving.delta.x = (point.x - moving.start.x) / scale;
        moving.delta.y = (point.y - moving.start.y) / scale;
      } else {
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
      const {treeId, delta} = moving;
      const tree = layout.trees.get(treeId);
      if (event.type === "pointerup" && suppressClick && tree) {
        options.onPlace?.(treeId, tree.x + delta.x, tree.y + delta.y);
      }
      moving = null;
    }
    scheduleRender();
  }

  return {
    /** @param {CanvasState} next */
    update(next) {
      const newWorkspace = state.treeId !== next.treeId;
      const previousFocus = state.focusedId;
      if (newWorkspace) {
        for (const entry of mounted.values()) cleanCard(entry);
        mounted.clear();
        fitPending = true;
      }
      state = next;
      layout = layoutNodes(next.nodes, next.treeId, next.placements);
      displayDirty = true;
      const focused = next.focusedId ? layout.byId.get(next.focusedId) : undefined;
      if (focused && previousFocus !== next.focusedId && !fitPending) {
        const visible = {
          x: -offset.x / scale, y: -offset.y / scale,
          width: viewport.clientWidth / scale, height: viewport.clientHeight / scale,
        };
        if (!intersects({...focused, width: CARD_WIDTH, height: CARD_HEIGHT}, visible)) moveTo(focused.node.id);
      }
      scheduleRender();
    },
    fit,
    nextPlacement: () => ({...layout.nextPlacement}),
    destroy() {
      destroyed = true;
      cancelAnimationFrame(frame);
      resize.disconnect();
      for (const entry of mounted.values()) cleanCard(entry);
      mounted.clear();
      host.replaceChildren();
    },
  };
}
