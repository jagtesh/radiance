import {operationId} from "./workspace.js";

const MAX_STEP = 12;
const MASK_COLOR = "#60ccff";

/** @typedef {{x:number, y:number}} Point */
/** @typedef {Point & {width:number,height:number,mask_b64?:string}} Selection */
/** @typedef {{id:string,step:number,selection:Selection,context:string,canvas:string,patch?:string,denoiser_evaluations?:number}} Preview */
/** @typedef {Preview & {name?:string,visible:boolean,stale?:boolean}} Layer */
/** @typedef {{version:number,baseline:string,canvas?:string,thumbnail?:string,layers:Layer[],preview?:Preview}} State */
/** @typedef {{path:string,label:string,id:string}} Checkpoint */
/** @typedef {{request:(path:string, options?:{body?:unknown,blob?:boolean,signal?:AbortSignal})=>Promise<any>,
 *   image:(path:string,signal:AbortSignal)=>Promise<Blob>,
 *   changed:(checkpoint:Checkpoint,state:State)=>void}} Options */

/** @param {Options} options */
export function createDetailEditor(options) {
  /** @template {keyof HTMLElementTagNameMap} T @param {string} name @param {T} tag */
  const get = (name, tag) => /** @type {HTMLElementTagNameMap[T]} */ (document.querySelector(tag + "#detail-" + name));
  const dialog = get("editor", "dialog");
  const viewport = get("viewport", "div");
  const cursor = get("cursor", "div");
  const plane = get("image-plane", "div");
  const source = get("before", "img");
  const result = get("result", "div");
  const image = get("image", "img");
  const patch = get("patch", "img");
  const overlay = get("mask", "canvas");
  const mask = document.createElement("canvas");
  const strokeMask = document.createElement("canvas");
  const maskCtx = mask.getContext("2d", {willReadFrequently: true});
  const overlayCtx = overlay.getContext("2d");
  const strokeCtx = strokeMask.getContext("2d");
  const tools = [...dialog.querySelectorAll("button[data-detail-tool]")];
  const slider = get("steps", "input");
  const apply = get("apply", "button");
  const layers = get("layers", "ul");
  const size = get("size", "input");
  const feather = get("feather", "input");
  const compare = get("compare", "select");
  const holdCompare = get("hold-compare", "button");
  const wipe = get("wipe", "input");
  const showMask = get("show-mask", "input");
  const status = get("status", "p");
  const error = get("error", "p");
  /** @type {Checkpoint} */
  let checkpoint;
  /** @type {State} */
  let state;
  /** @type {AbortController} */
  let controller;
  /** @type {Layer} */
  let editing;
  /** @type {Selection} */
  let selection;
  /** @type {(Selection|undefined)[]} */
  let undoSelections = [];
  /** @type {Map<number, Preview>} */
  let previews = new Map();
  /** @type {Map<string, Promise<string>>} */
  const images = new Map();
  const pendingOperations = new Map();
  let shown = 0;
  let target = 0;
  let draftVersion = 0;
  let displayVersion = 0;
  let loading = false;
  let mutating = false;
  let layerAction = false;
  let dragSlider = false;
  let holdingCompare = false;
  let liveSamples = [];
  let tool = "brush";
  let scale = 1;
  let fitScale = 1;
  let offset = {x:0, y:0};
  /** @type {Map<number, Point>} */
  const pointers = new Map();
  /** @type {{id:number,tool:string,points:Point[],left:number,top:number,right:number,bottom:number,size:number,feather:number,outline:number}} */
  let stroke;
  // Distance and center are kept in viewport pixels while the mask uses source pixels.
  /** @type {{center:Point,distance:number}} */
  let pinch;
  let pan = false;
  /** @type {{pointer:number, source:HTMLElement, destination:HTMLElement}|undefined} */
  let draggingLayer;

  const active = session => controller === session && !session.signal.aborted;
  const stable = () => Boolean(state && !mutating && !layerAction);
  const p95 = () => [...liveSamples].sort((a, b) => a - b)[Math.ceil(liveSamples.length * .95) - 1];
  const live = () => liveSamples.length >= 5 && p95() < 1000;
  const showError = failure => { error.textContent = failure.message; };

  function controls() {
    const busy = !stable();
    slider.disabled = busy || !selection;
    get("clear", "button").disabled = busy || !selection;
    get("undo", "button").disabled = busy || !undoSelections.length;
    get("more-steps", "button").hidden = !selection || shown === 0 || shown !== target || shown !== Number(slider.max);
    get("more-steps", "button").disabled = busy || loading;
    get("export", "button").disabled = busy;
    holdCompare.disabled = !state;
    get("close", "button").disabled = mutating;
    apply.disabled = busy || loading || !selection || target === 0 || target !== shown || !previews.has(target);
    apply.textContent = editing ? "Update layer" : "Apply layer";
    get("cancel-edit", "button").hidden = !editing;
    get("cancel-edit", "button").disabled = busy;
    get("selection-heading", "h3").textContent = editing ? "Edit selection" : "Selection";
    get("steps-value", "output").value = "+" + target;
    get("size-value", "output").value = size.value + " px";
    get("feather-value", "output").value = feather.value + " px";
    get("scrub-mode", "p").textContent = live()
      ? "Live preview · " + Math.round(p95()) + " ms p95"
      : "Cached previews scrub instantly. Unseen previews render on release.";
    for (const control of /** @type {NodeListOf<HTMLInputElement|HTMLButtonElement>} */ (layers.querySelectorAll("button,input"))) {
      control.disabled = busy || control.hasAttribute("data-boundary");
    }
  }

  function arrange() {
    plane.style.transform = `translate(${offset.x}px, ${offset.y}px) scale(${scale})`;
  }

  function fit() {
    if (!state || !mask.width || !source.naturalWidth) return;
    fitScale = Math.min(viewport.clientWidth / mask.width, viewport.clientHeight / mask.height);
    if (!fitScale) return;
    scale = fitScale;
    offset = {x:(viewport.clientWidth - scale * mask.width) / 2,
      y:(viewport.clientHeight - scale * mask.height) / 2};
    arrange();
  }

  function zoom(next, pivot) {
    if (!state || !fitScale) return;
    const adjusted = Math.max(fitScale, Math.min(Math.max(4, fitScale * 8), next));
    const ratio = adjusted / scale;
    offset = {x:pivot.x - (pivot.x - offset.x) * ratio, y:pivot.y - (pivot.y - offset.y) * ratio};
    scale = adjusted;
    arrange();
  }

  function point(event) {
    const bounds = viewport.getBoundingClientRect();
    return {x:event.clientX - bounds.left - viewport.clientLeft,
      y:event.clientY - bounds.top - viewport.clientTop};
  }

  function imagePoint({x, y}) {
    return {x:(x - offset.x) / scale, y:(y - offset.y) / scale};
  }

  function inside({x, y}) {
    return x >= 0 && y >= 0 && x < mask.width && y < mask.height;
  }

  function drawCursor(event) {
    const position = point(event);
    cursor.hidden = event.pointerType !== "mouse" || !stable() || pan ||
      (tool !== "brush" && tool !== "erase") || !inside(imagePoint(position));
    if (cursor.hidden) return;
    cursor.style.left = position.x + "px";
    cursor.style.top = position.y + "px";
    cursor.style.width = cursor.style.height = Number(size.value) * scale + "px";
  }

  async function localImage(path, session) {
    if (!images.has(path)) {
      const task = (async () => {
        const blob = await options.image(path, session.signal);
        if (!active(session)) throw new DOMException("Closed", "AbortError");
        const url = URL.createObjectURL(blob);
        const decoded = new Image();
        try {
          decoded.src = url;
          await decoded.decode();
          if (!active(session)) throw new DOMException("Closed", "AbortError");
          return url;
        } catch (failure) {
          URL.revokeObjectURL(url);
          throw failure;
        }
      })();
      images.set(path, task);
      task.catch(() => { if (images.get(path) === task) images.delete(path); });
    }
    return images.get(path);
  }

  function comparison() {
    result.hidden = holdingCompare || compare.value === "before";
    source.hidden = !holdingCompare && compare.value === "after";
    result.style.clipPath = compare.value === "wipe" ? `inset(0 0 0 ${wipe.value}%)` : "";
    wipe.hidden = compare.value !== "wipe";
    overlay.hidden = holdingCompare || (!showMask.checked && !stroke) || compare.value !== "after";
    holdCompare.setAttribute("aria-pressed", String(holdingCompare));
  }

  function holdSource(pressed) {
    holdingCompare = pressed;
    comparison();
  }

  holdCompare.addEventListener("pointerdown", event => {
    if (event.button !== 0) return;
    holdCompare.setPointerCapture(event.pointerId);
    holdSource(true);
  });
  for (const end of ["pointerup", "pointercancel", "lostpointercapture", "blur"]) {
    holdCompare.addEventListener(end, () => holdSource(false));
  }
  holdCompare.addEventListener("keydown", event => {
    if (event.key !== " " && event.key !== "Enter") return;
    event.preventDefault();
    holdSource(true);
  });
  holdCompare.addEventListener("keyup", event => {
    if (event.key !== " " && event.key !== "Enter") return;
    event.preventDefault();
    holdSource(false);
  });
  window.addEventListener("blur", () => holdSource(false));

  async function display(paths, session, bounds = undefined) {
    const version = ++displayVersion;
    const [beforeUrl, afterUrl, patchUrl] = await Promise.all(paths.map(path => localImage(path, session)));
    if (!active(session) || version !== displayVersion) return false;
    source.src = beforeUrl;
    image.src = afterUrl;
    patch.hidden = !patchUrl;
    if (patchUrl) {
      patch.src = patchUrl;
      patch.style.left = bounds.x + "px";
      patch.style.top = bounds.y + "px";
      patch.style.width = bounds.width + "px";
      patch.style.height = bounds.height + "px";
    } else {
      patch.removeAttribute("src");
    }
    comparison();
    return true;
  }

  const canvasPath = () => state.canvas ?? state.baseline;
  const baselinePath = () => editing?.context ?? canvasPath();
  const baseComparisonPath = () => selection || editing ? baselinePath() : state.baseline;

  function pruneImages(paths) {
    const retained = new Set([...paths, ...state.layers.map(layer => layer.patch)]);
    for (const [path, task] of images) {
      if (retained.has(path)) continue;
      images.delete(path);
      task.then(url => URL.revokeObjectURL(url), () => {});
    }
  }

  function paintMask(bounds = undefined) {
    comparison();
    const {x, y, width, height} = bounds ?? {x:0, y:0, width:overlay.width, height:overlay.height};
    if (width <= 0 || height <= 0) return;
    overlayCtx.clearRect(x, y, width, height);
    overlayCtx.drawImage(mask, x, y, width, height, x, y, width, height);
    if (!stroke) return;
    if (stroke.tool === "lasso") {
      const [first, ...rest] = stroke.points;
      overlayCtx.save();
      overlayCtx.strokeStyle = MASK_COLOR;
      overlayCtx.lineWidth = stroke.outline;
      overlayCtx.beginPath();
      overlayCtx.moveTo(first.x, first.y);
      for (const {x, y} of rest) overlayCtx.lineTo(x, y);
      overlayCtx.stroke();
      overlayCtx.restore();
      return;
    }
    overlayCtx.globalCompositeOperation = stroke.tool === "erase" ? "destination-out" : "source-over";
    overlayCtx.drawImage(strokeMask, x, y, width, height, x, y, width, height);
    overlayCtx.globalCompositeOperation = "source-over";
  }

  function stamp({x, y}) {
    const radius = stroke.size / 2;
    const soft = Math.min(stroke.feather, radius * .98);
    if (soft) {
      const gradient = strokeCtx.createRadialGradient(x, y, radius - soft, x, y, radius);
      gradient.addColorStop(0, MASK_COLOR);
      gradient.addColorStop(1, "#60ccff00");
      strokeCtx.fillStyle = gradient;
    } else {
      strokeCtx.fillStyle = MASK_COLOR;
    }
    strokeCtx.beginPath();
    strokeCtx.arc(x, y, radius, 0, Math.PI * 2);
    strokeCtx.fill();
  }

  function extendStroke(next) {
    const previous = stroke.points.at(-1);
    stroke.points.push(next);
    stroke.left = Math.min(stroke.left, next.x);
    stroke.top = Math.min(stroke.top, next.y);
    stroke.right = Math.max(stroke.right, next.x);
    stroke.bottom = Math.max(stroke.bottom, next.y);
    if (stroke.tool === "lasso") return;
    const distance = Math.hypot(next.x - previous.x, next.y - previous.y);
    const count = Math.max(1, Math.ceil(distance / Math.max(1, stroke.size * .16)));
    for (let i = 1; i <= count; i++) {
      stamp({x:previous.x + (next.x - previous.x) * i / count,
        y:previous.y + (next.y - previous.y) * i / count});
    }
  }

  function strokeBounds(previousSelection = undefined) {
    const pad = (stroke.tool === "lasso"
      ? Math.max(stroke.feather * 4 / 3, stroke.outline / 2) : stroke.size / 2) + 2;
    const x = Math.max(0, Math.floor(Math.min(previousSelection?.x ?? Infinity, stroke.left - pad)));
    const y = Math.max(0, Math.floor(Math.min(previousSelection?.y ?? Infinity, stroke.top - pad)));
    const right = Math.min(mask.width, Math.ceil(Math.max(
      previousSelection ? previousSelection.x + previousSelection.width : 0, stroke.right + pad)));
    const bottom = Math.min(mask.height, Math.ceil(Math.max(
      previousSelection ? previousSelection.y + previousSelection.height : 0, stroke.bottom + pad)));
    return {x, y, width:right - x, height:bottom - y};
  }

  function encodeSelection({x:originX, y:originY, width, height}) {
    if (width <= 0 || height <= 0) return undefined;
    const rgba = maskCtx.getImageData(originX, originY, width, height).data;
    let left = width, top = height, right = 0, bottom = 0;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (rgba[(y * width + x) * 4 + 3] === 0) continue;
        left = Math.min(x, left);
        right = Math.max(x + 1, right);
        top = Math.min(y, top);
        bottom = Math.max(y + 1, bottom);
      }
    }
    if (left === width) return undefined;
    left += originX;
    right += originX;
    top += originY;
    bottom += originY;
    const png = document.createElement("canvas");
    png.width = right - left;
    png.height = bottom - top;
    const ctx = png.getContext("2d");
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, png.width, png.height);
    // Composite alpha over black as an opaque, grayscale mask.
    ctx.save();
    ctx.filter = "brightness(0) invert(1)";
    ctx.drawImage(mask, left, top, png.width, png.height, 0, 0, png.width, png.height);
    ctx.restore();
    return {x:left, y:top, width:png.width, height:png.height, mask_b64:png.toDataURL("image/png").split(",")[1]};
  }

  async function resetPreview(step = 0) {
    ++draftVersion;
    const version = draftVersion;
    previews = new Map();
    liveSamples = [];
    shown = 0;
    target = step;
    slider.value = String(step);
    showMask.checked = true;
    status.textContent = "";
    error.textContent = "";
    controls();
    const paths = [baseComparisonPath(), baselinePath()];
    const displayed = await display(paths, controller);
    if (displayed && version === draftVersion) pruneImages(paths);
    if (version === draftVersion && target > 0) await renderTarget();
  }

  function finishStroke(commit) {
    if (!stroke) return;
    if (stroke.tool === "lasso" && stroke.points.length < 3) commit = false;
    const bounds = strokeBounds();
    const {x, y, width, height} = bounds;
    if (commit) {
      rememberSelection();
      maskCtx.save();
      if (stroke.tool === "lasso" && stroke.points.length >= 3) {
        const [first, ...rest] = stroke.points;
        if (stroke.feather) maskCtx.filter = `blur(${stroke.feather / 3}px)`;
        maskCtx.fillStyle = MASK_COLOR;
        maskCtx.beginPath();
        maskCtx.moveTo(first.x, first.y);
        for (const {x, y} of rest) maskCtx.lineTo(x, y);
        maskCtx.closePath();
        maskCtx.fill();
      } else if (stroke.tool !== "lasso") {
        maskCtx.globalCompositeOperation = stroke.tool === "erase" ? "destination-out" : "source-over";
        maskCtx.drawImage(strokeMask, x, y, width, height, x, y, width, height);
      }
      maskCtx.restore();
      selection = encodeSelection(strokeBounds(selection));
    }
    stroke = undefined;
    strokeCtx.clearRect(x, y, width, height);
    paintMask(bounds);
    if (commit) resetPreview(selection ? target : 0).catch(showError);
  }

  function measurePinch() {
    const [a, b] = pointers.values();
    return {center:{x:(a.x + b.x) / 2, y:(a.y + b.y) / 2},
      distance: Math.max(1, Math.hypot(a.x - b.x, a.y - b.y))};
  }

  viewport.addEventListener("pointerdown", event => {
    if (!stable() || !source.complete || event.button > 1) return;
    const position = point(event);
    pointers.set(event.pointerId, position);
    viewport.setPointerCapture(event.pointerId);
    if (pointers.size > 1) {
      finishStroke(false);
      pinch = measurePinch();
      pan = true;
    } else if (tool === "pan" || event.button === 1 || event.altKey) {
      pan = true;
    } else {
      const at = imagePoint(position);
      if (!inside(at)) return;
      stroke = {id:event.pointerId, tool, points:[at], left:at.x, top:at.y, right:at.x, bottom:at.y,
        size:Number(size.value), feather:Number(feather.value), outline:2 / scale};
      compare.value = "after";
      if (tool !== "lasso") stamp(at);
      paintMask(strokeBounds());
    }
    drawCursor(event);
    viewport.dataset.dragging = pan ? "pan" : "paint";
  });
  viewport.addEventListener("pointermove", event => {
    drawCursor(event);
    const previous = pointers.get(event.pointerId);
    if (!previous) return;
    const next = point(event);
    pointers.set(event.pointerId, next);
    if (pinch && pointers.size >= 2) {
      const nextPinch = measurePinch();
      zoom(scale * nextPinch.distance / pinch.distance, pinch.center);
      offset.x += nextPinch.center.x - pinch.center.x;
      offset.y += nextPinch.center.y - pinch.center.y;
      pinch = nextPinch;
      arrange();
    } else if (pan) {
      offset.x += next.x - previous.x;
      offset.y += next.y - previous.y;
      arrange();
    } else if (stroke?.id === event.pointerId) {
      extendStroke(imagePoint(next));
      paintMask(strokeBounds());
    }
  });
  viewport.addEventListener("pointerleave", () => { cursor.hidden = true; });
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
    viewport.addEventListener(type, (/** @type {PointerEvent} */ event) => {
      if (!pointers.delete(event.pointerId)) return;
      if (stroke?.id === event.pointerId) {
        const last = imagePoint(point(event));
        if (type === "pointerup" && (last.x !== stroke.points.at(-1).x || last.y !== stroke.points.at(-1).y)) {
          extendStroke(last);
        }
        finishStroke(type === "pointerup");
      }
      if (pointers.size < 2) pinch = undefined;
      if (pointers.size === 0) {
        pan = false;
        delete viewport.dataset.dragging;
      }
    });
  }
  viewport.addEventListener("wheel", event => {
    if (!state) return;
    event.preventDefault();
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? viewport.clientHeight : 1;
    zoom(scale * Math.exp(-event.deltaY * unit * .0016), point(event));
    drawCursor(event);
  }, {passive:false});
  const resize = new ResizeObserver(() => {
    const next = Math.min(viewport.clientWidth / mask.width, viewport.clientHeight / mask.height);
    if (!next || !state) return;
    if (scale === fitScale || scale < next) fit();
    fitScale = next;
  });
  resize.observe(viewport);

  async function showStep(step, preview, session, version) {
    const crop = preview && !editing && preview.patch;
    const paths = preview ? [preview.context, crop ? preview.context : preview.canvas] :
      [baseComparisonPath(), baselinePath()];
    if (crop) paths.push(preview.patch);
    const displayed = await display(paths, session, preview?.selection);
    if (!displayed || version !== draftVersion || target !== step) return;
    shown = step;
    showMask.checked = step === 0;
    comparison();
    controls();
    return true;
  }

  async function renderTarget() {
    if (!stable()) return;
    const session = controller;
    const version = draftVersion;
    const step = target;
    const cached = previews.get(step);
    if (!step || cached) {
      status.textContent = "";
      await showStep(step, cached, session, version);
      return;
    }
    if (loading || !selection || (dragSlider && !live())) return;
    loading = true;
    controls();
    status.textContent = `Rendering +${step} steps…`;
    error.textContent = "";
    const started = performance.now();
    try {
      const response = await options.request(checkpoint.path + "/preview", {signal:session.signal, body:{
        expected_version:state.version, selection, step, layer_id:editing?.id,
      }});
      if (!active(session) || version !== draftVersion) return;
      if (!response.preview || response.preview.step !== step) throw new Error("The requested preview is unavailable.");
      const preview = response.preview;
      await Promise.all([preview.context, !editing && preview.patch ? preview.patch : preview.canvas]
        .map(path => localImage(path, session)));
      if (!active(session) || version !== draftVersion) return;
      previews.set(step, preview);
      if (target === step && await showStep(step, preview, session, version)) {
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        if (active(session) && version === draftVersion && target === step) {
          status.textContent = "";
          if ((preview.denoiser_evaluations ?? response.denoiser_evaluations) > 0) {
            liveSamples.push(performance.now() - started);
            if (liveSamples.length > 20) liveSamples.shift();
          }
        }
      }
    } catch (failure) {
      if (active(session) && version === draftVersion && target === step) {
        status.textContent = "";
        showError(failure);
      }
    } finally {
      if (active(session)) {
        loading = false;
        controls();
        if (version !== draftVersion || target !== step) renderTarget().catch(showError);
      }
    }
  }

  function changeStep() {
    if (!stable()) return;
    target = Number(slider.value);
    controls();
    renderTarget().catch(showError);
  }
  slider.addEventListener("pointerdown", () => { dragSlider = true; });
  for (const type of ["pointerup", "pointercancel", "blur"]) {
    slider.addEventListener(type, () => {
      dragSlider = false;
      changeStep();
    });
  }
  slider.addEventListener("input", changeStep);
  slider.addEventListener("change", () => {
    dragSlider = false;
    changeStep();
  });

  function clearMask() {
    selection = undefined;
    maskCtx.clearRect(0, 0, mask.width, mask.height);
    paintMask();
  }

  function rememberSelection() {
    undoSelections.push(selection);
    if (undoSelections.length > 12) undoSelections.shift();
  }

  async function undo() {
    if (!stable() || !undoSelections.length || stroke) return;
    const bounds = undoSelections.pop();
    const session = controller;
    layerAction = true;
    controls();
    try {
      clearMask();
      if (bounds) await loadMask(bounds, session);
      if (!active(session)) return;
      selection = bounds;
      paintMask();
    } finally {
      if (active(session)) layerAction = false;
    }
    if (active(session)) await resetPreview(selection ? target : 0);
  }

  /** @param {Selection} bounds */
  async function loadMask(bounds, session) {
    if (!bounds.mask_b64) {
      maskCtx.fillStyle = MASK_COLOR;
      maskCtx.fillRect(bounds.x, bounds.y, bounds.width, bounds.height);
      return;
    }
    const decoded = new Image();
    decoded.src = "data:image/png;base64," + bounds.mask_b64;
    await decoded.decode();
    if (!active(session)) return;
    const scratch = document.createElement("canvas");
    scratch.width = decoded.naturalWidth;
    scratch.height = decoded.naturalHeight;
    const ctx = scratch.getContext("2d");
    ctx.drawImage(decoded, 0, 0);
    const pixels = ctx.getImageData(0, 0, scratch.width, scratch.height);
    for (let i = 0; i < pixels.data.length; i += 4) {
      pixels.data[i + 3] = pixels.data[i] * pixels.data[i + 3] / 255;
      pixels.data[i] = 96;
      pixels.data[i + 1] = 204;
      pixels.data[i + 2] = 255;
    }
    ctx.putImageData(pixels, 0, 0);
    maskCtx.drawImage(scratch, bounds.x, bounds.y, bounds.width, bounds.height);
  }

  async function edit(layer) {
    const session = controller;
    layerAction = true;
    controls();
    try {
      clearMask();
      if (layer) await loadMask(layer.selection, session);
      if (!active(session)) return;
      editing = layer;
      selection = layer?.selection;
      undoSelections = [];
      slider.max = String(Math.max(MAX_STEP, layer?.step ?? 0));
      paintMask();
      paintLayers();
    } finally {
      if (active(session)) {
        layerAction = false;
        controls();
      }
    }
    if (active(session)) await resetPreview(layer?.step ?? 0);
  }

  async function mutate(action, body, message) {
    if (!stable()) return;
    clearLayerDrag();
    const session = controller;
    mutating = true;
    controls();
    status.textContent = message;
    error.textContent = "";
    const data = {expected_version:state.version, ...body};
    const key = action + JSON.stringify(data);
    if (!pendingOperations.has(key)) pendingOperations.set(key, operationId());
    try {
      const response = await options.request(checkpoint.path + "/" + action, {
        body:{...data, idempotency_key:pendingOperations.get(key)}, signal:session.signal,
      });
      if (!active(session)) return;
      pendingOperations.clear();
      state = response;
      options.changed(checkpoint, state);
      const refreshed = action === "apply" ? undefined : state.layers.find(layer => layer.id === editing?.id);
      editing = refreshed;
      if (action === "apply" || (action === "delete" && !editing)) {
        clearMask();
        undoSelections = [];
      }
      if (!editing) slider.max = String(MAX_STEP);
      paintLayers();
      await resetPreview();
      if (active(session)) status.textContent = "Layers saved.";
    } catch (failure) {
      if (active(session)) {
        status.textContent = "";
        showError(failure);
        if (failure.status === 409) {
          const latest = await options.request(checkpoint.path, {signal:session.signal}).catch(() => null);
          if (latest && active(session) && latest.version !== state.version) {
            state = latest;
            options.changed(checkpoint, state);
            if (editing) {
              const refreshed = state.layers.find(layer => layer.id === editing.id);
              if (!refreshed) {
                clearMask();
                undoSelections = [];
              }
              editing = refreshed;
            }
            paintLayers();
            await resetPreview().catch(showError);
            if (active(session)) showError(new Error("Layers changed in another view. The latest stack is loaded."));
          }
        }
      }
    } finally {
      if (active(session)) {
        mutating = false;
        controls();
      }
    }
  }

  function clearLayerDrag() {
    if (!draggingLayer) return;
    delete draggingLayer.source.dataset.dragOrigin;
    delete draggingLayer.destination.dataset.dropEdge;
    draggingLayer = undefined;
  }

  function reorderLayer(id, position) {
    const ids = state.layers.map(layer => layer.id);
    const current = ids.indexOf(id);
    if (current < 0 || position < 0 || position >= ids.length || current === position) return;
    ids.splice(current, 1);
    ids.splice(position, 0, id);
    return mutate("reorder", {layer_ids:ids}, "Reordering layers…");
  }

  function dragHandle(layer, item, position) {
    const handle = document.createElement("button");
    handle.type = "button";
    handle.className = "quiet detail-layer-drag";
    handle.textContent = "⠿";
    handle.title = "Drag to reorder or use the arrow keys";
    handle.setAttribute("aria-label", "Reorder " + (layer.name ?? "detail layer"));
    handle.setAttribute("aria-keyshortcuts", "ArrowUp ArrowDown");
    handle.toggleAttribute("data-boundary", state.layers.length < 2);
    handle.addEventListener("pointerdown", event => {
      if (!stable() || draggingLayer || event.button !== 0) return;
      handle.setPointerCapture(event.pointerId);
      draggingLayer = {pointer:event.pointerId, source:item, destination:item};
      item.dataset.dragOrigin = "";
    });
    handle.addEventListener("pointermove", event => {
      if (draggingLayer?.pointer !== event.pointerId) return;
      const rows = [...layers.children];
      const destination = /** @type {HTMLElement} */ (rows.find(row => {
        const rect = row.getBoundingClientRect();
        return event.clientY <= rect.bottom;
      }) ?? rows.at(-1));
      delete draggingLayer.destination.dataset.dropEdge;
      draggingLayer.destination = destination;
      const index = Number(destination.dataset.layerPosition);
      if (index !== position) destination.dataset.dropEdge = index > position ? "before" : "after";
    });
    handle.addEventListener("pointerup", event => {
      if (draggingLayer?.pointer !== event.pointerId) return;
      const destination = Number(draggingLayer.destination.dataset.layerPosition);
      clearLayerDrag();
      reorderLayer(layer.id, destination);
    });
    for (const end of ["pointercancel", "lostpointercapture"]) {
      handle.addEventListener(end, (/** @type {PointerEvent} */ event) => {
        if (draggingLayer?.pointer === event.pointerId) clearLayerDrag();
      });
    }
    handle.addEventListener("keydown", async event => {
      if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
      event.preventDefault();
      await reorderLayer(layer.id, position + (event.key === "ArrowUp" ? 1 : -1));
      const row = [...layers.children].find(entry =>
        entry instanceof HTMLElement && entry.dataset.layerId === layer.id);
      row?.querySelector("button")?.focus();
    });
    return handle;
  }

  function paintLayers() {
    clearLayerDrag();
    const count = state?.layers.length ?? 0;
    get("layer-count", "span").textContent = String(count);
    layers.replaceChildren();
    if (!count) {
      const empty = document.createElement("li");
      empty.className = "help";
      empty.textContent = "No detail layers yet.";
      layers.append(empty);
      return;
    }
    const stack = state.layers;
    for (const [index, layer] of [...stack].reverse().entries()) {
      const position = count - index - 1;
      const item = document.createElement("li");
      item.className = "detail-layer";
      item.dataset.layerId = layer.id;
      item.dataset.layerPosition = String(position);
      item.toggleAttribute("data-editing", layer.id === editing?.id);
      const heading = document.createElement("div");
      heading.className = "detail-layer-heading-row";
      heading.append(dragHandle(layer, item, position));
      if (layer.patch) {
        const thumbnail = document.createElement("img");
        thumbnail.className = "detail-layer-thumbnail";
        thumbnail.alt = "";
        thumbnail.width = thumbnail.height = 40;
        const session = controller;
        localImage(layer.patch, session).then(url => {
          if (active(session) && thumbnail.isConnected) thumbnail.src = url;
        }).catch(() => {});
        heading.append(thumbnail);
      }
      const title = document.createElement("label");
      title.className = "check";
      const visibility = document.createElement("input");
      visibility.type = "checkbox";
      visibility.checked = layer.visible;
      visibility.setAttribute("aria-label", "Show layer " + (position + 1));
      visibility.addEventListener("change", () => {
        const visible = visibility.checked;
        visibility.checked = layer.visible;
        mutate("toggle", {layer_id:layer.id, visible}, "Updating visibility…");
      });
      title.append(visibility, `${layer.name ?? "Detail layer"} · +${layer.step}`);
      const actions = document.createElement("div");
      actions.className = "detail-actions";
      const button = (label, handler, disabled = false, name = label) => {
        const control = document.createElement("button");
        control.type = "button";
        control.className = "quiet";
        control.textContent = label;
        control.setAttribute("aria-label", name);
        control.toggleAttribute("data-boundary", disabled);
        control.addEventListener("click", () => Promise.resolve().then(handler).catch(showError));
        actions.append(control);
      };
      button("Edit", () => edit(layer));
      button("Rename", () => {
        const existing = item.querySelector("form");
        if (existing) {
          existing.remove();
          return;
        }
        const form = document.createElement("form");
        const input = document.createElement("input");
        input.setAttribute("aria-label", "Layer name");
        input.value = layer.name ?? "Detail layer";
        input.required = true;
        input.maxLength = 120;
        const save = document.createElement("button");
        save.className = "quiet";
        save.textContent = "Save";
        form.append(input, save);
        form.addEventListener("submit", event => {
          event.preventDefault();
          const name = input.value.trim();
          if (name) mutate("rename", {layer_id:layer.id, name}, "Renaming layer…");
        });
        item.append(form);
        input.select();
      });
      button("↑", () => reorderLayer(layer.id, position + 1), position === count - 1, "Move layer up");
      button("↓", () => reorderLayer(layer.id, position - 1), position === 0, "Move layer down");
      button("Delete", () => mutate("delete", {layer_id:layer.id}, "Deleting layer…"));
      heading.append(title);
      item.append(heading);
      if (layer.stale) {
        const warning = document.createElement("p");
        warning.className = "help";
        warning.textContent = "Layers below have changed.";
        item.append(warning);
      }
      button("Update from layers below", () => mutate("rebase", {layer_id:layer.id}, "Updating from layers below…"), !layer.stale);
      item.append(actions);
      layers.append(item);
    }
    controls();
  }

  get("clear", "button").addEventListener("click", () => {
    rememberSelection();
    clearMask();
    resetPreview().catch(showError);
  });
  get("undo", "button").addEventListener("click", () => undo().catch(showError));
  get("more-steps", "button").addEventListener("click", () => {
    slider.max = String(Number(slider.max) + MAX_STEP);
    controls();
    slider.focus();
  });
  dialog.addEventListener("keydown", event => {
    if (!(event.ctrlKey || event.metaKey) || event.shiftKey || event.key.toLowerCase() !== "z" ||
        event.target instanceof HTMLInputElement && event.target.type === "text") return;
    event.preventDefault();
    undo().catch(showError);
  });
  get("cancel-edit", "button").addEventListener("click", () => edit(undefined).catch(showError));
  apply.addEventListener("click", () => mutate("apply", {preview_id:previews.get(target)?.id}, "Applying layer…"));
  get("export", "button").addEventListener("click", async () => {
    if (!stable()) return;
    const session = controller;
    try {
      const blob = await options.request(checkpoint.path + "/export", {
        body:{expected_version:state.version}, signal:session.signal, blob:true,
      });
      if (!active(session)) return;
      const anchor = document.createElement("a");
      anchor.href = URL.createObjectURL(blob);
      anchor.download = "radiance-" + checkpoint.id + ".png";
      anchor.click();
      setTimeout(() => URL.revokeObjectURL(anchor.href), 1000);
    } catch (failure) {
      if (active(session)) showError(failure);
    }
  });

  get("fit", "button").addEventListener("click", fit);
  for (const [name, multiple] of [["zoom-in", 1.4], ["zoom-out", 1 / 1.4]]) {
    get(String(name), "button").addEventListener("click", () =>
      zoom(scale * Number(multiple), {x:viewport.clientWidth / 2, y:viewport.clientHeight / 2}));
  }
  for (const input of [compare, wipe, showMask]) input.addEventListener("input", comparison);
  for (const input of [size, feather]) input.addEventListener("input", controls);
  const selectTool = value => {
    tool = value;
    cursor.hidden = true;
    viewport.dataset.tool = tool;
    for (const button of tools) button.setAttribute("aria-pressed", String(button.getAttribute("data-detail-tool") === tool));
  };
  for (const button of tools) button.addEventListener("click", () => selectTool(button.getAttribute("data-detail-tool")));

  function cleanup() {
    controller?.abort();
    clearLayerDrag();
    holdSource(false);
    ++draftVersion;
    ++displayVersion;
    for (const promise of images.values()) promise.then(url => URL.revokeObjectURL(url), () => {});
    images.clear();
    state = undefined;
    editing = undefined;
    selection = undefined;
    undoSelections = [];
    pendingOperations.clear();
    loading = mutating = layerAction = dragSlider = pan = false;
    stroke = pinch = undefined;
    pointers.clear();
    delete viewport.dataset.dragging;
    cursor.hidden = true;
    source.removeAttribute("src");
    image.removeAttribute("src");
    patch.removeAttribute("src");
    viewport.style.removeProperty("--detail-aspect");
    for (const canvas of [mask, overlay, strokeMask]) canvas.width = canvas.height = 1;
  }
  dialog.addEventListener("cancel", event => {
    if (mutating) event.preventDefault();
    else cleanup();
  });
  get("close", "button").addEventListener("click", () => {
    if (mutating) return;
    cleanup();
    dialog.close();
  });

  /** @param {Checkpoint} entry */
  async function open(entry) {
    cleanup();
    checkpoint = entry;
    controller = new AbortController();
    const session = controller;
    get("checkpoint", "p").textContent = entry.label;
    compare.value = "after";
    wipe.value = "50";
    showMask.checked = true;
    selectTool("brush");
    slider.value = "0";
    slider.max = String(MAX_STEP);
    shown = target = 0;
    liveSamples = [];
    previews.clear();
    paintLayers();
    error.textContent = "";
    status.textContent = "Loading detail layers…";
    if (!dialog.open) dialog.showModal();
    try {
      const loaded = await options.request(entry.path, {signal:session.signal});
      if (!active(session)) return;
      const path = loaded.canvas ?? loaded.baseline;
      if (!await display([loaded.baseline, path], session)) return;
      await source.decode();
      if (!active(session)) return;
      for (const canvas of [mask, overlay, strokeMask]) {
        canvas.width = source.naturalWidth;
        canvas.height = source.naturalHeight;
      }
      plane.style.width = mask.width + "px";
      plane.style.height = mask.height + "px";
      viewport.style.setProperty("--detail-aspect", `${mask.width} / ${mask.height}`);
      state = loaded;
      options.changed(checkpoint, state);
      paintLayers();
      fit();
      status.textContent = "";
    } catch (failure) {
      if (!active(session)) return;
      status.textContent = "";
      showError(failure);
    }
  }

  return {open};
}
