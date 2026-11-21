const clamp = (value, minimum, maximum) => Math.max(minimum, Math.min(value, maximum));
const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const midpoint = (a, b) => ({x: (a.x + b.x) / 2, y: (a.y + b.y) / 2});
const zoomStep = Math.SQRT2;

export function createImageViewer(get, {close, move}) {
  const dialog = get("enlarged");
  const frame = get("enlarged-frame");
  const content = get("enlarged-content");
  const image = get("enlarged-image");
  const fit = get("enlarged-fit");
  const actual = get("enlarged-actual");
  const zoomOut = get("enlarged-zoom-out");
  const zoomIn = get("enlarged-zoom-in");
  const status = get("enlarged-status");
  const fullscreen = get("enlarged-fullscreen");
  const pointers = new Map();
  let width = 0;
  let height = 0;
  let fitScale = 1;
  let scale = 1;
  let x = 0;
  let y = 0;
  let mode = "fit";
  let gesture;
  let viewerFullscreen = false;

  const center = () => ({x: frame.clientWidth / 2, y: frame.clientHeight / 2});
  const point = event => {
    const bounds = frame.getBoundingClientRect();
    return {x: event.clientX - bounds.left, y: event.clientY - bounds.top};
  };

  const minScale = () => Math.min(fitScale, 1);
  const maxScale = () => Math.max(8, fitScale * 8);

  function paint() {
    const size = center();
    const imageWidth = width * scale;
    const imageHeight = height * scale;
    const limitX = Math.max(0, imageWidth / 2 - size.x);
    const limitY = Math.max(0, imageHeight / 2 - size.y);
    x = clamp(x, -limitX, limitX);
    y = clamp(y, -limitY, limitY);
    content.style.width = imageWidth + "px";
    content.style.height = imageHeight + "px";
    content.style.transform = `translate(${size.x + x - imageWidth / 2}px, ${size.y + y - imageHeight / 2}px)`;
    content.hidden = !width;
    frame.toggleAttribute("data-zoomed", Boolean(limitX || limitY));
    fit.disabled = actual.disabled = !width;
    fit.setAttribute("aria-pressed", String(mode === "fit"));
    actual.setAttribute("aria-pressed", String(mode === "actual"));
    zoomOut.disabled = !width || scale <= minScale();
    zoomIn.disabled = !width || scale >= maxScale();
    get("enlarged-scale").textContent = width ? Math.round(scale * 100) + "%" : "—";
  }

  function updateFit() {
    if (!width || !frame.clientWidth || !frame.clientHeight) return;
    fitScale = Math.min(frame.clientWidth / width, frame.clientHeight / height);
    if (mode === "fit") scale = fitScale;
    if (mode === "actual") scale = 1;
    if (mode === "manual") scale = clamp(scale, minScale(), maxScale());
    paint();
  }

  function preset(nextMode) {
    if (!width) return;
    mode = nextMode;
    scale = mode === "fit" ? fitScale : 1;
    x = y = 0;
    paint();
  }

  function zoom(value, anchor = center(), destination = anchor) {
    if (!width) return;
    const next = clamp(value, minScale(), maxScale());
    const ratio = next / scale;
    const size = center();
    x = destination.x - size.x - (anchor.x - size.x - x) * ratio;
    y = destination.y - size.y - (anchor.y - size.y - y) * ratio;
    scale = next;
    mode = "manual";
    paint();
  }

  function message(text) {
    status.textContent = text;
    status.hidden = !text;
  }

  function clearGesture() {
    for (const id of pointers.keys()) {
      for (const target of [content, frame]) {
        if (target.hasPointerCapture(id)) target.releasePointerCapture(id);
      }
    }
    pointers.clear();
    gesture = undefined;
    frame.removeAttribute("data-panning");
  }

  function clearImage() {
    image.removeAttribute("src");
    width = height = x = y = 0;
    fitScale = scale = 1;
    mode = "fit";
    paint();
  }

  function show({title, alt, draw = false, retain = false}) {
    clearGesture();
    if (!retain) clearImage();
    get("enlarged-title").textContent = title;
    image.alt = alt;
    frame.classList.toggle("mask-drawing", draw);
    get("enlarged-outline").hidden = !draw;
    get("enlarged-mask-help").hidden = !draw;
    if (!dialog.open) dialog.showModal();
    message(draw ? "" : "Loading full image…");
  }

  function present(decoded) {
    const previousWidth = width;
    width = decoded.naturalWidth;
    height = decoded.naturalHeight;
    image.src = decoded.src;
    // Keep the same displayed width when a thumbnail is replaced mid-zoom.
    if (previousWidth && mode === "manual") scale *= previousWidth / width;
    updateFit();
  }

  function reset() {
    if (dialog.open) dialog.close();
    if (viewerFullscreen && document.fullscreenElement) {
      void document.exitFullscreen().catch(() => {});
    }
    clearGesture();
    clearImage();
    message("");
  }

  new ResizeObserver(updateFit).observe(frame);
  fit.addEventListener("click", () => preset("fit"));
  actual.addEventListener("click", () => preset("actual"));
  zoomOut.addEventListener("click", () => zoom(scale / zoomStep));
  zoomIn.addEventListener("click", () => zoom(scale * zoomStep));
  fullscreen.hidden = !document.fullscreenEnabled || !document.documentElement.requestFullscreen;
  document.addEventListener("fullscreenchange", () => {
    const active = Boolean(document.fullscreenElement);
    if (!active) viewerFullscreen = false;
    fullscreen.setAttribute("aria-pressed", String(active));
    fullscreen.textContent = active ? "Exit fullscreen" : "Fullscreen";
  });
  fullscreen.addEventListener("click", async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else {
        await document.documentElement.requestFullscreen();
        viewerFullscreen = true;
        if (!dialog.open) await document.exitFullscreen();
      }
    } catch {
      message("Fullscreen is unavailable.");
    }
  });
  get("close-enlarged").addEventListener("click", close);
  dialog.addEventListener("cancel", event => {
    event.preventDefault();
    close();
  });
  dialog.addEventListener("keydown", event => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.defaultPrevented) return;
    switch (event.key) {
      case "ArrowLeft": move(-1); break;
      case "ArrowRight": move(1); break;
      case "0": preset("fit"); break;
      case "1": preset("actual"); break;
      case "+":
      case "=": zoom(scale * zoomStep); break;
      case "-": zoom(scale / zoomStep); break;
      default: return;
    }
    event.preventDefault();
  });
  frame.addEventListener("wheel", event => {
    if (!width || event.target.closest("button")) return;
    event.preventDefault();
    const units = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? frame.clientHeight : 1;
    zoom(scale * Math.exp(clamp(-event.deltaY * units * 0.0025, -1, 1)), point(event));
  }, {passive: false});
  content.addEventListener("dblclick", event => {
    if (frame.classList.contains("mask-drawing")) return;
    if (Math.abs(scale / fitScale - 1) > 0.01) preset("fit");
    else zoom(Math.max(1, scale * 2), point(event));
  });

  frame.addEventListener("pointerdown", event => {
    if (event.target.closest("button") || (event.button !== 0 && event.button !== 1)) return;
    const drawing = frame.classList.contains("mask-drawing");
    if (drawing && content.contains(event.target) && event.button === 0 && !event.shiftKey) return;
    if (pointers.size >= 2) return;
    const location = point(event);
    pointers.set(event.pointerId, location);
    const target = content.contains(event.target) ? content : frame;
    target.setPointerCapture(event.pointerId);
    if (event.button === 1) event.preventDefault();
    if (pointers.size === 2) {
      gesture = {moved: true};
      return;
    }
    gesture = {start: location, background: event.target === frame && event.button === 0, moved: false};
  });
  frame.addEventListener("pointermove", event => {
    if (!pointers.has(event.pointerId) || !gesture) return;
    const before = [...pointers.values()];
    const location = point(event);
    pointers.set(event.pointerId, location);
    if (pointers.size === 2) {
      const after = [...pointers.values()];
      const initial = distance(...before);
      if (initial > 0) zoom(scale * distance(...after) / initial, midpoint(...before), midpoint(...after));
      return;
    }
    if (!gesture.moved && distance(location, gesture.start) < 4) return;
    gesture.moved = true;
    if (!frame.hasAttribute("data-zoomed")) return;
    frame.setAttribute("data-panning", "");
    x += location.x - before[0].x;
    y += location.y - before[0].y;
    paint();
  });
  function endPointer(event, allowClose) {
    if (!pointers.delete(event.pointerId) || pointers.size) return;
    const dismiss = allowClose && gesture?.background && !gesture.moved &&
      document.elementFromPoint(event.clientX, event.clientY) === frame;
    gesture = undefined;
    frame.removeAttribute("data-panning");
    if (dismiss) close();
  }
  frame.addEventListener("pointerup", event => endPointer(event, true));
  frame.addEventListener("lostpointercapture", event => endPointer(event, false));
  frame.addEventListener("pointercancel", event => endPointer(event, false));

  return {show, present, message, reset};
}
