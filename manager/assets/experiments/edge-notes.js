// @ts-check

/** @typedef {{address: string, prompt: string, previousPrompt?: string, changes: string[]}} EdgeNote */

/** @param {HTMLElement} viewport */
export function createEdgeNotes(viewport) {
  const layer = document.createElement("div");
  layer.className = "branch-notes";
  const bubble = document.createElement("aside");
  bubble.className = "branch-note-bubble";
  bubble.id = "branch-link-note-" + Math.random().toString(36).slice(2);
  bubble.setAttribute("role", "tooltip");
  bubble.tabIndex = 0;
  bubble.hidden = true;
  const heading = document.createElement("strong");
  const address = document.createElement("span");
  const header = document.createElement("header");
  header.append(heading, address);
  const prompt = document.createElement("p");
  const changes = document.createElement("small");
  bubble.append(header, prompt, changes);
  layer.append(bubble);
  viewport.append(layer);

  /** @type {Map<string, {button: HTMLButtonElement, note: EdgeNote, x: number, y: number}>} */
  const markers = new Map();
  /** @type {string|null} */
  let active = null;
  let timer = 0;
  let pinned = false;
  function close() {
    window.clearTimeout(timer);
    if (active) markers.get(active)?.button.removeAttribute("aria-describedby");
    active = null;
    pinned = false;
    bubble.hidden = true;
  }

  function placeBubble() {
    const marker = active && markers.get(active);
    if (!marker) return;
    const gap = 16;
    const maxX = viewport.clientWidth - bubble.offsetWidth - 6;
    const maxY = viewport.clientHeight - bubble.offsetHeight - 6;
    const top = marker.y - gap - bubble.offsetHeight;
    bubble.style.left = Math.max(6, Math.min(marker.x - 20, maxX)) + "px";
    bubble.style.top = Math.max(6, Math.min(top >= 6 ? top : marker.y + gap, maxY)) + "px";
  }

  /** @param {string} id */
  function show(id) {
    window.clearTimeout(timer);
    if (id === active) return;
    close();
    const {note, button} = markers.get(id);
    active = id;
    heading.textContent = note.previousPrompt === undefined ? "Checkpoint edit" : "Prompt edit";
    address.textContent = note.address;
    prompt.replaceChildren();
    if (note.previousPrompt === undefined) prompt.textContent = note.prompt;
    else highlightEdit(prompt, note.previousPrompt, note.prompt);
    changes.textContent = note.changes.join(" · ");
    changes.hidden = !note.changes.length;
    button.setAttribute("aria-describedby", bubble.id);
    bubble.hidden = false;
    bubble.scrollTop = 0;
    placeBubble();
  }

  function dismissLater() {
    if (pinned) return;
    window.clearTimeout(timer);
    timer = window.setTimeout(() => {
      if (!bubble.matches(":hover, :focus-within") &&
          !markers.get(active)?.button.matches(":hover, :focus-visible")) close();
    }, 160);
  }

  layer.addEventListener("pointerdown", event => event.stopPropagation());
  bubble.addEventListener("pointerenter", () => window.clearTimeout(timer));
  bubble.addEventListener("pointerleave", dismissLater);
  bubble.addEventListener("wheel", event => event.stopPropagation(), {passive: true});
  layer.addEventListener("focusout", event => {
    if (!(event.relatedTarget instanceof Node && layer.contains(event.relatedTarget))) close();
  });
  layer.addEventListener("keydown", event => {
    if (event.key === "Escape" && active) {
      markers.get(active)?.button.focus({preventScroll: true});
      close();
      event.preventDefault();
    }
    event.stopPropagation();
  });
  function outside(event) {
    if (!layer.contains(event.target)) close();
  }
  document.addEventListener("pointerdown", outside, true);

  return {
    /** @param {string} id @param {EdgeNote} note @param {number} x @param {number} y */
    place(id, note, x, y) {
      let marker = markers.get(id);
      if (!marker) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "branch-note-marker";
        button.textContent = "“";
        button.setAttribute("aria-label", "View edit at " + note.address);
        button.addEventListener("pointerenter", event => {
          if (event.pointerType !== "touch" && !event.buttons) show(id);
        });
        button.addEventListener("pointerleave", dismissLater);
        button.addEventListener("focus", () => show(id));
        button.addEventListener("click", () => {
          if (active === id && pinned) close();
          else { show(id); pinned = true; }
        });
        marker = {button, note, x, y};
        markers.set(id, marker);
        layer.insertBefore(button, bubble);
      }
      marker.x = x;
      marker.y = y;
      marker.button.style.left = x + "px";
      marker.button.style.top = y + "px";
      if (active === id) placeBubble();
    },
    /** @param {Set<string>} visible */
    prune(visible) {
      for (const [id, marker] of markers) {
        if (visible.has(id)) continue;
        const restoreFocus = marker.button === document.activeElement ||
          (active === id && bubble.contains(document.activeElement));
        if (active === id) close();
        if (restoreFocus) {
          viewport.focus({preventScroll: true});
        }
        marker.button.remove();
        markers.delete(id);
      }
    },
    destroy() {
      close();
      document.removeEventListener("pointerdown", outside, true);
    },
  };
}

/** @param {HTMLElement} host @param {string} before @param {string} after */
function highlightEdit(host, before, after) {
  const original = before.match(/\s+|\S+/g) ?? [];
  const edited = after.match(/\s+|\S+/g) ?? [];
  let first = 0;
  let end = 0;
  const length = Math.min(original.length, edited.length);
  while (first < length && original[first] === edited[first]) first++;
  while (end < length - first && original.at(-1 - end) === edited.at(-1 - end)) end++;
  const difference = document.createElement("mark");
  difference.textContent = edited.slice(first, edited.length - end).join("");
  host.append(edited.slice(0, first).join(""), difference, edited.slice(edited.length - end).join(""));
}
