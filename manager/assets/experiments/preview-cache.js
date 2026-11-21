/**
 * Keep immutable, authenticated image responses within the current session.
 * Each reader can cancel independently while sharing the network request.
 * @param {(path: string, signal: AbortSignal) => Promise<Blob>} download
 */
export function createPreviewCache(download) {
  const maxEntries = 48;
  const maxBytes = 96 * 1024 * 1024;
  /** @type {Map<string, Blob>} */
  const images = new Map();
  /** @type {Map<string, {controller: AbortController, readers: number, result: Promise<Blob>}>} */
  const pending = new Map();
  let bytes = 0;

  /** @param {string} path */
  function peek(path) {
    const blob = images.get(path);
    if (blob) {
      images.delete(path);
      images.set(path, blob);
    }
    return blob;
  }

  /** @param {string} path @param {Blob} blob */
  function remember(path, blob) {
    if (blob.size > maxBytes) return;
    images.set(path, blob);
    bytes += blob.size;
    while (images.size > maxEntries || bytes > maxBytes) {
      const [oldest, image] = images.entries().next().value;
      bytes -= image.size;
      images.delete(oldest);
    }
  }

  /** @param {string} path @param {AbortSignal} [signal] */
  async function get(path, signal) {
    signal?.throwIfAborted();
    const cached = peek(path);
    if (cached) return cached;

    let entry = pending.get(path);
    if (!entry) {
      const controller = new AbortController();
      const result = download(path, controller.signal).then(blob => {
        controller.signal.throwIfAborted();
        remember(path, blob);
        return blob;
      }).finally(() => {
        if (pending.get(path)?.controller === controller) pending.delete(path);
      });
      entry = {controller, readers: 0, result};
      pending.set(path, entry);
    }

    const active = entry;
    ++active.readers;
    /** @type {() => void} */
    let cancel;
    try {
      return await new Promise((resolve, reject) => {
        cancel = () => reject(signal.reason);
        signal?.addEventListener("abort", cancel, {once: true});
        active.result.then(resolve, reject);
      });
    } finally {
      signal?.removeEventListener("abort", cancel);
      --active.readers;
      // Let a replacement view subscribe before canceling a request left without readers.
      queueMicrotask(() => {
        if (!active.readers && pending.get(path) === active) {
          pending.delete(path);
          active.controller.abort();
        }
      });
    }
  }

  function clear() {
    images.clear();
    bytes = 0;
    for (const {controller} of pending.values()) controller.abort();
    pending.clear();
  }

  return {get, peek, clear};
}
