// @ts-check

/**
 * @typedef {{kind: "workspace" | "tree", id: string, revision?: string}} LabLink
 * @typedef {{path: string, body: Record<string, unknown>, label: string, owner: string,
 *   created: number, context?: Record<string, unknown>}} Operation
 */

const pendingKey = "radiance-experiment-operations-v2";
const lease = 24 * 60 * 60 * 1000;

/** @param {string} hash @returns {LabLink | null} */
export function readLink(hash) {
  const [kind, id, revision] = hash.slice(1).split("/");
  try {
    if (kind === "workspace" && id) {
      return {kind, id: decodeURIComponent(id), revision: revision && decodeURIComponent(revision)};
    }
    if (kind && !kind.startsWith("connect=") && !id) {
      return {kind: "tree", id: decodeURIComponent(kind)};
    }
  } catch {
    return null;
  }
  return null;
}

/** @param {string} id @param {string} [revision] */
export function workspaceLink(id, revision) {
  return "#workspace/" + encodeURIComponent(id) + (revision ? "/" + encodeURIComponent(revision) : "");
}

export function operationId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)),
    byte => byte.toString(16).padStart(2, "0")).join("");
}

export function randomSeed() {
  const [high, low] = crypto.getRandomValues(new Uint32Array(2));
  return (high & 0x1fffff) * 2 ** 32 + low;
}

/** @param {Storage} storage @returns {Map<string, Operation>} */
export function loadOperations(storage) {
  /** @type {Map<string, Operation>} */
  const operations = new Map();
  try {
    const entries = JSON.parse(storage.getItem(pendingKey) ?? "[]");
    for (const [id, operation] of entries) {
      if (typeof id === "string" && operation?.body?.idempotency_key === id &&
          typeof operation.path === "string" && operation.created > Date.now() - lease) {
        operations.set(id, operation);
      }
    }
    const legacy = JSON.parse(storage.getItem("radiance-experiment-create") ?? "null");
    if (legacy?.expires > Date.now() && legacy.body?.idempotency_key) {
      operations.set(legacy.body.idempotency_key, {
        path: "", body: legacy.body, owner: "", label: "Create tree", created: Date.now(),
      });
    }
  } catch {
    // A new session can proceed when earlier recovery data is unavailable.
  }
  return operations;
}

/** @param {Storage} storage @param {Map<string, Operation>} operations */
export function saveOperations(storage, operations) {
  storage.setItem(pendingKey, JSON.stringify([...operations]));
  storage.removeItem("radiance-experiment-create");
}
