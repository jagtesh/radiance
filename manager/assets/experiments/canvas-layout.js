// @ts-check

export const CARD_WIDTH = 144;
export const CARD_HEIGHT = 150;
export const COLUMN_PITCH = 190;
export const ROW_PITCH = 178;

/** @typedef {{id: string, parentId: string|null, step: number, address: string, action?: string, independent?: boolean, treeId?: string, rootTitle?: string, incomingEdit?: string, pending?: boolean, failure?: string}} CanvasNode */
/** @typedef {{id: string, x: number, y: number}} Placement */
/** @typedef {{x: number, y: number, width: number, height: number}} Rect */
/** @typedef {{node: CanvasNode, rootId: string, treeId: string, row: number, rowId: string, parentId: string|null, children: string[], x: number, y: number}} PositionedNode */
/** @typedef {{id: string, item: PositionedNode, first: PositionedNode, count: number, x: number}} CanvasCard */

/**
 * History arrives in creation order, with parents first. Allocate each fork its
 * own row when first encountered, so future descendants never move old cards.
 * @param {CanvasNode[]} nodes
 * @param {string} defaultTree
 * @param {Placement[]} [placements]
 * @param {{byId: Map<string, PositionedNode>, trees: Map<string, Rect>}} [previous]
 */
export function layoutNodes(nodes, defaultTree, placements = [], previous) {
  const byId = new Map(/** @type {[string, PositionedNode][]} */ ([]));
  const groups = new Map(/** @type {[string, {items: PositionedNode[], rows: number, width: number} ][]} */ ([]));
  const placementByTree = new Map(placements.map(placement => [placement.id, placement]));
  for (const node of nodes) {
    const treeId = node.treeId ?? defaultTree;
    let group = groups.get(treeId);
    if (!group) {
      group = {items: [], rows: 0, width: 0};
      groups.set(treeId, group);
    }
    const source = node.parentId ? byId.get(node.parentId) : undefined;
    const parent = !node.independent && source?.treeId === treeId ? source : undefined;
    const continuesRow = parent && node.action !== "fork" &&
      !parent.children.some(id => byId.get(id)?.row === parent.row);
    const row = continuesRow ? parent.row : group.rows++;
    const x = parent ? parent.x + Math.max(1, node.step - parent.node.step) * COLUMN_PITCH : 0;
    const item = {
      node, treeId, row, rowId: continuesRow ? parent.rowId : node.id, x, y: row * ROW_PITCH,
      rootId: parent?.rootId ?? node.id,
      parentId: parent?.node.id ?? null,
      children: /** @type {string[]} */ ([]),
    };
    parent?.children.push(node.id);
    group.items.push(item);
    group.width = Math.max(group.width, x + CARD_WIDTH);
    byId.set(node.id, item);
  }

  const trees = new Map(/** @type {[string, Rect][]} */ ([]));
  let nextY = 0;
  for (const [id, group] of groups) {
    const {x, y} = placementByTree.get(id) ?? previous?.trees.get(id) ?? {x: 0, y: nextY};
    const height = (group.rows - 1) * ROW_PITCH + CARD_HEIGHT;
    trees.set(id, {x, y, width: group.width, height: CARD_HEIGHT});
    nextY = Math.max(nextY, y + height + 72);
  }

  // Reserve every independent root lane before assigning any new branches.
  // Reuse branch lanes when a history grows, even if another tree appends first.
  const occupied = [...trees.values()].map(tree => tree.y);
  const rowsByTree = new Map([...trees].map(([id, tree]) => [id, new Map([[0, tree.y]])]));
  for (const item of previous?.byId.values() ?? []) {
    const tree = trees.get(item.treeId);
    const rows = rowsByTree.get(item.treeId);
    const current = byId.get(item.node.id);
    if (!tree || !rows || !current || current.row !== item.row || rows.has(item.row) ||
        previous?.trees.get(item.treeId)?.y !== tree.y ||
        occupied.some(y => Math.abs(y - item.y) < CARD_HEIGHT)) continue;
    rows.set(item.row, item.y);
    occupied.push(item.y);
  }

  nextY = 0;
  for (const [id, group] of groups) {
    const tree = /** @type {Rect} */ (trees.get(id));
    const rows = /** @type {Map<number, number>} */ (rowsByTree.get(id));
    for (const item of group.items) {
      let y = rows.get(item.row);
      if (y === undefined) {
        let candidateY = tree.y + item.row * ROW_PITCH;
        let collision = occupied.find(existing => Math.abs(existing - candidateY) < CARD_HEIGHT);
        while (collision !== undefined) {
          candidateY = collision + ROW_PITCH;
          collision = occupied.find(existing => Math.abs(existing - candidateY) < CARD_HEIGHT);
        }
        y = candidateY;
        rows.set(item.row, y);
        occupied.push(y);
      }
      item.x += tree.x;
      item.y = y;
      tree.height = Math.max(tree.height, y - tree.y + CARD_HEIGHT);
    }
    nextY = Math.max(nextY, tree.y + tree.height + 72);
  }
  return {byId, trees, nextPlacement: {x: 0, y: nextY}};
}

/** @param {PositionedNode} item @param {Map<string, PositionedNode>} byId */
export function isForkPoint(item, byId) {
  return item.children.length > 1 ||
    item.children.some(id => byId.get(id)?.row !== item.row);
}

/**
 * Collapse only interior nodes in an uninterrupted run. Both sides of forks,
 * root nodes, leaves, and current focus/compare targets remain accessible.
 * @param {Map<string, PositionedNode>} byId
 * @param {ReadonlySet<string>} collapsedRows
 * @param {Set<string>} pinned
 */
export function displayCards(byId, collapsedRows, pinned) {
  /** @type {CanvasCard[]} */
  const cards = [];
  /** @type {Map<string, CanvasCard>} */
  const forNode = new Map();
  /** @param {PositionedNode} item */
  const joinable = item => {
    const parent = item.parentId ? byId.get(item.parentId) : undefined;
    return collapsedRows.has(item.rowId) && !item.node.pending && !item.node.failure && !item.node.incomingEdit && !pinned.has(item.node.id) && item.children.length === 1 &&
      !isForkPoint(item, byId) &&
      parent?.children.length === 1 && parent.row === item.row;
  };
  for (const item of byId.values()) {
    if (forNode.has(item.node.id)) continue;
    const card = {id: item.node.id, first: item, item, count: 1, x: item.x};
    cards.push(card);
    forNode.set(item.node.id, card);
    if (!joinable(item)) continue;
    let next = byId.get(item.children[0]);
    while (next && joinable(next)) {
      forNode.set(next.node.id, card);
      card.item = next;
      card.count++;
      next = byId.get(next.children[0]);
    }
  }
  for (const card of cards) {
    if (!collapsedRows.has(card.item.rowId)) continue;
    const parent = card.first.parentId ? forNode.get(card.first.parentId) : undefined;
    if (parent && parent.item.rowId === card.item.rowId && parent !== card) {
      card.x = parent.x + COLUMN_PITCH;
    }
  }
  return {cards, forNode};
}

/** @param {Rect} a @param {Rect} b */
export function intersects(a, b) {
  return a.x + a.width >= b.x && a.x <= b.x + b.width &&
    a.y + a.height >= b.y && a.y <= b.y + b.height;
}

/** @param {Iterable<Rect>} rectangles */
export function boundsOf(rectangles) {
  let x = Infinity, y = Infinity, right = -Infinity, bottom = -Infinity;
  for (const rect of rectangles) {
    x = Math.min(x, rect.x);
    y = Math.min(y, rect.y);
    right = Math.max(right, rect.x + rect.width);
    bottom = Math.max(bottom, rect.y + rect.height);
  }
  return Number.isFinite(x) ? {x, y, width: right - x, height: bottom - y} : null;
}
