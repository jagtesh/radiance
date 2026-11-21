// @ts-check

export const CARD_WIDTH = 144;
export const CARD_HEIGHT = 150;
export const COLUMN_PITCH = 190;
export const ROW_PITCH = 178;
const TREE_GAP = 72;

/** @typedef {{id: string, parentId: string|null, step: number, address: string, action?: string, independent?: boolean, treeId?: string, rootTitle?: string, incomingEdit?: import("./edge-notes.js").EdgeNote, pending?: boolean, failure?: string, thumbnailKey?: string, layerCount?: number}} CanvasNode */
/** @typedef {{id: string, x: number, y: number}} Placement */
/** @typedef {{x: number, y: number, width: number, height: number}} Rect */
/** @typedef {{node: CanvasNode, rootId: string, treeId: string, row: number, rowId: string, parentId: string|null, children: string[], x: number, y: number}} PositionedNode */
/** @typedef {{id: string, item: PositionedNode, first: PositionedNode, count: number, x: number, collapsed: boolean, operation?: CanvasNode}} CanvasCard */

/**
 * Pack whole trees in the order of their requested vertical positions. The
 * input order breaks ties and supplies default positions for unplaced trees.
 * @param {ReadonlyMap<string, {width: number, height: number}>} sizes
 * @param {Placement[]} [placements]
 */
export function positionTreeBands(sizes, placements = []) {
  const placementByTree = new Map(placements.map(placement => [placement.id, placement]));
  let defaultY = 0;
  const bands = [...sizes].map(([id, size]) => {
    const placement = placementByTree.get(id);
    const x = placement && Number.isFinite(placement.x) ? placement.x : 0;
    const y = placement && Number.isFinite(placement.y) ? placement.y : defaultY;
    defaultY = Math.max(defaultY, y + size.height + TREE_GAP);
    return {id, x, y, ...size};
  });
  bands.sort((a, b) => a.y - b.y);

  /** @type {Map<string, Rect>} */
  const trees = new Map();
  let nextY = -Infinity;
  for (const {id, x, y: requestedY, width, height} of bands) {
    const y = Math.max(requestedY, nextY);
    trees.set(id, {x, y, width, height});
    nextY = y + height + TREE_GAP;
  }
  return {trees, nextPlacement: {x: 0, y: Math.max(0, nextY)}};
}

/**
 * History arrives in creation order, with parents first. Allocate branch rows
 * as the history is read, then visit each branch and its descendants together.
 * @param {CanvasNode[]} nodes
 * @param {string} defaultTree
 * @param {Placement[]} [placements]
 */
export function layoutNodes(nodes, defaultTree, placements = []) {
  /** @type {Map<string, PositionedNode>} */
  const byId = new Map();
  /** @type {Map<string, {rootRows: string[], width: number}>} */
  const groups = new Map();
  /** @type {Map<string, string[]>} */
  const childRows = new Map();
  const continuedParents = new Set();

  for (const node of nodes) {
    const treeId = node.treeId ?? defaultTree;
    let group = groups.get(treeId);
    if (!group) {
      group = {rootRows: [], width: 0};
      groups.set(treeId, group);
    }
    const source = node.parentId ? byId.get(node.parentId) : undefined;
    const parent = !node.independent && source?.treeId === treeId ? source : undefined;
    const continuesRow = parent && node.action !== "fork" && !continuedParents.has(parent.node.id);
    if (continuesRow) {
      continuedParents.add(parent.node.id);
    } else {
      const siblings = parent ? /** @type {string[]} */ (childRows.get(parent.rowId)) : group.rootRows;
      siblings.push(node.id);
      childRows.set(node.id, []);
    }
    const x = parent ? parent.x + Math.max(1, node.step - parent.node.step) * COLUMN_PITCH : 0;
    const item = {
      node, treeId, row: 0, rowId: continuesRow ? parent.rowId : node.id, x, y: 0,
      rootId: parent?.rootId ?? node.id,
      parentId: parent?.node.id ?? null,
      children: /** @type {string[]} */ ([]),
    };
    parent?.children.push(node.id);
    group.width = Math.max(group.width, x + CARD_WIDTH);
    byId.set(node.id, item);
  }

  /** @type {Map<string, number>} */
  const rowById = new Map();
  /** @type {Map<string, {width: number, height: number}>} */
  const sizes = new Map();
  for (const [id, group] of groups) {
    // An explicit stack supports deep fork histories without call-stack limits.
    const remaining = group.rootRows.slice().reverse();
    let row = 0;
    while (remaining.length) {
      const rowId = /** @type {string} */ (remaining.pop());
      rowById.set(rowId, row++);
      const children = /** @type {string[]} */ (childRows.get(rowId));
      for (let index = children.length - 1; index >= 0; index--) {
        remaining.push(children[index]);
      }
    }
    sizes.set(id, {width: group.width, height: (row - 1) * ROW_PITCH + CARD_HEIGHT});
  }

  const {trees, nextPlacement} = positionTreeBands(sizes, placements);
  for (const item of byId.values()) {
    const tree = /** @type {Rect} */ (trees.get(item.treeId));
    item.row = /** @type {number} */ (rowById.get(item.rowId));
    item.x += tree.x;
    item.y = tree.y + item.row * ROW_PITCH;
  }
  return {byId, trees, sizes, nextPlacement};
}

/** @param {PositionedNode} item @param {Map<string, PositionedNode>} byId */
export function isForkPoint(item, byId) {
  return item.children.length > 1 ||
    item.children.some(id => byId.get(id)?.row !== item.row);
}

/**
 * Map a collapsed row's revisions to its origin, using its latest completed
 * step as the visible face and hiding every descendant row.
 * @param {Map<string, PositionedNode>} byId
 * @param {ReadonlySet<string>} collapsedRows
 */
export function displayCards(byId, collapsedRows) {
  /** @type {CanvasCard[]} */
  const cards = [];
  /** @type {Map<string, CanvasCard>} */
  const forNode = new Map();
  for (const item of byId.values()) {
    if (item.parentId) {
      const parentCard = forNode.get(item.parentId);
      if (!parentCard || (parentCard.collapsed && parentCard.first.rowId !== item.rowId)) continue;
    }
    const collapsed = collapsedRows.has(item.rowId);
    const available = !item.node.pending && !item.node.failure;
    let card = collapsed ? forNode.get(item.rowId) : undefined;
    if (!card) {
      card = {id: item.node.id, first: item, item, count: 0, x: item.x, collapsed};
      cards.push(card);
    }
    if (available) {
      card.item = item;
      card.count++;
    } else {
      card.operation = item.node;
    }
    forNode.set(item.node.id, card);
  }
  return {cards, forNode};
}

/**
 * @param {Map<string, PositionedNode>} byId
 * @param {Iterable<string>} rowIds
 */
export function subtreeRows(byId, rowIds) {
  const rows = new Set(rowIds);
  for (const item of byId.values()) {
    const parent = item.parentId ? byId.get(item.parentId) : undefined;
    if (parent && rows.has(parent.rowId)) rows.add(item.rowId);
  }
  return rows;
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
