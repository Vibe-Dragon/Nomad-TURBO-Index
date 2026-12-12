// Which articles a cluster still needs, and which dirent a resume may skip.
// No imports. The extractor and the tests both call these functions.
// A stored article is skipped before its cluster is opened.

const BITSET_CAP = 40000000;

export function direntNumber(value) {
  if (value === "" || value === null || value === undefined || typeof value === "boolean") return null;
  const n = typeof value === "number" ? value : Number(value);
  if (!Number.isInteger(n) || n < 0) return null;
  return n;
}

export function bitHas(bits, index) {
  const n = direntNumber(index);
  if (n === null || !bits) return false;
  if (typeof bits.has === "function") return Boolean(bits.has(n));
  if (typeof bits.length === "number") {
    const byte = n >> 3;
    if (byte < 0 || byte >= bits.length) return false;
    return (bits[byte] & (1 << (n & 7))) !== 0;
  }
  return false;
}

// prefix is the frozen path-order cursor. extra holds dirents past that cursor.
export function isStored(index, prefix, extra) {
  const n = direntNumber(index);
  if (n === null) return false;
  const frozen = direntNumber(prefix);
  if (frozen !== null && n <= frozen) return true;
  return bitHas(extra, n);
}

// Little-endian uint32 dirents. A missing file is an empty bitset.
export function bitsFromBytes(bytes) {
  const data = bytes && bytes.length ? Uint8Array.from(bytes) : new Uint8Array();
  const count = Math.floor(data.length / 4);
  if (!count) return new Uint8Array(0);
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  let max = 0;
  const values = new Uint32Array(count);
  for (let i = 0; i < count; i += 1) {
    const n = view.getUint32(i * 4, true);
    values[i] = n;
    if (n > max) max = n;
  }
  if (max > BITSET_CAP) return new Set(values);
  const bits = new Uint8Array((max >> 3) + 1);
  for (let i = 0; i < count; i += 1) {
    const n = values[i];
    bits[n >> 3] |= 1 << (n & 7);
  }
  return bits;
}

// One group per cluster that still has an unstored article.
// Clusters are in storage order. Articles inside a cluster stay in dirent order.
export function clusterReads(entries, prefix, extra) {
  const groups = new Map();
  for (const entry of entries || []) {
    if (!entry || isStored(entry.index, prefix, extra)) continue;
    const id = entry.cluster;
    let list = groups.get(id);
    if (!list) {
      list = [];
      groups.set(id, list);
    }
    list.push(entry);
  }
  const ids = [...groups.keys()].sort((a, b) => {
    const an = Number(a);
    const bn = Number(b);
    if (Number.isFinite(an) && Number.isFinite(bn) && an !== bn) return an - bn;
    const left = String(a);
    const right = String(b);
    if (left < right) return -1;
    if (left > right) return 1;
    return 0;
  });
  return ids.map((id) => ({
    cluster: id,
    articles: groups.get(id).slice().sort((a, b) => a.index - b.index),
  }));
}

export function articleSet(entries) {
  const paths = [];
  for (const entry of entries || []) {
    if (entry && entry.path != null) paths.push(String(entry.path));
  }
  paths.sort();
  return paths;
}

export function flattenReads(reads) {
  const out = [];
  for (const group of reads || []) {
    for (const article of group.articles || []) out.push(article);
  }
  return out;
}

// A trusted prefix is the frozen cursor. A path checkpoint continues at that
// path. A missing path does not start the file over.
export function resolvePrefix(spec, lookup) {
  const trusted = Boolean(spec && spec.trusted);
  const explicit = direntNumber(spec && spec.prefix);
  if (trusted) return { found: true, prefix: explicit };
  const path = spec && spec.path ? String(spec.path) : "";
  const dirent = direntNumber(spec && spec.dirent);
  if (!path) return { found: true, prefix: explicit !== null ? explicit : dirent };
  let got = null;
  try {
    got = typeof lookup === "function" ? lookup(path) : null;
  } catch {
    got = null;
  }
  const index = got == null ? null : direntNumber(got.index);
  if (index === null) return { found: false, prefix: null };
  if (dirent !== null && dirent !== index) {
    return { found: true, prefix: index, corrected: true };
  }
  return { found: true, prefix: index };
}
