import {
  articleSet,
  bitsFromBytes,
  clusterReads,
  flattenReads,
  isStored,
  resolvePrefix,
} from "/zim-order.mjs";

function assertEqual(actual, expected, label) {
  const left = JSON.stringify(actual);
  const right = JSON.stringify(expected);
  if (left !== right) throw new Error(`${label}: ${left} != ${right}`);
}

function pendingSet(entries, prefix, extra) {
  return articleSet(entries.filter((entry) => !isStored(entry.index, prefix, extra)));
}

function checkReads(entries, prefix, extra, label) {
  const reads = clusterReads(entries, prefix, extra);
  const ids = reads.map((group) => group.cluster);
  if (new Set(ids).size !== ids.length) throw new Error(`${label}: a cluster was read twice`);
  for (let i = 1; i < ids.length; i += 1) {
    const prev = Number(ids[i - 1]);
    const here = Number(ids[i]);
    if (Number.isFinite(prev) && Number.isFinite(here) && here < prev) {
      throw new Error(`${label}: clusters are out of order`);
    }
  }
  for (const group of reads) {
    for (let i = 1; i < group.articles.length; i += 1) {
      if (group.articles[i].index < group.articles[i - 1].index) {
        throw new Error(`${label}: articles inside a cluster are out of order`);
      }
    }
    if (group.articles.some((article) => isStored(article.index, prefix, extra))) {
      throw new Error(`${label}: a stored article was read`);
    }
  }
  assertEqual(articleSet(flattenReads(reads)), pendingSet(entries, prefix, extra), label);
  return reads;
}

const sequential = [
  { index: 0, cluster: 0, path: "A" },
  { index: 1, cluster: 0, path: "B" },
  { index: 2, cluster: 1, path: "C" },
];
const tiny = [{ index: 0, cluster: 7, path: "Only" }];
const scrambled = [
  { index: 0, cluster: 5, path: "P0" },
  { index: 1, cluster: 0, path: "P1" },
  { index: 2, cluster: 0, path: "P2" },
];

assertEqual(pendingSet(sequential, null, null), articleSet(sequential), "sequential set");
assertEqual(pendingSet(tiny, null, null), articleSet(tiny), "tiny set");
assertEqual(pendingSet(scrambled, null, null), articleSet(scrambled), "scrambled set");

const sequentialReads = checkReads(sequential, null, null, "sequential");
if (sequentialReads.map((group) => group.cluster).join(",") !== "0,1") {
  throw new Error("a path-sequential archive did not keep cluster order");
}
checkReads(tiny, null, null, "tiny");

const scrambledReads = checkReads(scrambled, null, null, "scrambled");
assertEqual(
  scrambledReads.map((group) => group.articles.map((article) => article.path)),
  [["P1", "P2"], ["P0"]],
  "scrambled cluster order",
);
if (scrambledReads.flatMap((group) => group.articles).map((article) => article.path).join(",") === "P0,P1,P2") {
  throw new Error("cluster order collapsed to path order");
}

const prefixReads = checkReads(scrambled, 0, null, "prefix");
assertEqual(prefixReads.map((group) => group.cluster), [0], "stored cluster omitted");
assertEqual(prefixReads[0].articles.map((article) => article.path), ["P1", "P2"], "unstored articles kept");

const extra = new Set([1]);
const extraReads = checkReads(scrambled, null, extra, "bitset");
assertEqual(
  extraReads.flatMap((group) => group.articles).map((article) => article.path),
  ["P2", "P0"],
  "bitset skips the stored article only",
);

const packed = new Uint8Array(8);
const view = new DataView(packed.buffer);
view.setUint32(0, 2, true);
view.setUint32(4, 2, true);
const bits = bitsFromBytes(packed);
if (!isStored(2, null, bits) || isStored(0, null, bits) || isStored(1, null, bits)) {
  throw new Error("dirent bitset did not mark the stored article");
}
if (!isStored(0, 0, null) || isStored(1, 0, null)) {
  throw new Error("prefix skip included an unstored article or missed a stored one");
}

const matched = resolvePrefix({ path: "P1", dirent: 1 }, (path) => (path === "P1" ? { index: 1 } : null));
if (!matched.found || matched.prefix !== 1) throw new Error("a matching path and dirent did not stay the prefix");
const corrected = resolvePrefix({ path: "P0", dirent: 5 }, () => ({ index: 0 }));
if (!corrected.found || corrected.prefix !== 0 || !corrected.corrected) {
  throw new Error("a path checkpoint did not continue at the path");
}
const missing = resolvePrefix({ path: "missing", dirent: 1 }, () => null);
if (missing.found) throw new Error("a missing path was treated as the start of the file");
const trusted = resolvePrefix(
  { path: "Later", dirent: 9, prefix: 3, trusted: true },
  () => ({ index: 9 }),
);
if (!trusted.found || trusted.prefix !== 3) throw new Error("a trusted prefix followed the later path");
const pathOnly = resolvePrefix({ path: "Only" }, () => ({ index: 4 }));
if (!pathOnly.found || pathOnly.prefix !== 4) throw new Error("a path-only checkpoint did not continue");
const fresh = resolvePrefix({}, () => { throw new Error("lookup"); });
if (!fresh.found || fresh.prefix !== null) throw new Error("a new file did not start at the first article");

console.log("zim-order ok");
