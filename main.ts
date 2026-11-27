// png-squeeze-01, third entry: a lossless 1280x720 RGBA screenshot
// re-encoder that spends its whole wall budget on the DEFLATE stream.
//
// The pipeline, in the order it runs per image:
//
//   shapes — every colour form the pixels admit (palette in three
//     orderings, plain grey, grey+alpha, RGB, RGBA, plus a tRNS key
//     when one transparent value covers all see-through pixels);
//   rows — one of the five PNG filters per row, picked per image by
//     fixed choice, by a signed-sum / distinct-pairs score computed
//     for all five filters in a single sweep, or — for grey only —
//     by the real zlib cost of each filter against the last 32 KiB;
//   bits — a hand-built DEFLATE: a shortest-path parse where every
//     match length keeps the nearest distance that reaches it (so a
//     short near match can beat a long far one), priced by Huffman
//     tables refitted from the previous parse, with the number of
//     refit passes decided per stream by counted work, never by the
//     clock; the token stream is then cut greedily where a fresh
//     table pays for itself, and each block is written dynamic or
//     fixed, whichever is shorter.
//
// Work is budgeted by counting operations, so two runs on the same
// input produce byte-identical output. Only Node built-ins are used.
import { inflateSync as inflate, deflateSync as deflate } from 'node:zlib';
import { mkdirSync as mkdir, readdirSync as readdir, readFileSync as readFile, writeFileSync as writeFile } from 'node:fs';
import { join as joinPath } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const W = 1280;
const H = 720;

// Chain depth by stream size, and the work budget (counted operations)
// that decides whether a stream earns a refit pass. The chain starts
// at the size default; after the first stretch, a stream whose counted
// work says its matches run long (deep chains pay) switches to a
// deeper chain for the rest and skips refits, while a cheap stream
// keeps the shallow chain and earns a refit pass per stretch.
function chainFor(n) {
  if (n <= 1048576) return 256;
  if (n <= 3145728) return 192;
  return 128;
}
function deepChainFor(n) {
  if (n <= 3145728) return 512;
  return 256;
}
const WORK_CAP = 600000000;

// ---------- DEFLATE alphabets (RFC 1951) ----------

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXT = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXT = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

const LEN_SYM = new Uint16Array(259);
const LEN_EX = new Uint8Array(259);
for (let k = 0; k < 29; k++) {
  const hi = k === 28 ? 259 : LEN_BASE[k + 1];
  for (let L = LEN_BASE[k]; L < hi; L++) {
    LEN_SYM[L] = 257 + k;
    LEN_EX[L] = LEN_EXT[k];
  }
}
const DIST_SYM = new Uint8Array(32769);
const DIST_EX = new Uint8Array(32769);
for (let k = 0; k < 30; k++) {
  const hi = k === 29 ? 32769 : DIST_BASE[k + 1];
  for (let d = DIST_BASE[k]; d < hi; d++) {
    DIST_SYM[d] = k;
    DIST_EX[d] = DIST_EXT[k];
  }
}

// ---------- checksums ----------

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crcOf(buf, from, to) {
  let c = -1;
  for (let i = from; i < to; i++) c = CRC_TABLE[(c ^ buf[i]) & 255] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function adlerOf(d) {
  const MOD = 65521;
  let a = 1;
  let b = 0;
  let i = 0;
  const n = d.length;
  while (i < n) {
    const stop = Math.min(n, i + 5552);
    let x = a;
    let y = b;
    for (; i < stop; i++) {
      x += d[i];
      y += x;
    }
    a = x % MOD;
    b = y % MOD;
  }
  return ((b << 16) | a) >>> 0;
}

// ---------- bit output, LSB-first ----------

class BitOut {
  constructor(cap) {
    this.buf = new Uint8Array(cap);
    this.pos = 0;
    this.acc = 0;
    this.nbits = 0;
  }
  put(v, n) {
    this.acc |= (v & ((1 << n) - 1)) << this.nbits;
    this.nbits += n;
    while (this.nbits >= 8) {
      this.buf[this.pos++] = this.acc & 255;
      this.acc >>>= 8;
      this.nbits -= 8;
    }
  }
  putSym(code, len) {
    let rev = 0;
    let c = code;
    for (let i = 0; i < len; i++) {
      rev = (rev << 1) | (c & 1);
      c >>>= 1;
    }
    this.put(rev, len);
  }
  flush() {
    if (this.nbits > 0) {
      this.buf[this.pos++] = this.acc & 255;
      this.acc = 0;
      this.nbits = 0;
    }
  }
  bytes() {
    return this.buf.subarray(0, this.pos);
  }
}

// ---------- Huffman lengths by package-merge ----------

// Length-limited optimal lengths: rounds of pairing neighbouring
// packages, merged back with the singletons, always sorted by weight.
// A symbol's length is its final package count minus one. A single
// present symbol takes length 1 alongside a dummy length-1 symbol so
// the code stays complete.
function packageLengths(freq, cap) {
  const n = freq.length;
  const out = new Uint8Array(n);
  const live = [];
  for (let s = 0; s < n; s++) if (freq[s] > 0) live.push(s);
  if (live.length === 0) return out;
  if (live.length === 1) {
    out[live[0]] = 1;
    out[live[0] === 0 ? 1 : 0] = 1;
    return out;
  }
  live.sort((a, b) => freq[a] - freq[b] || a - b);
  let pools = live.map((s) => ({ w: freq[s], members: [s] }));
  for (let round = 0; round < cap; round++) {
    const pairs = [];
    for (let i = 0; i + 1 < pools.length; i += 2) {
      pairs.push({ w: pools[i].w + pools[i + 1].w, members: pools[i].members.concat(pools[i + 1].members) });
    }
    const singles = live.map((s) => ({ w: freq[s], members: [s] }));
    const merged = [];
    let p = 0;
    let q = 0;
    while (p < pairs.length && q < singles.length) {
      if (pairs[p].w <= singles[q].w) merged.push(pairs[p++]);
      else merged.push(singles[q++]);
    }
    while (p < pairs.length) merged.push(pairs[p++]);
    while (q < singles.length) merged.push(singles[q++]);
    pools = merged;
  }
  const hits = new Int32Array(n);
  for (const pool of pools) for (const s of pool.members) hits[s]++;
  for (const s of live) out[s] = Math.max(1, hits[s] - 1);
  return out;
}

// Canonical Huffman codes from lengths: shorter codes first, then by
// symbol order, codes assigned in increasing order within a length.
function canonCodes(lens) {
  const n = lens.length;
  const count = new Int32Array(16);
  for (let s = 0; s < n; s++) count[lens[s]]++;
  count[0] = 0;
  const next = new Int32Array(16);
  let code = 0;
  for (let b = 1; b <= 15; b++) {
    code = (code + count[b - 1]) << 1;
    next[b] = code;
  }
  const table = new Uint32Array(n);
  for (let s = 0; s < n; s++) {
    const l = lens[s];
    if (l > 0) table[s] = next[l]++;
  }
  return table;
}

const FIX_LIT_LEN = (() => {
  const lens = new Uint8Array(288);
  for (let i = 0; i < 144; i++) lens[i] = 8;
  for (let i = 144; i < 256; i++) lens[i] = 9;
  for (let i = 256; i < 280; i++) lens[i] = 7;
  for (let i = 280; i < 288; i++) lens[i] = 8;
  return lens;
})();
const FIX_DIST_LEN = new Uint8Array(32).fill(5);

function fixedLens() {
  return { lit: FIX_LIT_LEN, dist: FIX_DIST_LEN };
}

// ---------- match finding: 3-byte hash chains ----------

// Counted work (chain steps + DP length trials) decides refit passes.
// It depends only on the input bytes, never on timing.
const WORK = { steps: 0, trials: 0 };

function hash3(buf, at) {
  return ((buf[at] << 10) ^ (buf[at + 1] << 5) ^ buf[at + 2]) & 0x7fff;
}

function makeMatcher(n) {
  return { head: new Int32Array(32768).fill(-1), prev: new Int32Array(n) };
}

function chainLink(m, buf, at) {
  const h = hash3(buf, at);
  m.prev[at] = m.head[h];
  m.head[h] = at;
}

// How far two positions agree, four bytes at a time.
function runLen(buf, a, b, cap) {
  let l = 0;
  const quadEnd = cap - 3;
  while (l < quadEnd) {
    if (buf[a + l] !== buf[b + l]) return l;
    if (buf[a + l + 1] !== buf[b + l + 1]) return l + 1;
    if (buf[a + l + 2] !== buf[b + l + 2]) return l + 2;
    if (buf[a + l + 3] !== buf[b + l + 3]) return l + 3;
    l = l + 4;
  }
  for (; l < cap; l++) if (buf[a + l] !== buf[b + l]) break;
  return l;
}

// Scratch for one match search: the longest length and its distance.
// `near[m]` is the closest distance of a match reaching length m; the
// caller owns that buffer and it is refilled on every call. Candidates
// walk most-recent-first, so the first candidate reaching a length is
// the nearest one at that length, and a later candidate can only fill
// lengths beyond the best so far.
const FOUND = { len: 0, dist: 0 };

function findMatch(buf, at, end, m, cap, goodEnough, near) {
  if (at + 3 > end) {
    FOUND.len = 0;
    FOUND.dist = 0;
    return 0;
  }
  let bestLen = 2;
  let bestDist = 0;
  near.fill(0);
  let filled = 2;
  let cand = m.head[hash3(buf, at)];
  while (cand >= at) cand = m.prev[cand];
  const limit = Math.min(258, end - at);
  let steps = 0;
  while (cand >= 0 && at - cand <= 32768 && steps < cap) {
    steps++;
    WORK.steps++;
    if (buf[cand + bestLen] === buf[at + bestLen]) {
      const l = runLen(buf, cand, at, limit);
      if (l > bestLen) {
        const dist = at - cand;
        for (let x = filled + 1; x <= l; x++) near[x] = dist;
        filled = l;
        bestLen = l;
        bestDist = dist;
        if (l >= limit || l >= goodEnough) break;
      }
    }
    cand = m.prev[cand];
  }
  if (bestLen < 3) {
    FOUND.len = 0;
    FOUND.dist = 0;
    return 0;
  }
  FOUND.len = bestLen;
  FOUND.dist = bestDist;
  return bestLen;
}

// Bit prices for the DP from one pair of Huffman tables. A symbol the
// previous parse never used costs 15 bits, not zero: taking it would
// force the new table to give it a real long code, so a zero price
// would send the DP chasing symbols that are not actually free.
function priceFrom(litLen, distLen) {
  const litCost = new Float64Array(256);
  for (let s = 0; s < 256; s++) litCost[s] = litLen[s] || 15;
  const lenCost = new Float64Array(259);
  for (let L = 3; L <= 258; L++) lenCost[L] = (litLen[LEN_SYM[L]] || 15) + LEN_EX[L];
  const distCost = new Float64Array(32769);
  distCost[0] = Infinity;
  for (let d = 1; d <= 32768; d++) distCost[d] = (distLen[DIST_SYM[d]] || 15) + DIST_EX[d];
  return { litCost, lenCost, distCost };
}

// ---------- shortest-path parse of one stretch ----------

// cost[i] is the cheapest bit price of the stretch's first i bytes;
// back / stepLen / stepDist remember the winning step into each
// position. A match step tries every length the search found, each
// at its own closest distance, so the DP — not a greedy rule —
// picks the cheapest way through. Long runs of one byte shortcut
// straight to the (258, distance 1) match, which no other step can
// beat.
function parseStretch(buf, from, to, m, cap, litCost, lenCost, distCost, runOf, nearBuf) {
  const n = to - from;
  const cost = new Float64Array(n + 1).fill(Infinity);
  const back = new Int32Array(n + 1);
  const stepLen = new Int16Array(n + 1);
  const stepDist = new Int32Array(n + 1);
  cost[0] = 0;
  for (let i = 0; i < n; i++) {
    const c = cost[i];
    const at = from + i;
    if (c !== Infinity && runOf !== null && at > 0 && buf[at - 1] === buf[at] && runOf[at] >= 258 && i + 258 <= n) {
      const jump = c + lenCost[258] + distCost[1];
      if (jump < cost[i + 258]) {
        cost[i + 258] = jump;
        back[i + 258] = i;
        stepLen[i + 258] = 258;
        stepDist[i + 258] = 1;
      }
      for (let k = 0; k < 258; k++) chainLink(m, buf, at + k);
      i += 257;
      continue;
    }
    if (c !== Infinity && i + 3 <= n) {
      const L = findMatch(buf, at, to, m, cap, 258, nearBuf);
      if (L >= 3) {
        for (let len = 3; len <= L; len++) {
          WORK.trials++;
          const j = i + len;
          const v = c + lenCost[len] + distCost[nearBuf[len]];
          if (v < cost[j]) {
            cost[j] = v;
            back[j] = i;
            stepLen[j] = len;
            stepDist[j] = nearBuf[len];
          }
        }
      }
    }
    chainLink(m, buf, at);
    if (c === Infinity) continue;
    const nc = c + litCost[buf[at]];
    if (nc < cost[i + 1]) {
      cost[i + 1] = nc;
      back[i + 1] = i;
      stepLen[i + 1] = 0;
    }
  }
  const toks = [];
  const litFreq = new Float64Array(288);
  const distFreq = new Float64Array(32);
  let j = n;
  const rev = [];
  while (j > 0) {
    const p = back[j];
    if (stepLen[j] === 0) rev.push({ lit: buf[from + p] });
    else rev.push({ len: stepLen[j], dist: stepDist[j] });
    j = p;
  }
  rev.reverse();
  for (const s of rev) {
    toks.push(s);
    if (s.lit !== undefined) litFreq[s.lit]++;
    else {
      litFreq[LEN_SYM[s.len]]++;
      distFreq[DIST_SYM[s.dist]]++;
    }
  }
  litFreq[256]++;
  return { toks, litF: litFreq, distF: distFreq, bits: cost[n] };
}

// ---------- cutting the token stream into blocks ----------

function sliceFreq(toks, a, b) {
  const litFreq = new Float64Array(288);
  const distFreq = new Float64Array(32);
  for (let i = a; i < b; i++) {
    const s = toks[i];
    if (s.lit !== undefined) litFreq[s.lit]++;
    else {
      litFreq[LEN_SYM[s.len]]++;
      distFreq[DIST_SYM[s.dist]]++;
    }
  }
  litFreq[256]++;
  if (distFreq[0] === 0) distFreq[0] = 1;
  if (distFreq[1] === 0) distFreq[1] = 1;
  return { litF: litFreq, distF: distFreq };
}

// Prefix frequencies over the token stream, one snapshot every 64
// tokens. A segment's frequencies are then two snapshot subtractions
// plus at most 128 tokens read directly at the edges, so pricing a
// cut costs hundreds of operations instead of a walk over the segment.
function buildGrid(toks) {
  const step = 64;
  const total = toks.length;
  const nSnap = Math.floor(total / step) + 1;
  const litSnaps = new Array(nSnap);
  const distSnaps = new Array(nSnap);
  const litRun = new Uint32Array(288);
  const distRun = new Uint32Array(30);
  litSnaps[0] = litRun.slice();
  distSnaps[0] = distRun.slice();
  const absorb = (s) => {
    if (s.lit !== undefined) litRun[s.lit]++;
    else {
      litRun[LEN_SYM[s.len]]++;
      distRun[DIST_SYM[s.dist]]++;
    }
  };
  for (let j = 1; j < nSnap; j++) {
    const lo = (j - 1) * step;
    const hi = Math.min(j * step, total);
    for (let i = lo; i < hi; i++) absorb(toks[i]);
    litSnaps[j] = litRun.slice();
    distSnaps[j] = distRun.slice();
  }
  return { snapLit: litSnaps, snapDist: distSnaps, CELL: step };
}

const SEG_LIT = new Uint32Array(288);
const SEG_DIST = new Uint32Array(32);

// Entropy price of toks[a..b) plus one dynamic header (Huffman runs
// within about a bit a symbol of entropy, and the bias is shared, so
// the ranking of cuts is preserved). Counts land in reused scratch.
function segPrice(grid, toks, a, b) {
  SEG_LIT.fill(0);
  SEG_DIST.fill(0);
  const cell = grid.CELL;
  const loSnap = Math.ceil(a / cell);
  const hiSnap = Math.floor(b / cell);
  const countOne = (s) => {
    if (s.lit !== undefined) SEG_LIT[s.lit]++;
    else {
      SEG_LIT[LEN_SYM[s.len]]++;
      SEG_DIST[DIST_SYM[s.dist]]++;
    }
  };
  if (loSnap > hiSnap) {
    for (let i = a; i < b; i++) countOne(toks[i]);
  } else {
    const lo = grid.snapLit[loSnap];
    const hi = grid.snapLit[hiSnap];
    for (let s = 0; s < 288; s++) SEG_LIT[s] = hi[s] - lo[s];
    const loD = grid.snapDist[loSnap];
    const hiD = grid.snapDist[hiSnap];
    for (let s = 0; s < 30; s++) SEG_DIST[s] = hiD[s] - loD[s];
    for (let i = a; i < loSnap * cell; i++) countOne(toks[i]);
    for (let i = hiSnap * cell; i < b; i++) countOne(toks[i]);
  }
  SEG_LIT[256]++;
  if (SEG_DIST[0] === 0) SEG_DIST[0] = 1;
  if (SEG_DIST[1] === 0) SEG_DIST[1] = 1;
  let bits = 0;
  let litTot = 0;
  for (let s = 0; s < 288; s++) litTot += SEG_LIT[s];
  for (let s = 0; s < 288; s++) {
    const q = SEG_LIT[s];
    if (q > 0) bits += q * Math.log2(litTot / q);
  }
  let distTot = 0;
  for (let s = 0; s < 30; s++) distTot += SEG_DIST[s];
  for (let s = 0; s < 30; s++) {
    const q = SEG_DIST[s];
    if (q > 0) bits += q * Math.log2(distTot / q);
  }
  return bits + 600;
}

// Greedy block cutting: each block remembers its best split; split
// the block whose split saves the most, until no split saves anything
// or the block budget is spent. A split only pays when the two halves'
// tables fit their halves well enough to cover a fresh header.
function cutBlocks(toks, maxBlocks) {
  const grid = buildGrid(toks);
  const total = toks.length;
  const bestSplit = (a, b) => {
    if (b - a < 128) return { gain: 0, at: -1 };
    const whole = segPrice(grid, toks, a, b);
    let topGain = 0;
    let topAt = -1;
    for (let p = a + 64; p + 64 <= b; p += 64) {
      const gain = whole - segPrice(grid, toks, a, p) - segPrice(grid, toks, p, b);
      if (gain > topGain) {
        topGain = gain;
        topAt = p;
      }
    }
    return { gain: topGain, at: topAt };
  };
  const first = bestSplit(0, total);
  const blocks = [{ a: 0, b: total, gain: first.gain, at: first.at }];
  for (;;) {
    if (blocks.length >= maxBlocks) break;
    let splitIdx = -1;
    let splitGain = 0;
    for (let i = 0; i < blocks.length; i++) {
      if (blocks[i].gain > splitGain) {
        splitGain = blocks[i].gain;
        splitIdx = i;
      }
    }
    if (splitIdx < 0) break;
    const blk = blocks[splitIdx];
    const left = bestSplit(blk.a, blk.at);
    const right = bestSplit(blk.at, blk.b);
    blocks.splice(splitIdx, 1,
      { a: blk.a, b: blk.at, gain: left.gain, at: left.at },
      { a: blk.at, b: blk.b, gain: right.gain, at: right.at });
  }
  return blocks.map((blk) => [blk.a, blk.b]);
}

// ---------- writing blocks ----------

const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// Run-length tokens for a pair of Huffman length tables, as
// [symbol, extra value, extra bits]. The header-size estimate and the
// header writer share this one routine, so they cannot drift apart.
function codeLenTokens(litLen, distLen) {
  const trimLit = (n) => {
    while (n > 257 && litLen[n - 1] === 0) n--;
    return n;
  };
  const trimDist = (n) => {
    while (n > 1 && distLen[n - 1] === 0) n--;
    return n;
  };
  const hlit = trimLit(286);
  const hdist = trimDist(30);
  const all = new Uint8Array(hlit + hdist);
  for (let s = 0; s < hlit; s++) all[s] = litLen[s];
  for (let s = 0; s < hdist; s++) all[hlit + s] = distLen[s];
  const toks = [];
  const emitZeros = (run) => {
    let left = run;
    for (; left >= 11;) {
      const chunk = left > 138 ? 138 : left;
      toks.push([18, chunk - 11, 7]);
      left -= chunk;
    }
    if (left >= 3) {
      toks.push([17, left - 3, 3]);
      left = 0;
    }
    for (; left > 0; left--) toks.push([0, 0, 0]);
  };
  const emitRepeats = (v, run) => {
    toks.push([v, 0, 0]);
    let left = run - 1;
    for (; left >= 3;) {
      const chunk = left > 6 ? 6 : left;
      toks.push([16, chunk - 3, 2]);
      left -= chunk;
    }
    for (; left > 0; left--) toks.push([v, 0, 0]);
  };
  for (let i = 0; i < all.length;) {
    const v = all[i];
    let run = 1;
    while (i + run < all.length && all[i + run] === v) run++;
    if (v === 0) emitZeros(run);
    else emitRepeats(v, run);
    i += run;
  }
  return { toks, hlit, hdist };
}

function headerBitCount(litLen, distLen) {
  const { toks, hlit, hdist } = codeLenTokens(litLen, distLen);
  const clFreq = new Float64Array(19);
  for (const t of toks) clFreq[t[0]]++;
  const clLen = packageLengths(clFreq, 7);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  let bits = 3 + 5 + 5 + 4 + 3 * hclen;
  for (const t of toks) bits += clLen[t[0]] + t[2];
  return bits;
}

function writeDynamic(w, toks, litLen, distLen, last) {
  const litCodes = canonCodes(litLen);
  const distCodes = canonCodes(distLen);
  const { toks: clToks, hlit, hdist } = codeLenTokens(litLen, distLen);
  const clFreq = new Float64Array(19);
  for (const t of clToks) clFreq[t[0]]++;
  const clLen = packageLengths(clFreq, 7);
  const clCodes = canonCodes(clLen);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  w.put(last ? 1 : 0, 1);
  w.put(2, 2);
  w.put(hlit - 257, 5);
  w.put(hdist - 1, 5);
  w.put(hclen - 4, 4);
  for (let k = 0; k < hclen; k++) w.put(clLen[CL_ORDER[k]], 3);
  for (const t of clToks) {
    w.putSym(clCodes[t[0]], clLen[t[0]]);
    if (t[2] > 0) w.put(t[1], t[2]);
  }
  for (const s of toks) {
    if (s.lit !== undefined) w.putSym(litCodes[s.lit], litLen[s.lit]);
    else {
      const ls = LEN_SYM[s.len];
      w.putSym(litCodes[ls], litLen[ls]);
      if (LEN_EX[s.len] > 0) w.put(s.len - LEN_BASE[ls - 257], LEN_EX[s.len]);
      const ds = DIST_SYM[s.dist];
      w.putSym(distCodes[ds], distLen[ds]);
      if (DIST_EX[s.dist] > 0) w.put(s.dist - DIST_BASE[ds], DIST_EX[s.dist]);
    }
  }
  w.putSym(litCodes[256], litLen[256]);
}

function writeFixed(w, toks, last) {
  const litCodes = canonCodes(FIX_LIT_LEN);
  const distCodes = canonCodes(FIX_DIST_LEN);
  w.put(last ? 1 : 0, 1);
  w.put(1, 2);
  for (const s of toks) {
    if (s.lit !== undefined) w.putSym(litCodes[s.lit], FIX_LIT_LEN[s.lit]);
    else {
      const ls = LEN_SYM[s.len];
      w.putSym(litCodes[ls], FIX_LIT_LEN[ls]);
      if (LEN_EX[s.len] > 0) w.put(s.len - LEN_BASE[ls - 257], LEN_EX[s.len]);
      const ds = DIST_SYM[s.dist];
      w.putSym(distCodes[ds], FIX_DIST_LEN[ds]);
      if (DIST_EX[s.dist] > 0) w.put(s.dist - DIST_BASE[ds], DIST_EX[s.dist]);
    }
  }
  w.putSym(litCodes[256], FIX_LIT_LEN[256]);
}

function symBitCount(f, litLen, distLen) {
  let bits = 0;
  for (let s = 0; s < 288; s++) if (f.litF[s] > 0) bits += f.litF[s] * litLen[s];
  for (let s = 0; s < 32; s++) if (f.distF[s] > 0) bits += f.distF[s] * distLen[s];
  return bits;
}

// The whole filtered stream as one zlib stream. The stream is parsed
// in 128 KiB stretches; each stretch is priced first by the table the
// previous stretch implied. A second parse, priced by the table the
// first parse implied, runs where the running average of counted
// work says the stream can afford it — tiny streams always, big
// streams while their average stays cheap; a costly average instead
// deepens the chain, since costly stretches mean long matches. The
// chains are rewound to the stretch start before a second parse, so
// it sees the same matches the first did, only better priced.
function deflateStream(data) {
  let chain = chainFor(data.length);
  const m = makeMatcher(data.length);
  const runOf = new Uint16Array(data.length + 1);
  for (let i = data.length - 1; i >= 0; i--) {
    runOf[i] = i + 1 < data.length && data[i] === data[i + 1] ? Math.min(258, runOf[i + 1] + 1) : 1;
  }
  const nearBuf = new Int32Array(259);
  let lens = fixedLens();
  const allToks = [];
  const CHUNK = 131072;
  const nChunks = Math.ceil(data.length / CHUNK);
  // Tiny streams always earn the refit pass. Big streams are judged
  // stretch by stretch, from the running average of counted work:
  // a cheap average earns a refit pass on the next stretch, and an
  // average above 20M operations a stretch means long matches, so
  // the chain deepens for the rest (one way). The top of a
  // screenshot parses cheaply, so a single early stretch must never
  // lock the whole stream in.
  let deep = false;
  let sumWork = 0;
  let nWork = 0;
  const tiny = data.length <= 1048576;
  for (let bs = 0, ci = 0; bs < data.length; bs += CHUNK, ci++) {
    const be = Math.min(data.length, bs + CHUNK);
    const headSnap = m.head.slice();
    const prevSnap = m.prev.slice(bs, be);
    const workBefore = WORK.steps + WORK.trials;
    const p1 = priceFrom(lens.lit, lens.dist);
    let r = parseStretch(data, bs, be, m, chain, p1.litCost, p1.lenCost, p1.distCost, runOf, nearBuf);
    const chunkWork = WORK.steps + WORK.trials - workBefore;
    sumWork += chunkWork;
    nWork++;
    const avgWork = sumWork / nWork;
    if (!tiny && !deep && avgWork > 20000000) {
      chain = deepChainFor(data.length);
      deep = true;
    }
    const wantRefit = tiny || avgWork * nChunks <= WORK_CAP;
    if (wantRefit) {
      m.head.set(headSnap);
      m.prev.set(prevSnap, bs);
      const fitted = { lit: packageLengths(r.litF, 15), dist: packageLengths(r.distF, 15) };
      const p2 = priceFrom(fitted.lit, fitted.dist);
      r = parseStretch(data, bs, be, m, chain, p2.litCost, p2.lenCost, p2.distCost, runOf, nearBuf);
      // The next stretch is priced by the table the second parse
      // implied, not the first: the first parse's table already
      // proved a worse fit for this stretch's tokens.
      lens = { lit: packageLengths(r.litF, 15), dist: packageLengths(r.distF, 15) };
    } else {
      lens = { lit: packageLengths(r.litF, 15), dist: packageLengths(r.distF, 15) };
    }
    for (const s of r.toks) allToks.push(s);
  }
  const parts = cutBlocks(allToks, 20);
  const w = new BitOut(data.length + 1024);
  w.put(0x78, 8);
  w.put(0xda, 8);
  for (let pi = 0; pi < parts.length; pi++) {
    const [a, b] = parts[pi];
    const seg = allToks.slice(a, b);
    const freq = sliceFreq(allToks, a, b);
    const litLen = packageLengths(freq.litF, 15);
    const distLen = packageLengths(freq.distF, 15);
    const dynBits = symBitCount(freq, litLen, distLen) + headerBitCount(litLen, distLen);
    const fixBits = symBitCount(freq, FIX_LIT_LEN, FIX_DIST_LEN) + 3;
    const last = pi === parts.length - 1;
    if (fixBits < dynBits) writeFixed(w, seg, last);
    else writeDynamic(w, seg, litLen, distLen, last);
  }
  w.flush();
  const body = w.bytes();
  const out = new Uint8Array(body.length + 4);
  out.set(body);
  new DataView(out.buffer).setUint32(body.length, adlerOf(data));
  return out;
}

// ---------- PNG assembly and decoding ----------

function packPng(chunks) {
  let total = 8;
  for (let k = 0; k < chunks.length; k++) total += 12 + chunks[k][1].length;
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  out.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a], 0);
  let at = 8;
  for (let k = 0; k < chunks.length; k++) {
    const name = chunks[k][0];
    const body = chunks[k][1];
    view.setUint32(at, body.length);
    for (let c = 0; c < 4; c++) out[at + 4 + c] = name.charCodeAt(c);
    out.set(body, at + 8);
    view.setUint32(at + 8 + body.length, crcOf(out, at + 4, at + 8 + body.length));
    at += 12 + body.length;
  }
  return out;
}

function ihdrBytes(width, height, colourType) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  d[10] = 0;
  d[11] = 0;
  d[12] = 0;
  return d;
}

function paethOf(a, b, c) {
  const p = a + b - c;
  const da = p > a ? p - a : a - p;
  const db = p > b ? p - b : b - p;
  const dc = p > c ? p - c : c - p;
  if (da <= db && da <= dc) return a;
  return db <= dc ? b : c;
}

const CHANS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function decodePng(bytes) {
  const sig = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  for (let i = 0; i < 8; i++) if (bytes[i] !== sig[i]) throw new Error('not a PNG');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const chunks = new Map();
  const idatParts = [];
  let at = 8;
  while (at < bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    if (type === 'IDAT') idatParts.push(data);
    else if (!chunks.has(type)) chunks.set(type, data);
    at += 12 + len;
    if (type === 'IEND') break;
  }
  const ihdr = chunks.get('IHDR');
  if (ihdr === undefined) throw new Error('no IHDR');
  const dv = new DataView(ihdr.buffer, ihdr.byteOffset, 13);
  const width = dv.getUint32(0);
  const height = dv.getUint32(4);
  const ct = ihdr[9];
  const palette = chunks.get('PLTE') ?? null;
  const trns = chunks.get('tRNS') ?? null;
  const parts = idatParts;
  const bpp = CHANS[ct];
  const stride = width * bpp;
  const joined = parts.length === 1 ? parts[0] : Buffer.concat(parts);
  const raw = inflate(joined);
  const samples = new Uint8Array(height * stride);
  const undoRow = (y, kind) => {
    const src = y * (stride + 1) + 1;
    const dst = y * stride;
    const aboveRow = dst - stride;
    if (kind === 0) {
      samples.set(raw.subarray(src, src + stride), dst);
      return;
    }
    for (let i = 0; i < stride; i++) {
      const byte = raw[src + i];
      const left = i >= bpp ? samples[dst + i - bpp] : 0;
      const above = y > 0 ? samples[aboveRow + i] : 0;
      let add = 0;
      if (kind === 1) add = left;
      else if (kind === 2) add = above;
      else if (kind === 3) add = (left + above) >> 1;
      else if (kind === 4) add = paethOf(left, above, y > 0 && i >= bpp ? samples[aboveRow + i - bpp] : 0);
      samples[dst + i] = byte + add;
    }
  };
  for (let y = 0; y < height; y++) undoRow(y, raw[y * (stride + 1)]);
  const px = width * height;
  const rgba = new Uint8Array(px * 4);
  let d = 0;
  if (ct === 6) {
    rgba.set(samples);
  } else if (ct === 2) {
    const clear = trns === null ? -1 : trns[1] * 65536 + trns[3] * 256 + trns[5];
    for (let s = 0; s < samples.length; s += 3, d += 4) {
      const rgb = samples[s] * 65536 + samples[s + 1] * 256 + samples[s + 2];
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = rgb === clear ? 0 : 255;
    }
  } else if (ct === 0) {
    const clear = trns === null ? -1 : trns[1];
    for (let i = 0; i < px; i++, d += 4) {
      const g = samples[i];
      rgba[d] = g;
      rgba[d + 1] = g;
      rgba[d + 2] = g;
      rgba[d + 3] = g === clear ? 0 : 255;
    }
  } else if (ct === 4) {
    for (let i = 0; i < px; i++, d += 4) {
      const g = samples[i * 2];
      rgba[d] = g;
      rgba[d + 1] = g;
      rgba[d + 2] = g;
      rgba[d + 3] = samples[i * 2 + 1];
    }
  } else {
    for (let i = 0; i < px; i++, d += 4) {
      const idx = samples[i];
      const o = idx * 3;
      rgba[d] = palette[o];
      rgba[d + 1] = palette[o + 1];
      rgba[d + 2] = palette[o + 2];
      rgba[d + 3] = trns !== null && idx < trns.length ? trns[idx] : 255;
    }
  }
  return { rgba, width, height };
}

// ---------- what the pixels admit ----------

// What the pixels allow: how many distinct colours (giving up past
// 256), whether every pixel is grey and opaque, and the single colour
// a tRNS key could stand for. The colour words are rebuilt from the
// raw bytes, so the host's byte order never leaks in. Two sweeps:
// the first settles grey / opaque / the transparent colour, the
// second counts colours and bails out as soon as a 257th shows up.
function inspectPixels(rgba) {
  const total = rgba.length >> 2;
  let solid = true;
  let grey = true;
  let ghostColour = -1;
  let keyWorks = true;
  for (let o = 0; o < rgba.length; o += 4) {
    const r = rgba[o];
    const g = rgba[o + 1];
    const b = rgba[o + 2];
    const a = rgba[o + 3];
    if (a !== 255) solid = false;
    if (r !== g || r !== b) grey = false;
    if (a !== 255 && a !== 0) keyWorks = false;
    if (a === 0 && keyWorks) {
      const v = grey ? r : (r << 16) | (g << 8) | b;
      if (ghostColour < 0) ghostColour = v;
      else if (ghostColour !== v) keyWorks = false;
    }
  }
  if (keyWorks && ghostColour >= 0) {
    for (let o = 0; o < rgba.length; o += 4) {
      if (rgba[o + 3] !== 255) continue;
      const v = grey ? rgba[o] : (rgba[o] << 16) | (rgba[o + 1] << 8) | rgba[o + 2];
      if (v === ghostColour) {
        keyWorks = false;
        break;
      }
    }
  }
  const counts = new Map();
  let tooMany = false;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, total);
  for (let i = 0; i < total; i++) {
    const w = words[i];
    const prev = counts.get(w);
    if (prev === undefined) {
      if (counts.size >= 256) {
        tooMany = true;
        break;
      }
      counts.set(w, 1);
    } else {
      counts.set(w, prev + 1);
    }
  }
  let palette = null;
  if (!tooMany) {
    palette = [];
    for (const entry of counts) {
      const bytes = new Uint8Array(Uint32Array.of(entry[0]).buffer);
      palette.push({ r: bytes[0], g: bytes[1], b: bytes[2], a: bytes[3], word: entry[0], count: entry[1] });
    }
  }
  return { opaque: solid, grey, colours: palette, trnsKey: keyWorks && ghostColour >= 0 ? ghostColour : null };
}

function pullChannels(rgba, ct) {
  const px = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const per = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(px * per);
  for (let i = 0; i < px; i++) {
    const d = i * 4;
    const s = i * per;
    out[s] = rgba[d];
    if (per >= 2) out[s + 1] = ct === 4 ? rgba[d + 3] : rgba[d + 1];
    if (per === 3) out[s + 2] = rgba[d + 2];
  }
  return out;
}

// How palette entries are ordered. The see-through entries always
// lead (so the tRNS chunk stays short); the rest follow the rule.
// 'count' puts the most-used first, 'luminance' the darkest first,
// and 'near' chains from the most-used colour to its closest unused
// neighbour in RGB space, so colours that sit side by side in the
// picture land on nearby indices and the index stream repeats more.
function orderEntries(colours, rule) {
  const lum = (c) => 299 * c.r + 587 * c.g + 114 * c.b;
  const ghost = [];
  const solid = [];
  for (const c of colours) (c.a !== 255 ? ghost : solid).push(c);
  const byCount = (x, y) => y.count - x.count || x.word - y.word;
  const byLum = (x, y) => lum(x) - lum(y) || x.word - y.word;
  const arrange = (group) => {
    if (rule === 'count') return group.sort(byCount);
    if (rule === 'luminance') return group.sort(byLum);
    const pool = group.slice();
    const chain = [];
    let cur = pool[0];
    for (const c of pool) if (c.count > cur.count) cur = c;
    while (pool.length > 0) {
      pool.splice(pool.indexOf(cur), 1);
      chain.push(cur);
      let best = null;
      let bestD = Infinity;
      for (const c of pool) {
        const dx = c.r - cur.r;
        const dy = c.g - cur.g;
        const dz = c.b - cur.b;
        const dw = (c.a - cur.a) * 2;
        const dd = dx * dx + dy * dy + dz * dz + dw * dw;
        if (dd < bestD || (dd === bestD && c.word < best.word)) {
          bestD = dd;
          best = c;
        }
      }
      cur = best;
    }
    return chain;
  };
  ghost.sort((x, y) => x.a - y.a || y.count - x.count || x.word - y.word);
  for (const c of arrange(solid)) ghost.push(c);
  return ghost;
}

function buildPalette(rgba, colours, rule) {
  const entries = orderEntries(colours, rule);
  const slot = new Map();
  for (let i = 0; i < entries.length; i++) slot.set(entries[i].word, i);
  const plte = new Uint8Array(entries.length * 3);
  let lastGhost = 0;
  for (let i = 0; i < entries.length; i++) {
    const c = entries[i];
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) lastGhost = i + 1;
  }
  let trns = null;
  if (lastGhost > 0) {
    trns = new Uint8Array(lastGhost);
    for (let i = 0; i < lastGhost; i++) trns[i] = entries[i].a;
  }
  const px = rgba.length >>> 2;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, px);
  const indices = new Uint8Array(px);
  for (let i = 0; i < px; i++) indices[i] = slot.get(words[i]);
  return { plte, trns, indices };
}

// Every form worth trying for this image. Palette forms come first
// when the image has few colours; a grey image also tries plain grey.
function listForms(rgba, info) {
  const forms = [];
  if (info.colours !== null) {
    const rules = info.grey ? ['count', 'luminance'] : ['count', 'luminance', 'near'];
    for (const rule of rules) {
      const p = buildPalette(rgba, info.colours, rule);
      const f = { colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns };
      forms.push(f);
    }
    if (!info.grey) return forms;
  }
  const clear = info.opaque ? null : info.trnsKey;
  const keyBytes = (v) => Uint8Array.of(0, v >>> 16, 0, (v >>> 8) & 0xff, 0, v & 0xff);
  let ct;
  let trns = null;
  if (info.grey) {
    ct = clear !== null || info.opaque ? 0 : 4;
    if (clear !== null) trns = Uint8Array.of(0, clear);
  } else {
    ct = clear !== null || info.opaque ? 2 : 6;
    if (clear !== null) trns = keyBytes(clear);
  }
  const per = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({ colourType: ct, bpp: per, samples: pullChannels(rgba, ct), plte: null, trns });
  return forms;
}

// ---------- filters: one byte per row, chosen per row ----------

function filterRow(type, cur, prev, bpp, out) {
  const len = cur.length;
  if (type === 0) { out.set(cur); return; }
  for (let i = 0; i < len; i++) {
    const left = i >= bpp ? cur[i - bpp] : 0;
    const up = prev === null ? 0 : prev[i];
    const upLeft = prev !== null && i >= bpp ? prev[i - bpp] : 0;
    let pred;
    if (type === 1) pred = left;
    else if (type === 2) pred = up;
    else if (type === 3) pred = (left + up) >> 1;
    else pred = paethOf(left, up, upLeft);
    out[i] = cur[i] - pred;
  }
}

// Score all five filters of one row in a single sweep over its bytes,
// instead of filtering the row five times: the signed-sum cost (a
// filtered byte read as a signed value) and the distinct-pairs cost
// (how many new neighbouring byte pairs the filtered row introduces)
// are both accumulated inline, one accumulator per filter. The
// filtered bytes are produced once per filter per position, and the
// winning row is filtered a single time afterwards.
const PAIR_SEEN = [];
for (let t = 0; t < 5; t++) PAIR_SEEN.push(new Uint32Array(65536));
let PAIR_STAMP = 0;
const ROW_FS = new Uint8Array(5);

function scoreRowAll(cur, prev, bpp) {
  const sumCost = [0, 0, 0, 0, 0];
  const pairCost = [0, 0, 0, 0, 0];
  const prevByte = [0, 0, 0, 0, 0];
  const base = PAIR_STAMP + 1;
  PAIR_STAMP += 5;
  const stamp = [base, base + 1, base + 2, base + 3, base + 4];
  const len = cur.length;
  for (let i = 0; i < len; i++) {
    const left = i >= bpp ? cur[i - bpp] : 0;
    const up = prev === null ? 0 : prev[i];
    const upLeft = prev !== null && i >= bpp ? prev[i - bpp] : 0;
    ROW_FS[0] = cur[i];
    ROW_FS[1] = (cur[i] - left) & 255;
    ROW_FS[2] = (cur[i] - up) & 255;
    ROW_FS[3] = (cur[i] - ((left + up) >> 1)) & 255;
    ROW_FS[4] = (cur[i] - paethOf(left, up, upLeft)) & 255;
    for (let t = 0; t < 5; t++) {
      const v = ROW_FS[t];
      sumCost[t] += v < 128 ? v : 256 - v;
      if (i > 0) {
        const pair = (prevByte[t] << 8) | v;
        if (PAIR_SEEN[t][pair] !== stamp[t]) {
          PAIR_SEEN[t][pair] = stamp[t];
          pairCost[t]++;
        }
      }
      prevByte[t] = v;
    }
  }
  return { sumCost, pairCost };
}

// Filter the whole image by one rule: a fixed type, 'minsum' (least
// signed sum per row), or 'pairs' (fewest distinct pairs per row).
// The lower type wins every tie.
function filterWhole(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = new Uint8Array(stride);
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y > 0 ? samples.subarray((y - 1) * stride, y * stride) : null;
    const at = y * stride + y;
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + stride + 1));
      continue;
    }
    const { sumCost, pairCost } = scoreRowAll(cur, prev, bpp);
    const costs = choice === 'minsum' ? sumCost : pairCost;
    let pick = 0;
    for (let t = 1; t < 5; t++) if (costs[t] < costs[pick]) pick = t;
    raw[at] = pick;
    filterRow(pick, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
  }
  return raw;
}

// A greedy filter chosen by real deflate cost: for each row, try all
// five filters and keep the one whose bytes, appended to the last
// 32 KiB of the stream so far, deflate smallest (zlib level 1 keeps
// it cheap). This is the only per-row rule that sees the dictionary
// effect — a filter that looks good on its own row can poison the
// matches for the rows after it, and only a real deflate cost catches
// that. Only worth the time on the grey form, where rows are one byte
// per pixel and the choice matters most: on RGB/RGBA the same search
// loses to plain filter 0 by a wide margin.
function bruteFilter(samples, width, height, bpp) {
  const stride = width * bpp;
  const lookback = 32768;
  const raw = new Uint8Array(height * (stride + 1));
  const trials = [];
  for (let kind = 0; kind < 5; kind++) {
    const buf = new Uint8Array(stride + 1);
    buf[0] = kind;
    trials.push(buf);
  }
  const window = new Uint8Array(lookback + stride + 1);
  const costOf = (rowBytes, history) => {
    window.set(history, 0);
    window.set(rowBytes, history.length);
    return deflate(window.subarray(0, history.length + stride + 1), { level: 1 }).length;
  };
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y > 0 ? samples.subarray((y - 1) * stride, y * stride) : null;
    const at = y * (stride + 1);
    const start = at > lookback ? at - lookback : 0;
    const history = raw.subarray(start, at);
    let bestKind = 0;
    let bestCost = Infinity;
    for (let kind = 0; kind < 5; kind++) {
      filterRow(kind, cur, prev, bpp, trials[kind].subarray(1));
      const c = costOf(trials[kind], history);
      if (c < bestCost) {
        bestCost = c;
        bestKind = kind;
      }
    }
    raw.set(trials[bestKind], at);
  }
  return raw;
}

// ---------- driver: one image, best PNG ----------

function extraBytes(form) {
  return (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);
}

function renderPng(form, idat) {
  const chunks = [['IHDR', ihdrBytes(W, H, form.colourType)]];
  for (const [type, data] of [['PLTE', form.plte], ['tRNS', form.trns]]) {
    if (data !== null) chunks.push([type, data]);
  }
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return packPng(chunks);
}

function equalBytes(a, b) {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a[i] ^ b[i];
  return diff === 0;
}

// The best PNG for one RGBA image, verified pixel-exact before it is
// used. Every form is screened by zlib level 6; only the leading
// stream and the brute grey stream earn the hand-built squeeze —
// screened runner-ups have never beaten the leader under the optimal
// parse, and squeezing them costs seconds each. The brute stream is
// squeezed first when it is not the leader: on grey images it can
// beat the leader's filter by kilobytes, so the leader only earns
// its own squeeze when its zlib-9 size is close to the best so far.
function encodeImage(rgba, inputBytes) {
  const pix = inspectPixels(rgba);
  const forms = listForms(rgba, pix);
  const cands = new Array();
  for (const form of forms) {
    const overhead = extraBytes(form);
    const choices = [0, 1, 2, 3, 4, 'minsum', 'pairs'];
    for (const choice of choices) {
      const raw = filterWhole(form.samples, W, H, form.bpp, choice);
      const z6 = deflate(raw, { level: 6 });
      cands.push({ form, raw, total: 57 + overhead + z6.length, brute: false });
    }
    if (form.colourType === 0) {
      const raw = bruteFilter(form.samples, W, H, form.bpp);
      const z6 = deflate(raw, { level: 6 });
      cands.push({ form, raw, total: 57 + overhead + z6.length, brute: true });
    }
  }
  cands.sort((x, y) => x.total - y.total);
  const leader = cands[0];
  let bruteCand;
  for (const c of cands) if (c.brute) { bruteCand = c; break; }
  let winner = null;
  const consider = (form, zlib) => {
    const png = renderPng(form, zlib);
    if (winner === null || png.length < winner.length) winner = png;
  };
  const squeeze = (cand) => {
    const opt = deflateStream(cand.raw);
    const optPng = renderPng(cand.form, opt);
    if (winner === null || optPng.length < winner.length) winner = optPng;
    // Tripwire: the hand-built parse normally beats the screened
    // zlib-6 size by a wide margin. If it barely does, the cost
    // model misfired on this stream, and plain zlib-9 gets its
    // chance — but only then, since the speculative zlib-9 runs
    // cost seconds across the set and never win otherwise.
    if (optPng.length > cand.total - 1000) consider(cand.form, deflate(cand.raw, { level: 9 }));
  };
  // The brute stream first when it trails the leader: its squeeze may
  // set the bar the leader has to beat.
  if (bruteCand !== undefined) squeeze(bruteCand);
  if (leader !== bruteCand) {
    const bar = winner === null ? Infinity : winner.length;
    if (leader.total <= bar + 800) squeeze(leader);
  }
  const exact = (png) => {
    let back = null;
    try {
      back = decodePng(png);
    } catch {
      return false;
    }
    return back.width === W && back.height === H && equalBytes(back.rgba, rgba);
  };
  if (winner !== null && exact(winner)) return winner;
  const fallbacks = [leader, bruteCand].filter((c) => c !== undefined);
  for (const cand of fallbacks) {
    const png = renderPng(cand.form, deflate(cand.raw, { level: 9 }));
    if (exact(png)) return png;
  }
  return inputBytes;
}

// ---------- main: every instance of the set, in one run ----------

for (const id of readdir(IN_DIR).sort()) {
  // The input file name is discovered from the instance directory and
  // reused for the output, instead of assuming one fixed name.
  const name = readdir(joinPath(IN_DIR, id)).filter((f) => f.endsWith('.png')).sort()[0];
  if (!name) throw new Error(`${id} has no png input`);
  const inputPath = joinPath(IN_DIR, id, name);
  const inputBytes = readFile(inputPath);
  const image = decodePng(new Uint8Array(inputBytes));
  if (image.width !== W || image.height !== H) throw new Error(`${id} is not ${W}x${H}`);
  const out = encodeImage(image.rgba, inputBytes);
  mkdir(joinPath(OUT_DIR, id), { recursive: true });
  writeFile(joinPath(OUT_DIR, id, name), out);
}
