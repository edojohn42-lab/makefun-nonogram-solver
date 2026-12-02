// Nonogram solver — one run answers a whole set of 10 instances (/input/<id>/puzzle.txt ->
// /output/<id>/solution.txt). Method: an exact automaton-DP line solver iterated to a fixed point,
// then depth-first search that propagates at every node, probes candidate cells both ways to pick
// its branch (a contradiction on one side is a forced move), and fixes consensus cells at the root.
// All budgets are deterministic integer work counters (line-DP cells + node charges) — the program
// reads no clock and no randomness, so two runs on one set write byte-identical answers, and an
// instance that exhausts its budget still gets a format-valid (partial) answer instead of a timeout.
// Instances are answered smallest-first so the reliable tiers bank their points before the big
// tier spends what is left; a global cap plus a per-instance reserve guarantee every instance a
// real attempt and bound the whole set at roughly a third of the 60 s wall.
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------

/** puzzle.txt: "<width> <height>", then height row clues, then width column clues; "0" = no blocks. */
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (s) => (s.trim() === '0' ? [] : s.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---------------------------------------------------------------------------
// Exact line solver: forward/backward placement DP over one line.
//
// A(j, i)  = the first j blocks fit in cells [0, i);  B(j, i) = blocks j..k-1 fit in [i, L).
// A block may start at s only if the prefix rests at s (cell s-1 empty or s = 0), and may end at e
// only if the suffix rests at e (cell e empty or e = L); with both tables, a cell can be EMPTY iff
// some split A(j, c) & B(j, c+1) holds, and FILLED iff some valid block placement covers it.
// Writes the value every consistent completion agrees on into `out`; false = no completion fits.
// ---------------------------------------------------------------------------

const MAXL = 128; // longest line (boards are at most 70 a side)
const MAXK = 64; // most blocks in one clue
const tabA = new Uint8Array((MAXK + 1) * (MAXL + 1));
const tabB = new Uint8Array((MAXK + 1) * (MAXL + 1));
const emptyPref = new Int32Array(MAXL + 1);
const coverDiff = new Int32Array(MAXL + 1);
const lineOut = new Int8Array(MAXL);

function solveLineDP(line, clue) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  for (let i = 0; i < L; i++) emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  // Forward table.
  tabA[0] = 1;
  for (let i = 1; i <= L; i++) tabA[i] = tabA[i - 1] && line[i - 1] !== FILLED ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    tabA[j * W] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = line[i - 1] !== FILLED && tabA[j * W + i - 1] === 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          ok = s === 0 ? j === 1 : line[s - 1] !== FILLED && tabA[(j - 1) * W + s - 1] === 1;
        }
      }
      tabA[j * W + i] = ok ? 1 : 0;
    }
  }
  if (tabA[k * W + L] !== 1) return false;
  // Backward table.
  tabB[k * W + L] = 1;
  for (let i = L - 1; i >= 0; i--) tabB[k * W + i] = tabB[k * W + i + 1] && line[i] !== FILLED ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    tabB[j * W + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && tabB[j * W + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          ok = e === L ? j === k - 1 : line[e] !== FILLED && tabB[(j + 1) * W + e + 1] === 1;
        }
      }
      tabB[j * W + i] = ok ? 1 : 0;
    }
  }
  // Coverage: mark every cell some valid placement of some block covers.
  coverDiff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = s === 0 ? j === 0 : line[s - 1] !== FILLED && tabA[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = e === L ? j === k - 1 : line[e] !== FILLED && tabB[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      coverDiff[s]++;
      coverDiff[e]--;
    }
  }
  let cover = 0;
  for (let c = 0; c < L; c++) {
    cover += coverDiff[c];
    const canFill = cover > 0;
    let canEmpty = false;
    for (let j = 0; j <= k && !canEmpty; j++) {
      canEmpty = tabA[j * W + c] === 1 && tabB[j * W + c + 1] === 1;
    }
    const cur = line[c];
    if (cur === FILLED && !canFill) return false;
    if (cur === EMPTY && !canEmpty) return false;
    if (cur === UNKNOWN && !canFill && !canEmpty) return false;
    lineOut[c] = cur !== UNKNOWN ? cur : canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Solver state for one instance: grid, dirty-line worklist, work budget, cache.
// Work is charged per line solve ((blocks+1) x (length+1) DP cells; a cache hit
// is charged (length+1)) plus a flat charge per search node — all integers.
// ---------------------------------------------------------------------------

const CACHE_MAX = 300000;

function newSolver(puzzle, budget) {
  return {
    puzzle,
    budget,
    work: 0,
    aborted: false,
    solution: null,
    cache: new Map(),
    rowBuf: new Int8Array(puzzle.width),
    colBuf: new Int8Array(puzzle.height),
  };
}

/** Solve one line (cells already in `buf`), writing agreed values into `out`. False = contradiction. */
function solveLineCached(S, isCol, idx, buf, out) {
  const clue = isCol ? S.puzzle.cols[idx] : S.puzzle.rows[idx];
  const L = buf.length;
  const key = (isCol ? 'c' : 'r') + idx + '|' + String.fromCharCode(...buf);
  const hit = S.cache.get(key);
  if (hit !== undefined) {
    S.work += L + 1;
    if (S.work > S.budget) S.aborted = true;
    if (hit === null) return false;
    out.set(hit);
    return true;
  }
  S.work += (clue.length + 1) * (L + 1);
  if (S.work > S.budget) {
    S.aborted = true;
    return true; // caller checks S.aborted; `out` untouched means "no information"
  }
  const ok = solveLineDP(buf, clue);
  if (S.cache.size < CACHE_MAX) {
    S.cache.set(key, ok ? Int8Array.from(lineOut.subarray(0, L)) : null);
  }
  if (!ok) return false;
  out.set(lineOut.subarray(0, L));
  return true;
}

/**
 * Propagate `grid` to a fixed point, starting from the given dirty lines (the grid must already be
 * at a fixed point outside them). Returns 'solved' | 'stuck' | 'contradiction' | 'budget', and
 * S.lastGain = how many unknown cells this call settled.
 */
function propagate(S, grid, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = S.puzzle;
  const rowOut = S.rowBuf.slice();
  const colOut = S.colBuf.slice();
  let gain = 0;
  for (;;) {
    let any = false;
    for (let y = 0; y < H; y++) {
      if (!dirtyRows[y]) continue;
      dirtyRows[y] = 0;
      any = true;
      for (let x = 0; x < W; x++) S.rowBuf[x] = grid[y * W + x];
      if (!solveLineCached(S, false, y, S.rowBuf, rowOut)) return endGain(S, 'contradiction', gain);
      if (S.aborted) return endGain(S, 'budget', gain);
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== S.rowBuf[x]) {
          if (grid[y * W + x] === UNKNOWN) gain++;
          grid[y * W + x] = rowOut[x];
          dirtyCols[x] = 1;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!dirtyCols[x]) continue;
      dirtyCols[x] = 0;
      any = true;
      for (let y = 0; y < H; y++) S.colBuf[y] = grid[y * W + x];
      if (!solveLineCached(S, true, x, S.colBuf, colOut)) return endGain(S, 'contradiction', gain);
      if (S.aborted) return endGain(S, 'budget', gain);
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== S.colBuf[y]) {
          if (grid[y * W + x] === UNKNOWN) gain++;
          grid[y * W + x] = colOut[y];
          dirtyRows[y] = 1;
        }
      }
    }
    if (!any) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return endGain(S, 'stuck', gain);
  return endGain(S, 'solved', gain);
}

function endGain(S, status, gain) {
  S.lastGain = gain;
  return status;
}

// ---------------------------------------------------------------------------
// Trials, probing, branching, search.
// A trial sets one cell on a copy of a fixed-point grid and re-propagates from
// just that cell's row and column. A value whose trial contradicts is ruled
// out; cells both trials settle the same way are consensus and may be fixed.
// ---------------------------------------------------------------------------

function dirtyOf(S, cell) {
  const dr = new Uint8Array(S.puzzle.height);
  const dc = new Uint8Array(S.puzzle.width);
  dr[(cell / S.puzzle.width) | 0] = 1;
  dc[cell % S.puzzle.width] = 1;
  return [dr, dc];
}

function trial(S, grid, cell, value) {
  const g = grid.slice();
  g[cell] = value;
  const [dr, dc] = dirtyOf(S, cell);
  const status = propagate(S, g, dr, dc);
  return { status, grid: g, gain: S.lastGain };
}

const PROBE_DEPTH = 1; // probing rounds run at search depths up to this
const PROBE_LINE_MAX = 6; // a line with at most this many unknowns is "fringe"
const PROBE_CELLS = 64; // most cells probed per round
const PROBE_ROUNDS = 3;
const BRANCH_CANDS = 14; // most branch candidates probed per node
const NODE_CHARGE = 300;
const DEPTH_CAP = 900;

/** One probing round over the fringe cells of `grid`. Returns {status, changed}. */
function probeRound(S, grid) {
  const { width: W, height: H } = S.puzzle;
  const mark = new Uint8Array(grid.length);
  const cells = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n >= 2 && n <= PROBE_LINE_MAX) {
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) mark[y * W + x] = 1;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n >= 2 && n <= PROBE_LINE_MAX) {
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) mark[y * W + x] = 1;
    }
  }
  for (let i = 0; i < grid.length && cells.length < PROBE_CELLS; i++) if (mark[i]) cells.push(i);
  let changed = false;
  for (const cell of cells) {
    if (grid[cell] !== UNKNOWN) continue;
    const tF = trial(S, grid, cell, FILLED);
    if (S.aborted) return { status: 'budget', changed };
    if (tF.status === 'contradiction') {
      grid[cell] = EMPTY;
      const [dr, dc] = dirtyOf(S, cell);
      const st = propagate(S, grid, dr, dc);
      if (st !== 'stuck') return { status: st, changed: true };
      changed = true;
      continue;
    }
    const tE = trial(S, grid, cell, EMPTY);
    if (S.aborted) return { status: 'budget', changed };
    if (tE.status === 'contradiction') {
      grid[cell] = FILLED;
      const [dr, dc] = dirtyOf(S, cell);
      const st = propagate(S, grid, dr, dc);
      if (st !== 'stuck') return { status: st, changed: true };
      changed = true;
      continue;
    }
    if (tF.status === 'solved') {
      grid.set(tF.grid);
      return { status: 'solved', changed: true };
    }
    if (tE.status === 'solved') {
      grid.set(tE.grid);
      return { status: 'solved', changed: true };
    }
    // Consensus: cells both trials settle identically can be fixed here.
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    let any = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN && tF.grid[i] !== UNKNOWN && tF.grid[i] === tE.grid[i]) {
        grid[i] = tF.grid[i];
        dr[(i / W) | 0] = 1;
        dc[i % W] = 1;
        any = true;
      }
    }
    if (any) {
      const st = propagate(S, grid, dr, dc);
      if (st !== 'stuck') return { status: st, changed: true };
      changed = true;
    }
  }
  return { status: 'stuck', changed };
}

/** Propagate, then (at shallow depth) probe until nothing moves. */
function settle(S, grid, dr, dc, depth) {
  let st = propagate(S, grid, dr, dc);
  if (st !== 'stuck' || depth > PROBE_DEPTH) return st;
  for (let round = 0; round < PROBE_ROUNDS; round++) {
    const r = probeRound(S, grid);
    if (r.status !== 'stuck') return r.status;
    if (!r.changed) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

/**
 * Choose the branch cell: probe the unknown cells of the least-unknown line both ways.
 * A contradiction forces the other value onto `grid` ({kind:'status', status:'again'|...});
 * otherwise returns {kind:'branch', cell, order} with values best-gain first.
 */
function pickBranch(S, grid) {
  const { width: W, height: H } = S.puzzle;
  let bestLine = null;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestCount) {
      bestCount = n;
      bestLine = { isCol: false, idx: y };
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestCount) {
      bestCount = n;
      bestLine = { isCol: true, idx: x };
    }
  }
  if (!bestLine) return { kind: 'status', status: 'stuck' };
  const cands = [];
  if (bestLine.isCol) {
    for (let y = 0; y < H && cands.length < BRANCH_CANDS; y++) {
      if (grid[y * W + bestLine.idx] === UNKNOWN) cands.push(y * W + bestLine.idx);
    }
  } else {
    for (let x = 0; x < W && cands.length < BRANCH_CANDS; x++) {
      if (grid[bestLine.idx * W + x] === UNKNOWN) cands.push(bestLine.idx * W + x);
    }
  }
  let best = null;
  for (const cell of cands) {
    const tF = trial(S, grid, cell, FILLED);
    if (S.aborted) return { kind: 'status', status: 'budget' };
    if (tF.status === 'contradiction') {
      grid[cell] = EMPTY;
      const [dr, dc] = dirtyOf(S, cell);
      const st = propagate(S, grid, dr, dc);
      return { kind: 'status', status: st === 'stuck' ? 'again' : st };
    }
    if (tF.status === 'solved') {
      grid.set(tF.grid);
      return { kind: 'status', status: 'solved' };
    }
    const tE = trial(S, grid, cell, EMPTY);
    if (S.aborted) return { kind: 'status', status: 'budget' };
    if (tE.status === 'contradiction') {
      grid[cell] = FILLED;
      const [dr, dc] = dirtyOf(S, cell);
      const st = propagate(S, grid, dr, dc);
      return { kind: 'status', status: st === 'stuck' ? 'again' : st };
    }
    if (tE.status === 'solved') {
      grid.set(tE.grid);
      return { kind: 'status', status: 'solved' };
    }
    const score = tF.gain + tE.gain;
    if (!best || score > best.score) {
      best = { cell, score, order: tF.gain >= tE.gain ? [FILLED, EMPTY] : [EMPTY, FILLED] };
    }
  }
  return { kind: 'branch', cell: best.cell, order: best.order };
}

/** Depth-first search; `grid` (owned by this call) starts one step off a fixed point given by dr/dc. */
function dfs(S, grid, dr, dc, depth) {
  for (;;) {
    S.work += NODE_CHARGE;
    if (S.work > S.budget) {
      S.aborted = true;
      return 'budget';
    }
    const st = settle(S, grid, dr, dc, depth);
    if (st === 'solved') {
      S.solution = grid;
      return 'solved';
    }
    if (st !== 'stuck') return st;
    if (depth >= DEPTH_CAP) return 'stuck';
    const pick = pickBranch(S, grid);
    if (pick.kind === 'status') {
      if (pick.status === 'again') {
        dr = new Uint8Array(S.puzzle.height);
        dc = new Uint8Array(S.puzzle.width);
        continue;
      }
      if (pick.status === 'solved') {
        S.solution = grid;
        return 'solved';
      }
      return pick.status;
    }
    let sawStuck = false;
    for (const v of pick.order) {
      const child = grid.slice();
      child[pick.cell] = v;
      const [cdr, cdc] = dirtyOf(S, pick.cell);
      const r = dfs(S, child, cdr, cdc, depth + 1);
      if (r === 'solved') return 'solved';
      if (S.aborted) return 'budget';
      if (r === 'stuck') sawStuck = true;
    }
    return sawStuck ? 'stuck' : 'contradiction';
  }
}

// ---------------------------------------------------------------------------
// Per-instance driver with deterministic budgets, and the set loop.
// Work is charged per line solve plus a flat charge per search node; the
// measured rate is ~13M work/s on a throttled shared CPU, so the global cap
// of 250M bounds a worst-case set at roughly 17-20 s of the 60 s wall, and
// per-tier caps stop one hard instance from eating the set. A reserve is
// held back for every instance still to come, so late instances always get
// a real attempt; instances that solve early hand their budget on.
// ---------------------------------------------------------------------------

function tierBudget(maxSide) {
  if (maxSide <= 30) return 8_000_000;
  if (maxSide <= 50) return 90_000_000;
  return 60_000_000;
}
const GLOBAL_BUDGET = 250_000_000;
const RESERVE_PER_INSTANCE = 8_000_000;

function solveInstance(puzzle, budget) {
  const S = newSolver(puzzle, budget);
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const dr = new Uint8Array(puzzle.height).fill(1);
  const dc = new Uint8Array(puzzle.width).fill(1);
  dfs(S, grid, dr, dc, 0);
  const out = S.solution ?? grid;
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let line = '';
    for (let x = 0; x < puzzle.width; x++) line += out[y * puzzle.width + x] === FILLED ? '#' : '.';
    rows.push(line);
  }
  return { text: rows.join('\n') + '\n', work: S.work, solved: S.solution !== null };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const jobs = [];
for (const id of readdirSync(I).sort()) {
  const pfile = join(I, id, 'puzzle.txt');
  if (!existsSync(pfile)) continue;
  const puzzle = parsePuzzle(readFileSync(pfile, 'utf8'));
  jobs.push({ id, puzzle, maxSide: Math.max(puzzle.width, puzzle.height) });
}
jobs.sort((a, b) => a.maxSide - b.maxSide || (a.id < b.id ? -1 : 1));
let usedWork = 0;
for (let i = 0; i < jobs.length; i++) {
  const { id, puzzle, maxSide } = jobs[i];
  const remaining = jobs.length - i - 1;
  const budget = Math.min(
    tierBudget(maxSide),
    Math.max(RESERVE_PER_INSTANCE, GLOBAL_BUDGET - usedWork - remaining * RESERVE_PER_INSTANCE),
  );
  const { text, work } = solveInstance(puzzle, budget);
  usedWork += work;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), text);
}
