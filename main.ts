// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Written from scratch in this session: constraint propagation over rows
// and columns (exact placement DP per line), bounded probing, and DFS
// backtracking with propagation. Work budgets are counted in line solves
// (never wall-clock), so two executions are byte-identical.
//
// Input:  /input/<id>/puzzle.txt  (or $MAKEFUN_INPUT_DIR)
// Output: /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR)
// Puzzle format: "W H", then H row-clue lines, then W column-clue lines.
// A clue line is space-separated block lengths; "0" (or blank) = no blocks.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell state: -1 unknown, 0 empty, 1 filled.
type Clues = number[][];

interface Puzzle {
  width: number;
  height: number;
  rowClues: Clues;
  colClues: Clues;
}

// Scratch buffers shared by a solver and all its clones (transient only).
interface Scratch {
  pref: Uint8Array; // (maxK+1) * (maxN+1)
  suff: Uint8Array;
  cnt: Int32Array; // placement counts, same shape
  diff: Int32Array; // range marks for canBe1, maxN+1
  zeroCount: Int32Array; // maxN+1
  oneCount: Int32Array;
  can0: Uint8Array; // maxN
  can1: Uint8Array;
  line: Int8Array; // maxN
  out: Int8Array; // maxN
  queue: Int32Array; // maxN*maxN + 2*maxN + 16
  enumStarts: Int32Array; // maxK
}

function makeScratch(maxN: number, maxK: number): Scratch {
  const stride = maxN + 1;
  return {
    pref: new Uint8Array((maxK + 1) * stride),
    suff: new Uint8Array((maxK + 1) * stride),
    cnt: new Int32Array((maxK + 1) * stride),
    diff: new Int32Array(maxN + 1),
    zeroCount: new Int32Array(maxN + 1),
    oneCount: new Int32Array(maxN + 1),
    can0: new Uint8Array(maxN),
    can1: new Uint8Array(maxN),
    line: new Int8Array(maxN),
    out: new Int8Array(maxN),
    // Total pushes <= one per determined cell (W*H) + initial lines (W+H).
    queue: new Int32Array(maxN * maxN + 2 * maxN + 16),
    enumStarts: new Int32Array(maxK),
  };
}

class Solver {
  width: number;
  height: number;
  rowClues: Clues;
  colClues: Clues;
  grid: Int8Array; // -1 unknown, 0 empty, 1 filled
  work: number; // line solves performed (deterministic budget currency)
  workLimit: number;
  scratch: Scratch;
  maxK: number;
  density: number; // filled cells / total, from clues (for value ordering)

  constructor(puzzle: Puzzle, workLimit: number, scratch?: Scratch) {
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.rowClues = puzzle.rowClues;
    this.colClues = puzzle.colClues;
    this.grid = new Int8Array(puzzle.width * puzzle.height).fill(-1);
    this.work = 0;
    this.workLimit = workLimit;
    let maxN = Math.max(puzzle.width, puzzle.height);
    let maxK = 0;
    for (const c of puzzle.rowClues) maxK = Math.max(maxK, c.length);
    for (const c of puzzle.colClues) maxK = Math.max(maxK, c.length);
    this.maxK = maxK;
    this.scratch =
      scratch ?? makeScratch(maxN, maxK);
    let filled = 0;
    for (const c of puzzle.rowClues)
      for (const b of c) filled += b;
    this.density = filled / (puzzle.width * puzzle.height);
  }

  get(x: number, y: number): number {
    return this.grid[y * this.width + x]!;
  }

  set(x: number, y: number, v: number): void {
    this.grid[y * this.width + x] = v;
  }

  unknownCount(): number {
    let c = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === -1) c++;
    return c;
  }

  isSolved(): boolean {
    return this.unknownCount() === 0;
  }

  clone(): Solver {
    const s = new Solver(
      {
        width: this.width,
        height: this.height,
        rowClues: this.rowClues,
        colClues: this.colClues,
      },
      this.workLimit,
      this.scratch,
    );
    s.grid.set(this.grid);
    s.work = this.work;
    return s;
  }

  // Forward/backward placement DP for one line. Fills scratch pref/suff
  // (pref[i][j]: first i blocks fit in cells [0,j); suff[i][j]: last i
  // blocks fit in cells [j,n)) plus zero/one prefix counts. Returns false
  // when no placement is consistent with the current cells.
  lineDP(cells: Int8Array, n: number, blocks: number[]): boolean {
    const k = blocks.length;
    const sc = this.scratch;
    const maxN = sc.can0.length;
    const st = maxN + 1;
    const pref = sc.pref;
    const suff = sc.suff;
    const zeroCount = sc.zeroCount;
    const oneCount = sc.oneCount;

    for (let i = 0; i < n; i++) {
      zeroCount[i + 1] = zeroCount[i]! + (cells[i] === 0 ? 1 : 0);
      oneCount[i + 1] = oneCount[i]! + (cells[i] === 1 ? 1 : 0);
    }
    const noZero = (a: number, b: number): boolean =>
      zeroCount[b]! - zeroCount[a]! === 0;

    pref.fill(0, 0, (k + 1) * st);
    pref[0 * st + 0] = 1;
    for (let j = 1; j <= n; j++) {
      pref[0 * st + j] = pref[0 * st + j - 1]! && cells[j - 1] !== 1 ? 1 : 0;
    }
    for (let i = 1; i <= k; i++) {
      const b = blocks[i - 1]!;
      const base = i * st;
      const pbase = (i - 1) * st;
      for (let j = 1; j <= n; j++) {
        let ok = 0;
        if (cells[j - 1] !== 1 && pref[base + j - 1]) ok = 1;
        if (!ok && j - b >= 0 && noZero(j - b, j)) {
          const s = j - b;
          if (s === 0) {
            if (i === 1) ok = 1;
          } else if (cells[s - 1] !== 1 && pref[pbase + s - 1]) {
            ok = 1;
          }
        }
        pref[base + j] = ok;
      }
    }
    if (!pref[k * st + n]) return false;

    suff.fill(0, 0, (k + 1) * st);
    suff[0 * st + n] = 1;
    for (let j = n - 1; j >= 0; j--) {
      suff[0 * st + j] = suff[0 * st + j + 1]! && cells[j] !== 1 ? 1 : 0;
    }
    for (let i = 1; i <= k; i++) {
      const b = blocks[k - i]!;
      const base = i * st;
      const pbase = (i - 1) * st;
      for (let j = n - 1; j >= 0; j--) {
        let ok = 0;
        if (cells[j] !== 1 && suff[base + j + 1]) ok = 1;
        if (!ok && j + b <= n && noZero(j, j + b)) {
          const e = j + b;
          if (e === n) {
            if (i === 1) ok = 1;
          } else if (cells[e] !== 1 && suff[pbase + e + 1]) {
            ok = 1;
          }
        }
        suff[base + j] = ok;
      }
    }
    return true;
  }

  // Exact line solve: apply every forced cell. Writes into out (copy of
  // cells with deductions applied). Returns false on contradiction.
  solveLine(cells: Int8Array, n: number, blocks: number[], out: Int8Array): boolean {
    const k = blocks.length;
    if (!this.lineDP(cells, n, blocks)) return false;
    const sc = this.scratch;
    const maxN = sc.can0.length;
    const st = maxN + 1;
    const pref = sc.pref;
    const suff = sc.suff;
    const zeroCount = sc.zeroCount;
    const can0 = sc.can0;
    const can1 = sc.can1;
    const diff = sc.diff;

    const noZero = (a: number, b: number): boolean =>
      zeroCount[b]! - zeroCount[a]! === 0;

    can0.fill(0, 0, n);
    can1.fill(0, 0, n);
    for (let c = 0; c < n; c++) {
      if (cells[c] !== 1) {
        for (let i = 0; i <= k; i++) {
          if (pref[i * st + c] && suff[(k - i) * st + c + 1]) {
            can0[c] = 1;
            break;
          }
        }
      }
    }
    // canBe1 via range marks: every feasible (block, start) marks [s, s+b).
    diff.fill(0, 0, n + 1);
    for (let i = 0; i < k; i++) {
      const b = blocks[i]!;
      for (let s = 0; s + b <= n; s++) {
        if (!noZero(s, s + b)) continue;
        const preOk =
          s === 0 ? i === 0 : cells[s - 1] !== 1 && pref[i * st + s - 1];
        if (!preOk) continue;
        const e = s + b;
        const sufOk =
          e === n
            ? i === k - 1
            : cells[e] !== 1 && suff[(k - i - 1) * st + e + 1];
        if (!sufOk) continue;
        diff[s]!++;
        diff[e]!--;
      }
    }
    let run = 0;
    for (let c = 0; c < n; c++) {
      run += diff[c]!;
      if (run > 0) can1[c] = 1;
    }

    for (let c = 0; c < n; c++) {
      const v = cells[c]!;
      if (v !== -1) {
        out[c] = v;
        continue;
      }
      if (!can0[c] && !can1[c]) return false;
      out[c] = !can0[c] ? 1 : !can1[c] ? 0 : -1;
    }
    return true;
  }

  // Number of consistent placements of one line, capped at cap+1.
  countPlacements(cells: Int8Array, n: number, blocks: number[], cap: number): number {
    const k = blocks.length;
    const sc = this.scratch;
    const maxN = sc.can0.length;
    const st = maxN + 1;
    const cnt = sc.cnt;
    const zeroCount = sc.zeroCount;
    const oneCount = sc.oneCount;
    for (let i = 0; i < n; i++) {
      zeroCount[i + 1] = zeroCount[i]! + (cells[i] === 0 ? 1 : 0);
      oneCount[i + 1] = oneCount[i]! + (cells[i] === 1 ? 1 : 0);
    }
    const noZero = (a: number, b: number): boolean =>
      zeroCount[b]! - zeroCount[a]! === 0;
    const lim = cap + 1;
    cnt.fill(0, 0, (k + 1) * st);
    cnt[0 * st + 0] = 1;
    for (let j = 1; j <= n; j++) {
      cnt[0 * st + j] = cells[j - 1] !== 1 ? cnt[0 * st + j - 1]! : 0;
    }
    for (let i = 1; i <= k; i++) {
      const b = blocks[i - 1]!;
      const base = i * st;
      const pbase = (i - 1) * st;
      for (let j = 1; j <= n; j++) {
        let v = cells[j - 1] !== 1 ? cnt[base + j - 1]! : 0;
        if (j - b >= 0 && noZero(j - b, j)) {
          const s = j - b;
          if (s === 0) {
            if (i === 1) v += 1;
          } else if (cells[s - 1] !== 1) {
            v += cnt[pbase + s - 1]!;
          }
        }
        cnt[base + j] = v > lim ? lim : v;
      }
    }
    this.work++; // counting costs about one line solve
    return cnt[k * st + n]!;
  }

  // Enumerate all consistent placements of one line (as start offsets per
  // block), up to cap placements. Returns null when there are more than
  // cap placements, or when the line is contradictory.
  enumeratePlacements(
    cells: Int8Array,
    n: number,
    blocks: number[],
    cap: number,
  ): Int32Array[] | null {
    const k = blocks.length;
    if (!this.lineDP(cells, n, blocks)) return null;
    if (k === 0) return [new Int32Array(0)]; // lineDP already ensured no 1s
    const sc = this.scratch;
    const maxN = sc.can0.length;
    const st = maxN + 1;
    const suff = sc.suff;
    const zeroCount = sc.zeroCount;
    const oneCount = sc.oneCount;
    const starts = sc.enumStarts;
    const out: Int32Array[] = [];
    const noZero = (a: number, b: number): boolean =>
      zeroCount[b]! - zeroCount[a]! === 0;
    const noOne = (a: number, b: number): boolean =>
      oneCount[b]! - oneCount[a]! === 0;

    const rec = (i: number, lo: number): boolean => {
      const b = blocks[i]!;
      for (let s = lo; s + b <= n; s++) {
        // Cells in [lo, s) become gaps: they must hold no filled cell.
        // Once a filled cell falls inside the gap, larger starts fail too.
        if (!noOne(lo, s)) break;
        if (!noZero(s, s + b)) continue;
        const e = s + b;
        if (e < n && cells[e] === 1) continue; // gap cell after block filled
        if (i < k - 1) {
          if (e >= n) continue;
          if (!suff[(k - i - 1) * st + e + 1]) continue;
          starts[i] = s;
          if (!rec(i + 1, e + 1)) return false;
        } else {
          // Last block: no filled cells may remain after it.
          if (!noOne(e, n)) continue;
          starts[i] = s;
          out.push(Int32Array.from(starts.subarray(0, k)));
          if (out.length >= cap) return false;
        }
      }
      return true;
    };
    if (!rec(0, 0)) return null;
    this.work += 2; // enumeration costs a few line solves
    return out;
  }

  // Propagate with a dirty queue. Returns false on contradiction.
  // If work budget is hit, stops early and returns true (not solved yet).
  propagate(dirtyRows?: Uint8Array, dirtyCols?: Uint8Array): boolean {
    const W = this.width;
    const H = this.height;
    const sc = this.scratch;
    const dR = dirtyRows ?? new Uint8Array(H).fill(1);
    const dC = dirtyCols ?? new Uint8Array(W).fill(1);
    const queue = sc.queue;
    let qlen = 0;
    for (let y = 0; y < H; y++) if (dR[y]) queue[qlen++] = y;
    for (let x = 0; x < W; x++) if (dC[x]) queue[qlen++] = H + x;
    let head = 0;
    while (head < qlen) {
      if (this.work >= this.workLimit) return true;
      const id = queue[head++]!;
      if (id < H) {
        const y = id;
        dR[y] = 0;
        const line = sc.line;
        const out = sc.out;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          line[x] = this.get(x, y);
          if (line[x] === -1) unk++;
        }
        if (unk === 0) continue;
        this.work++;
        if (!this.solveLine(line, W, this.rowClues[y]!, out)) return false;
        for (let x = 0; x < W; x++) {
          if (line[x] === -1 && out[x] !== -1) {
            this.set(x, y, out[x]!);
            if (!dC[x]) {
              dC[x] = 1;
              queue[qlen++] = H + x;
            }
          }
        }
      } else {
        const x = id - H;
        dC[x] = 0;
        const line = sc.line;
        const out = sc.out;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          line[y] = this.get(x, y);
          if (line[y] === -1) unk++;
        }
        if (unk === 0) continue;
        this.work++;
        if (!this.solveLine(line, H, this.colClues[x]!, out)) return false;
        for (let y = 0; y < H; y++) {
          if (line[y] === -1 && out[y] !== -1) {
            this.set(x, y, out[y]!);
            if (!dR[y]) {
              dR[y] = 1;
              queue[qlen++] = y;
            }
          }
        }
      }
    }
    return true;
  }

  // Try setting cell (x, y) to v and propagate on a clone.
  // Returns { solver (null on contradiction), work } — work is the total
  // work spent including the failed attempt, so budgets stay accurate.
  trySet(
    x: number,
    y: number,
    v: number,
  ): { solver: Solver | null; work: number } {
    const s = this.clone();
    s.set(x, y, v);
    const dR = new Uint8Array(s.height);
    const dC = new Uint8Array(s.width);
    dR[y] = 1;
    dC[x] = 1;
    if (!s.propagate(dR, dC)) return { solver: null, work: s.work };
    return { solver: s, work: s.work };
  }

  // Unknown counts per row/col (scratch-free helper).
  lineUnknowns(): { rowUnk: Int32Array; colUnk: Int32Array } {
    const rowUnk = new Int32Array(this.height);
    const colUnk = new Int32Array(this.width);
    for (let y = 0; y < this.height; y++)
      for (let x = 0; x < this.width; x++)
        if (this.get(x, y) === -1) {
          rowUnk[y]++;
          colUnk[x]++;
        }
    return { rowUnk, colUnk };
  }
}

// Full probing, bounded: pass over every unknown cell, try both values
// with propagation, and adopt a value only when the other contradicts
// (or when one branch fully solves). Repeat passes while any cell was
// forced. Sound: no unproven branch is ever adopted.
// Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
function probeLoop(s: Solver, maxTries: number): string {
  let tries = 0;
  for (;;) {
    if (s.isSolved()) return 'solved';
    if (s.work >= s.workLimit || tries >= maxTries) return 'budget';
    const { rowUnk, colUnk } = s.lineUnknowns();
    const cells: Array<[number, number, number]> = [];
    for (let y = 0; y < s.height; y++)
      for (let x = 0; x < s.width; x++)
        if (s.get(x, y) === -1) {
          const m = Math.min(rowUnk[y]!, colUnk[x]!);
          cells.push([x, y, m]);
        }
    if (cells.length === 0) return 'stuck';
    cells.sort((a, b) => a[2]! - b[2]! || a[1]! - b[1]! || a[0]! - b[0]!);
    let forced = 0;
    for (const [x, y] of cells) {
      if (s.get(x, y) !== -1) continue; // resolved earlier in this pass
      if (s.work >= s.workLimit || tries >= maxTries) return 'budget';
      const first = s.density >= 0.5 ? 1 : 0;
      const second = 1 - first;
      const tA = s.trySet(x, y, first);
      tries++;
      s.work = Math.max(s.work, tA.work);
      if (tA.solver === null) {
        const tB = s.trySet(x, y, second);
        tries++;
        s.work = Math.max(s.work, tB.work);
        if (tB.solver === null) return 'contradiction';
        s.grid.set(tB.solver.grid);
        s.work = tB.work;
        forced++;
        if (s.isSolved()) return 'solved';
        continue;
      }
      if (tA.solver.isSolved()) {
        s.grid.set(tA.solver.grid);
        s.work = tA.work;
        return 'solved';
      }
      const tB = s.trySet(x, y, second);
      tries++;
      s.work = Math.max(s.work, tB.work);
      if (tB.solver === null) {
        s.grid.set(tA.solver.grid);
        s.work = tA.work;
        forced++;
        if (s.isSolved()) return 'solved';
        continue;
      }
      if (tB.solver.isSolved()) {
        s.grid.set(tB.solver.grid);
        s.work = tB.work;
        return 'solved';
      }
      // Neither value contradicts: no forced deduction from this cell.
    }
    if (forced === 0) return 'stuck';
  }
}

// Pick the branching line: the row/column with the fewest consistent
// placements (capped), among the most constrained lines. Returns the line
// plus all its placements, or null when no line has a small placement
// count (then the caller falls back to single-cell branching).
function pickBranchLine(
  s: Solver,
): { isRow: boolean; idx: number; placements: Int32Array[] } | null {
  const { rowUnk, colUnk } = s.lineUnknowns();
  let minUnk = Infinity;
  for (let y = 0; y < s.height; y++)
    if (rowUnk[y]! > 0 && rowUnk[y]! < minUnk) minUnk = rowUnk[y]!;
  for (let x = 0; x < s.width; x++)
    if (colUnk[x]! > 0 && colUnk[x]! < minUnk) minUnk = colUnk[x]!;
  // A line needs few unknowns for its placement count to be small enough
  // to branch on; counting placements of wide-open lines is wasted work.
  if (minUnk > 12) return null;
  const cands: Array<{ isRow: boolean; idx: number; unk: number }> = [];
  for (let y = 0; y < s.height; y++)
    if (rowUnk[y]! > 0) cands.push({ isRow: true, idx: y, unk: rowUnk[y]! });
  for (let x = 0; x < s.width; x++)
    if (colUnk[x]! > 0) cands.push({ isRow: false, idx: x, unk: colUnk[x]! });
  cands.sort(
    (a, b) =>
      a.unk - b.unk ||
      (a.isRow ? 0 : 1) - (b.isRow ? 0 : 1) ||
      a.idx - b.idx,
  );
  const CAP = 16;
  const line = s.scratch.line;
  let best: { isRow: boolean; idx: number; n: number; blocks: number[]; count: number } | null = null;
  for (const c of cands.slice(0, 8)) {
    let n: number;
    let blocks: number[];
    if (c.isRow) {
      n = s.width;
      blocks = s.rowClues[c.idx]!;
      for (let x = 0; x < n; x++) line[x] = s.get(x, c.idx);
    } else {
      n = s.height;
      blocks = s.colClues[c.idx]!;
      for (let y = 0; y < n; y++) line[y] = s.get(c.idx, y);
    }
    const count = s.countPlacements(line, n, blocks, CAP);
    if (count <= 1) continue; // already forced by propagation
    if (count <= CAP) {
      if (best === null || count < best.count) {
        best = { isRow: c.isRow, idx: c.idx, n, blocks, count };
      }
      if (count <= 4) break; // good enough; stop scanning
    }
  }
  if (best === null) return null;
  // Re-read the line (scratch may have been reused by counting).
  if (best.isRow) {
    for (let x = 0; x < best.n; x++) line[x] = s.get(x, best.idx);
  } else {
    for (let y = 0; y < best.n; y++) line[y] = s.get(best.idx, y);
  }
  const placements = s.enumeratePlacements(line, best.n, best.blocks, CAP + 1);
  if (placements === null || placements.length !== best.count) return null;
  return { isRow: best.isRow, idx: best.idx, placements };
}

// Apply one placement of a line (blocks filled, rest empty) on a clone and
// propagate. Returns { solver (null on contradiction), work }.
function applyPlacement(
  s: Solver,
  isRow: boolean,
  idx: number,
  blocks: number[],
  starts: Int32Array,
): { solver: Solver | null; work: number } {
  const t = s.clone();
  const n = isRow ? t.width : t.height;
  const filled = new Uint8Array(n);
  for (let i = 0; i < blocks.length; i++) {
    const b = blocks[i]!;
    const st = starts[i]!;
    for (let c = st; c < st + b; c++) filled[c] = 1;
  }
  const dR = new Uint8Array(t.height);
  const dC = new Uint8Array(t.width);
  if (isRow) {
    for (let x = 0; x < n; x++) {
      if (t.get(x, idx) === -1) dC[x] = 1;
      t.set(x, idx, filled[x]!);
    }
    dR[idx] = 1;
  } else {
    for (let y = 0; y < n; y++) {
      if (t.get(idx, y) === -1) dR[y] = 1;
      t.set(idx, y, filled[y]!);
    }
    dC[idx] = 1;
  }
  if (!t.propagate(dR, dC)) return { solver: null, work: t.work };
  return { solver: t, work: t.work };
}

// DFS with propagation, branching on whole-line placements when a line
// has few placements, else on a single cell. Returns true when solved
// (grid updated in place).
function dfs(s: Solver, depth: number): boolean {
  if (s.isSolved()) return true;
  if (s.work >= s.workLimit || depth > 600) return false;
  const pick = pickBranchLine(s);
  if (pick !== null) {
    const blocks = pick.isRow
      ? s.rowClues[pick.idx]!
      : s.colClues[pick.idx]!;
    for (const starts of pick.placements) {
      if (s.work >= s.workLimit) return false;
      const t = applyPlacement(s, pick.isRow, pick.idx, blocks, starts);
      s.work = Math.max(s.work, t.work);
      if (t.solver === null) continue;
      if (t.solver.isSolved()) {
        s.grid.set(t.solver.grid);
        s.work = t.solver.work;
        return true;
      }
      if (dfs(t.solver, depth + 1)) {
        s.grid.set(t.solver.grid);
        s.work = t.solver.work;
        return true;
      }
      s.work = Math.max(s.work, t.solver.work);
    }
    return false;
  }
  // Fallback: branch on one cell in the most constrained line.
  const { rowUnk, colUnk } = s.lineUnknowns();
  let bx = -1;
  let by = -1;
  let best = Infinity;
  for (let y = 0; y < s.height; y++) {
    if (rowUnk[y] === 0) continue;
    for (let x = 0; x < s.width; x++) {
      if (s.get(x, y) !== -1) continue;
      const m = Math.min(rowUnk[y]!, colUnk[x]!);
      if (m < best) {
        best = m;
        bx = x;
        by = y;
      }
    }
  }
  if (bx < 0) return true;
  const first = s.density >= 0.5 ? 1 : 0;
  const t1 = s.trySet(bx, by, first);
  s.work = Math.max(s.work, t1.work);
  if (t1.solver !== null) {
    if (t1.solver.isSolved()) {
      s.grid.set(t1.solver.grid);
      s.work = t1.work;
      return true;
    }
    if (dfs(t1.solver, depth + 1)) {
      s.grid.set(t1.solver.grid);
      s.work = t1.solver.work;
      return true;
    }
    s.work = Math.max(s.work, t1.solver.work);
  }
  if (s.work >= s.workLimit) return false;
  const t0 = s.trySet(bx, by, 1 - first);
  s.work = Math.max(s.work, t0.work);
  if (t0.solver !== null) {
    if (t0.solver.isSolved()) {
      s.grid.set(t0.solver.grid);
      s.work = t0.work;
      return true;
    }
    if (dfs(t0.solver, depth + 1)) {
      s.grid.set(t0.solver.grid);
      s.work = t0.solver.work;
      return true;
    }
    s.work = Math.max(s.work, t0.solver.work);
  }
  return false;
}

function workLimitFor(puzzle: Puzzle): number {
  const cells = puzzle.width * puzzle.height;
  if (cells <= 625) return 20_000;
  if (cells <= 900) return 40_000;
  if (cells <= 2_500) return 70_000;
  return 40_000;
}

function probeTriesFor(puzzle: Puzzle): number {
  const cells = puzzle.width * puzzle.height;
  if (cells <= 625) return 3000;
  if (cells <= 900) return 5000;
  if (cells <= 2_500) return 15000;
  return 30000;
}

function solvePuzzle(puzzle: Puzzle): {
  grid: Int8Array;
  solved: boolean;
  work: number;
} {
  const s = new Solver(puzzle, workLimitFor(puzzle));
  if (!s.propagate()) return { grid: s.grid, solved: false, work: s.work };
  if (s.isSolved()) return { grid: s.grid, solved: true, work: s.work };
  const pr = probeLoop(s, probeTriesFor(puzzle));
  if (pr === 'solved') return { grid: s.grid, solved: true, work: s.work };
  if (pr === 'contradiction')
    return { grid: s.grid, solved: false, work: s.work };
  if (s.work < s.workLimit) {
    if (dfs(s, 0)) return { grid: s.grid, solved: true, work: s.work };
  }
  return { grid: s.grid, solved: s.isSolved(), work: s.work };
}

// ---------------------------------------------------------------------------
// IO
// ---------------------------------------------------------------------------
function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  const width = w!;
  const height = h!;
  const parseClue = (line: string | undefined): number[] => {
    const t = (line ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues: Clues = [];
  for (let y = 0; y < height; y++) rowClues.push(parseClue(lines[1 + y]));
  const colClues: Clues = [];
  for (let x = 0; x < width; x++)
    colClues.push(parseClue(lines[1 + height + x]));
  return { width, height, rowClues, colClues };
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let line = '';
    for (let x = 0; x < puzzle.width; x++) {
      line += grid[y * puzzle.width + x] === 1 ? '#' : '.';
    }
    rows.push(line);
  }
  return rows.join('\n') + '\n';
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const puzzle = parsePuzzle(text);
    const { grid } = solvePuzzle(puzzle);
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(
      join(outputDir, id, 'solution.txt'),
      gridText(puzzle, grid),
    );
  }
}

main();
