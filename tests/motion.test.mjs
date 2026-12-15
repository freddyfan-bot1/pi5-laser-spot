// RED-first tests for the pure four-factor optical-alignment module.
//
// Supersedes the old green-spot/quadrant-target motion contract: the kiosk now
// renders a synthetic IR-catcher image (bright blob + two dark orthogonal
// crosses) whose four observable factors drift and re-align every 10 s.
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  CYCLE_MS,
  STAGE_CENTER,
  FACTORS,
  CROSS_A_NOMINAL_DEG,
  CROSS_B_NOMINAL_DEG,
  DEFAULT_CONFIG,
  makeRng,
  planCycle,
  alignmentAt,
} from '../web/motion.js';

const EPS = 1e-12;

function allZero(a) {
  return (
    Math.abs(a.dx) <= EPS &&
    Math.abs(a.dy) <= EPS &&
    Math.abs(a.crossADeg) <= EPS &&
    Math.abs(a.crossBDeg) <= EPS
  );
}

test('cycle is exactly 10000 ms with a long contiguous aligned dwell', () => {
  assert.equal(CYCLE_MS, 10000);
  assert.equal(DEFAULT_CONFIG.cycleMs, 10000);
  assert.ok(DEFAULT_CONFIG.alignedDwellMs >= 800,
    `aligned dwell ${DEFAULT_CONFIG.alignedDwellMs}ms is shorter than the required 800ms`);
  assert.ok(2 * DEFAULT_CONFIG.alignedDwellMs < DEFAULT_CONFIG.cycleMs);
});

test('stage center and nominal cross angles form the aligned reference', () => {
  assert.deepEqual({ ...STAGE_CENTER }, { x: 0.5, y: 0.5 });
  assert.deepEqual([...CROSS_A_NOMINAL_DEG], [0, 90]);
  assert.deepEqual([...CROSS_B_NOMINAL_DEG], [45, 135]);
});

test('default mirror drift stays within the reduced movement range', () => {
  assert.equal(DEFAULT_CONFIG.offsetMinNorm, 0.02);
  assert.equal(DEFAULT_CONFIG.offsetMaxNorm, 0.06);
});

test('the four observable factors are named and mapped to their outputs', () => {
  assert.deepEqual([...FACTORS], ['mirrorA', 'mirrorB', 'crossA', 'crossB']);
  const a = alignmentAt(DEFAULT_CONFIG.cycleMs / 2, DEFAULT_CONFIG);
  assert.equal(a.factors.mirrorA, a.dx);
  assert.equal(a.factors.mirrorB, a.dy);
  assert.equal(a.factors.crossA, a.crossADeg);
  assert.equal(a.factors.crossB, a.crossBDeg);
});

test('every cycle starts perfectly aligned: all four factors exactly zero', () => {
  for (let c = 0; c < 50; c++) {
    const a = alignmentAt(c * CYCLE_MS, DEFAULT_CONFIG);
    assert.equal(a.cycleIndex, c);
    assert.ok(allZero(a), `cycle ${c} start not aligned: ${JSON.stringify(a)}`);
    assert.equal(a.aligned, true);
    assert.equal(a.phase, 'aligned-dwell');
  }
});

test('the aligned dwell is contiguous at both the head and the tail of every cycle', () => {
  const dwell = DEFAULT_CONFIG.alignedDwellMs;
  for (let c = 0; c < 20; c++) {
    const base = c * CYCLE_MS;
    for (let t = 0; t < dwell; t += 5) {
      const a = alignmentAt(base + t, DEFAULT_CONFIG);
      assert.ok(allZero(a), `head dwell broken at cycle ${c} t=${t}`);
      assert.equal(a.phase, 'aligned-dwell');
    }
    for (let t = CYCLE_MS - dwell; t < CYCLE_MS; t += 5) {
      const a = alignmentAt(base + t, DEFAULT_CONFIG);
      assert.ok(allZero(a), `tail dwell broken at cycle ${c} t=${t}`);
      assert.equal(a.phase, 'aligned-dwell');
    }
  }
});

test('aligned dwell puts the blob at stage center with both crosses concentric at nominal', () => {
  const a = alignmentAt(0, DEFAULT_CONFIG);
  assert.equal(a.x, STAGE_CENTER.x);
  assert.equal(a.y, STAGE_CENTER.y);
  assert.deepEqual(a.crossAArmsDeg, [0, 90]);
  assert.deepEqual(a.crossBArmsDeg, [45, 135]);
});

test('a 10fps camera sees at least 8 contiguous aligned frames per cycle boundary', () => {
  const frameMs = 1000 / 10;
  for (let c = 1; c < 20; c++) {
    // Tail dwell of cycle c-1 joins the head dwell of cycle c with no gap.
    const boundary = c * CYCLE_MS;
    let run = 0;
    for (let t = boundary - 2000; t < boundary + 2000; t += frameMs) {
      if (allZero(alignmentAt(t, DEFAULT_CONFIG))) run++;
      else if (run > 0) break;
    }
    assert.ok(run >= 8, `only ${run} contiguous aligned frames across boundary ${c}`);
  }
});

test('planCycle exposes the per-cycle drift window and is reproducible', () => {
  const plan = planCycle(3, DEFAULT_CONFIG);
  assert.equal(plan.cycleIndex, 3);
  assert.equal(plan.cycleMs, CYCLE_MS);
  assert.equal(plan.alignedDwellMs, DEFAULT_CONFIG.alignedDwellMs);
  assert.equal(plan.driftMs, CYCLE_MS - 2 * DEFAULT_CONFIG.alignedDwellMs);
  assert.ok(plan.driftMs > 0);
  assert.equal(JSON.stringify(plan), JSON.stringify(planCycle(3, DEFAULT_CONFIG)));
});

test('rng is a deterministic pure function of its seed', () => {
  const r1 = makeRng(42);
  const r2 = makeRng(42);
  const seqA = [r1(), r1(), r1(), r1()];
  assert.deepEqual(seqA, [r2(), r2(), r2(), r2()]);
  for (const v of seqA) assert.ok(v >= 0 && v < 1, `rng out of [0,1): ${v}`);
  assert.notEqual(seqA[0], makeRng(43)());
});

// ---------------------------------------------------------------------------
// Four-factor dynamics
// ---------------------------------------------------------------------------

function sampleCycle(cycleIndex, cfg = DEFAULT_CONFIG, stepMs = 10) {
  const out = [];
  for (let t = 0; t < cfg.cycleMs; t += stepMs) {
    out.push(alignmentAt(cycleIndex * cfg.cycleMs + t, cfg));
  }
  return out;
}

function peak(samples, key) {
  return samples.reduce((m, s) => Math.max(m, Math.abs(s[key])), 0);
}

test('reduced safe limits are declared: offsets <= 0.06 normalized, angles <= 12 deg', () => {
  assert.ok(DEFAULT_CONFIG.offsetMaxNorm <= 0.06, 'offset limit must not exceed 0.06');
  assert.ok(DEFAULT_CONFIG.angleMaxDeg <= 12, 'angle limit must not exceed 12 deg');
  assert.ok(DEFAULT_CONFIG.offsetMinNorm > 0 && DEFAULT_CONFIG.offsetMinNorm < DEFAULT_CONFIG.offsetMaxNorm);
  assert.ok(DEFAULT_CONFIG.angleMinDeg > 0 && DEFAULT_CONFIG.angleMinDeg < DEFAULT_CONFIG.angleMaxDeg);
});

test('all four factors vary non-trivially inside every cycle', () => {
  for (let c = 0; c < 40; c++) {
    const s = sampleCycle(c);
    const minimumVisibleOffset = DEFAULT_CONFIG.offsetMinNorm / 2;
    assert.ok(peak(s, 'dx') >= minimumVisibleOffset,
      `cycle ${c} mirrorA peak ${peak(s, 'dx')} too small`);
    assert.ok(peak(s, 'dy') >= minimumVisibleOffset,
      `cycle ${c} mirrorB peak ${peak(s, 'dy')} too small`);
    assert.ok(peak(s, 'crossADeg') >= 2, `cycle ${c} crossA peak ${peak(s, 'crossADeg')} too small`);
    assert.ok(peak(s, 'crossBDeg') >= 2, `cycle ${c} crossB peak ${peak(s, 'crossBDeg')} too small`);
    assert.ok(s.some((a) => a.phase === 'drift'), `cycle ${c} never leaves the dwell`);
  }
});

test('factors never exceed the safe limits over a long run', () => {
  for (let t = 0; t <= 300 * CYCLE_MS; t += 11) {
    const a = alignmentAt(t, DEFAULT_CONFIG);
    assert.ok(Math.abs(a.dx) <= DEFAULT_CONFIG.offsetMaxNorm + EPS, `dx ${a.dx} at t=${t}`);
    assert.ok(Math.abs(a.dy) <= DEFAULT_CONFIG.offsetMaxNorm + EPS, `dy ${a.dy} at t=${t}`);
    assert.ok(Math.abs(a.crossADeg) <= DEFAULT_CONFIG.angleMaxDeg + EPS, `crossA ${a.crossADeg} at t=${t}`);
    assert.ok(Math.abs(a.crossBDeg) <= DEFAULT_CONFIG.angleMaxDeg + EPS, `crossB ${a.crossBDeg} at t=${t}`);
    assert.ok(Number.isFinite(a.x) && Number.isFinite(a.y));
  }
});

test('both mirror signs and both cross-rotation signs occur across cycles', () => {
  const seen = { dxPos: false, dxNeg: false, dyPos: false, dyNeg: false,
                 aPos: false, aNeg: false, bPos: false, bNeg: false };
  for (let c = 0; c < 60; c++) {
    const mid = alignmentAt(c * CYCLE_MS + CYCLE_MS / 2, DEFAULT_CONFIG);
    if (mid.dx > 0) seen.dxPos = true; else if (mid.dx < 0) seen.dxNeg = true;
    if (mid.dy > 0) seen.dyPos = true; else if (mid.dy < 0) seen.dyNeg = true;
    if (mid.crossADeg > 0) seen.aPos = true; else if (mid.crossADeg < 0) seen.aNeg = true;
    if (mid.crossBDeg > 0) seen.bPos = true; else if (mid.crossBDeg < 0) seen.bNeg = true;
  }
  for (const [k, v] of Object.entries(seen)) assert.ok(v, `sign case ${k} never observed`);
});

test('cycles are reproducible but not identical to each other', () => {
  const sigs = new Set();
  for (let c = 0; c < 60; c++) {
    const mid = alignmentAt(c * CYCLE_MS + CYCLE_MS / 2, DEFAULT_CONFIG);
    sigs.add([mid.dx, mid.dy, mid.crossADeg, mid.crossBDeg].map((v) => v.toFixed(6)).join(','));
  }
  assert.ok(sigs.size >= 55, `only ${sigs.size} distinct cycle shapes over 60 cycles`);
});

test('motion is smooth with no jump at the cycle boundary', () => {
  const step = 1000 / 60;
  let prev = alignmentAt(0, DEFAULT_CONFIG);
  let maxOffsetStep = 0;
  let maxAngleStep = 0;
  for (let t = step; t <= 60 * CYCLE_MS; t += step) {
    const a = alignmentAt(t, DEFAULT_CONFIG);
    maxOffsetStep = Math.max(maxOffsetStep, Math.hypot(a.dx - prev.dx, a.dy - prev.dy));
    maxAngleStep = Math.max(maxAngleStep,
      Math.abs(a.crossADeg - prev.crossADeg), Math.abs(a.crossBDeg - prev.crossBDeg));
    prev = a;
  }
  assert.ok(maxOffsetStep < 0.004, `max 60fps offset step ${maxOffsetStep} is not smooth`);
  assert.ok(maxAngleStep < 0.4, `max 60fps angle step ${maxAngleStep} deg is not smooth`);
});

test('drift enters and leaves the dwell with vanishing velocity', () => {
  const dwell = DEFAULT_CONFIG.alignedDwellMs;
  const drift = CYCLE_MS - 2 * dwell;
  for (let c = 0; c < 10; c++) {
    const base = c * CYCLE_MS;
    for (const edge of [dwell, dwell + drift]) {
      for (const off of [1, 2, 5, 10]) {
        const inside = edge === dwell ? base + edge + off : base + edge - off;
        const a = alignmentAt(inside, DEFAULT_CONFIG);
        // 10 ms after leaving a dwell the motion must still be near zero.
        assert.ok(Math.abs(a.dx) < 0.01 && Math.abs(a.dy) < 0.01,
          `abrupt offset ${a.dx},${a.dy} at ${off}ms from dwell edge (cycle ${c})`);
        assert.ok(Math.abs(a.crossADeg) < 1 && Math.abs(a.crossBDeg) < 1,
          `abrupt rotation at ${off}ms from dwell edge (cycle ${c})`);
      }
    }
  }
});

test('same seed is deterministic, different seed diverges', () => {
  const a = { ...DEFAULT_CONFIG, seed: 20261201 };
  const b = { ...DEFAULT_CONFIG, seed: 20261201 };
  const c = { ...DEFAULT_CONFIG, seed: 777 };
  let diverged = false;
  for (let t = 0; t < 3 * CYCLE_MS; t += 17) {
    const pa = alignmentAt(t, a);
    const pb = alignmentAt(t, b);
    assert.deepEqual(pa.factors, pb.factors);
    const pc = alignmentAt(t, c);
    if (pc.dx !== pa.dx || pc.crossADeg !== pa.crossADeg) diverged = true;
  }
  assert.ok(diverged, 'a different seed produced an identical trajectory');
});

test('alignmentAt is pure: no config mutation, no drift between calls', () => {
  const cfg = { ...DEFAULT_CONFIG };
  const snapshot = JSON.stringify(cfg);
  const first = JSON.stringify(alignmentAt(4321, cfg));
  assert.equal(first, JSON.stringify(alignmentAt(4321, cfg)));
  assert.equal(JSON.stringify(cfg), snapshot);
  assert.equal(JSON.stringify(planCycle(7, cfg)), JSON.stringify(planCycle(7, cfg)));
});

test('planCycle publishes per-factor amplitudes for harness sampling', () => {
  const plan = planCycle(11, DEFAULT_CONFIG);
  for (const f of FACTORS) {
    const comp = plan.factors[f];
    assert.ok(comp, `plan is missing factor ${f}`);
    assert.ok(Number.isFinite(comp.amp1) && Number.isFinite(comp.amp2));
    const limit = f === 'mirrorA' || f === 'mirrorB'
      ? DEFAULT_CONFIG.offsetMaxNorm : DEFAULT_CONFIG.angleMaxDeg;
    const min = f === 'mirrorA' || f === 'mirrorB'
      ? DEFAULT_CONFIG.offsetMinNorm : DEFAULT_CONFIG.angleMinDeg;
    assert.ok(Math.abs(comp.amp1) + Math.abs(comp.amp2) <= limit + EPS,
      `factor ${f} amplitude sum exceeds its limit`);
    assert.ok(Math.abs(comp.amp1) >= min - EPS, `factor ${f} primary amplitude below minimum`);
  }
});
