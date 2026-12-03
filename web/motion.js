// Pure four-factor optical-alignment module for the Pi 5 kiosk simulator.
//
// Same file is imported by the browser (<script type="module">) and by the
// Node test suite, so the deployed page runs exactly the tested logic.
//
// The kiosk renders a synthetic IR-catcher image: one bright blob (the
// effective circle) overlaid by two dark orthogonal crosses that together form
// a 米 pattern. Four factors are observable:
//
//   mirrorA -> dx         horizontal blob-centre offset (normalized)
//   mirrorB -> dy         vertical blob-centre offset (normalized)
//   crossA  -> crossADeg  angular deviation of the 0/90 deg cross
//   crossB  -> crossBDeg  angular deviation of the 45/135 deg cross
//
// This is a PoC observability contract only; it does not claim any particular
// real-hardware knob direction.
//
// Coordinate space is normalized [0,1] stage coordinates, origin top-left.

export const CYCLE_MS = 10000;
export const STAGE_CENTER = Object.freeze({ x: 0.5, y: 0.5 });
export const FACTORS = Object.freeze(['mirrorA', 'mirrorB', 'crossA', 'crossB']);
export const CROSS_A_NOMINAL_DEG = Object.freeze([0, 90]);
export const CROSS_B_NOMINAL_DEG = Object.freeze([45, 135]);

export const DEFAULT_CONFIG = Object.freeze({
  cycleMs: CYCLE_MS,
  // Contiguous perfectly-aligned dwell at both the head and the tail of every
  // cycle; the tail of cycle n joins the head of cycle n+1 with no gap.
  alignedDwellMs: 900,
  // Safe excursion limits. Offsets are normalized stage units, angles degrees.
  offsetMinNorm: 0.04,
  offsetMaxNorm: 0.12,
  angleMinDeg: 4,
  angleMaxDeg: 12,
  seed: 20261201,
});

/** mulberry32: small, fast, deterministic PRNG. Returns values in [0,1). */
export function makeRng(seed) {
  let a = (seed >>> 0) || 0x9e3779b9;
  return function rng() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Mix the base seed with the cycle index: independent but reproducible cycles. */
function cycleSeed(baseSeed, cycleIndex) {
  let h = (baseSeed >>> 0) ^ Math.imul(cycleIndex >>> 0, 0x9e3779b1);
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return (h ^ (h >>> 16)) >>> 0;
}

function resolveConfig(config) {
  const cfg = { ...DEFAULT_CONFIG, ...(config || {}) };
  if (!(cfg.cycleMs > 0)) throw new Error('cycleMs must be positive');
  if (!(cfg.alignedDwellMs > 0) || 2 * cfg.alignedDwellMs >= cfg.cycleMs) {
    throw new Error('two aligned dwells must fit inside the cycle');
  }
  if (!(cfg.offsetMinNorm > 0) || cfg.offsetMinNorm >= cfg.offsetMaxNorm) {
    throw new Error('offsetMinNorm must be positive and below offsetMaxNorm');
  }
  if (!(cfg.angleMinDeg > 0) || cfg.angleMinDeg >= cfg.angleMaxDeg) {
    throw new Error('angleMinDeg must be positive and below angleMaxDeg');
  }
  return cfg;
}

// Drift envelope harmonics. sin(k*PI*u)^3 is zero with zero first and second
// derivative at u=0 and u=1 for any integer k, so every factor leaves and
// re-enters the aligned dwell with vanishing velocity: no boundary jump.
function lobe(u, k) {
  const s = Math.sin(k * Math.PI * u);
  return s * s * s;
}

/**
 * One factor's drift waveform.
 * amp1 rides the single lobe (peaks at u=0.5), amp2 a faster harmonic whose
 * contribution vanishes at u=0.5, so |value| peaks at >= |amp1| and the sum
 * |amp1|+|amp2| is the hard safe limit.
 */
function factorValue(comp, u) {
  return comp.amp1 * lobe(u, 1) + comp.amp2 * lobe(u, comp.lobes2);
}

function planFactor(rng, min, max) {
  // Primary amplitude keeps headroom so the harmonic can never breach `max`.
  const amp1 = min + rng() * (max * 0.75 - min);
  const amp2 = rng() * (max - amp1);
  const sign1 = rng() < 0.5 ? -1 : 1;
  const sign2 = rng() < 0.5 ? -1 : 1;
  const lobes2 = rng() < 0.5 ? 2 : 3;
  return { amp1: sign1 * amp1, amp2: sign2 * amp2, lobes2 };
}

/**
 * Deterministic drift plan for one cycle.
 * Returns { cycleIndex, seed, cycleMs, alignedDwellMs, driftMs }.
 */
export function planCycle(cycleIndex, config) {
  const cfg = resolveConfig(config);
  const seed = cycleSeed(cfg.seed, cycleIndex);
  const rng = makeRng(seed);

  // Draw order is fixed so a cycle's factor plan is reproducible from the seed.
  const factors = {
    mirrorA: planFactor(rng, cfg.offsetMinNorm, cfg.offsetMaxNorm),
    mirrorB: planFactor(rng, cfg.offsetMinNorm, cfg.offsetMaxNorm),
    crossA: planFactor(rng, cfg.angleMinDeg, cfg.angleMaxDeg),
    crossB: planFactor(rng, cfg.angleMinDeg, cfg.angleMaxDeg),
  };

  return {
    cycleIndex,
    seed,
    cycleMs: cfg.cycleMs,
    alignedDwellMs: cfg.alignedDwellMs,
    driftMs: cfg.cycleMs - 2 * cfg.alignedDwellMs,
    factors,
  };
}

/**
 * The four factors at absolute time t (ms) since the simulation epoch.
 * Shape is the sampling contract for a future detector/evidence harness.
 */
export function alignmentAt(tMs, config) {
  const cfg = resolveConfig(config);
  const t = Number.isFinite(tMs) && tMs > 0 ? tMs : 0;
  const cycleIndex = Math.floor(t / cfg.cycleMs);
  const cycleTimeMs = t - cycleIndex * cfg.cycleMs;
  const plan = planCycle(cycleIndex, cfg);

  const u = (cycleTimeMs - plan.alignedDwellMs) / plan.driftMs;
  const drifting = u > 0 && u < 1;

  const dx = drifting ? factorValue(plan.factors.mirrorA, u) : 0;
  const dy = drifting ? factorValue(plan.factors.mirrorB, u) : 0;
  const crossADeg = drifting ? factorValue(plan.factors.crossA, u) : 0;
  const crossBDeg = drifting ? factorValue(plan.factors.crossB, u) : 0;

  return {
    dx,
    dy,
    crossADeg,
    crossBDeg,
    x: STAGE_CENTER.x + dx,
    y: STAGE_CENTER.y + dy,
    crossAArmsDeg: [CROSS_A_NOMINAL_DEG[0] + crossADeg, CROSS_A_NOMINAL_DEG[1] + crossADeg],
    crossBArmsDeg: [CROSS_B_NOMINAL_DEG[0] + crossBDeg, CROSS_B_NOMINAL_DEG[1] + crossBDeg],
    factors: { mirrorA: dx, mirrorB: dy, crossA: crossADeg, crossB: crossBDeg },
    aligned: dx === 0 && dy === 0 && crossADeg === 0 && crossBDeg === 0,
    phase: drifting ? 'drift' : 'aligned-dwell',
    cycleIndex,
    cycleTimeMs,
    progress: cycleTimeMs / cfg.cycleMs,
  };
}
