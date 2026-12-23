// Operator test scenarios layered on top of the untouched motion.js drift:
//   * removable plus: hidden for a fixed time, then restored automatically
//   * manual knobs:   four virtual mirror knobs that move the spot in steps
//
// Pure state machine: no DOM, no timers, no wall clock. The caller passes a
// monotonic `now` (ms). Nothing here is ever visible to the detector.

export const SCENARIO_DEFAULTS = Object.freeze({
  removalDurationMs: 2000,
  // Random removal is off unless asked for; interval is start-to-start.
  autoRemoval: false,
  autoIntervalMs: Object.freeze([10000, 30000]),
  // 3 px / 28 px in 640-wide analysis space, times 800/640, in stage px.
  knobStepPx: 3.75,
  manualLimitPx: 35,
});

// Direction of the spot for a clockwise turn (stage px, y grows downward).
// PoC mapping from the knob slide; not verified against the real mirrors.
export const KNOBS = Object.freeze({
  'A-X': Object.freeze({ mirror: 'A', position: 'upper_right', axis: 'x', cw: 1 }),
  'A-Y': Object.freeze({ mirror: 'A', position: 'lower_left', axis: 'y', cw: 1 }),
  'B-X': Object.freeze({ mirror: 'B', position: 'upper_right', axis: 'x', cw: 1 }),
  'B-Y': Object.freeze({ mirror: 'B', position: 'lower_left', axis: 'y', cw: 1 }),
});

const MAX_EVENTS = 20;

function resolve(options) {
  const cfg = { ...SCENARIO_DEFAULTS, ...(options || {}) };
  const [lo, hi] = cfg.autoIntervalMs;
  if (!(cfg.removalDurationMs > 0)) throw new Error('removalDurationMs must be positive');
  if (!(lo > cfg.removalDurationMs) || !(hi >= lo)) {
    throw new Error('autoIntervalMs must be [lo, hi] with removalDurationMs < lo <= hi');
  }
  if (!(cfg.knobStepPx > 0) || !(cfg.manualLimitPx > 0)) {
    throw new Error('knobStepPx and manualLimitPx must be positive');
  }
  return cfg;
}

/** `rng` returns [0,1); pass a seeded one for a replayable schedule. */
export function createScenario(options, rng = Math.random) {
  const cfg = resolve(options);
  let removeUntil = null; // null = plus installed
  let auto = false;
  let nextAutoAt = null;
  let manual = null; // {dx, dy} stage px from the ring centre, or null = drift
  let knobSteps = {};
  let events = [];
  let eventSeq = 0;

  const record = (type, now) => {
    eventSeq += 1;
    events = [...events, { seq: eventSeq, type, atMs: now }].slice(-MAX_EVENTS);
  };
  const clearKnobs = () => {
    manual = null;
    knobSteps = Object.fromEntries(Object.keys(KNOBS).map((id) => [id, 0]));
  };
  const schedule = (now) => {
    const [lo, hi] = cfg.autoIntervalMs;
    nextAutoAt = now + lo + rng() * (hi - lo);
  };
  const restore = (now) => {
    if (removeUntil === null) return;
    removeUntil = null;
    record('plus_restored', now);
  };

  /** Returns false, leaving the running event untouched, while already removed. */
  function removePlus(now) {
    if (removeUntil !== null) return false;
    removeUntil = now + cfg.removalDurationMs;
    record('plus_removed', now);
    return true;
  }

  function tick(now) {
    if (removeUntil !== null && now >= removeUntil) restore(now);
    if (auto && now >= nextAutoAt) {
      removePlus(now);
      schedule(now);
    }
  }

  /** Turning it off also cancels a removal in progress. */
  function setAuto(enabled, now) {
    if (enabled === auto) return;
    auto = enabled;
    if (auto) schedule(now);
    else {
      nextAutoAt = null;
      restore(now);
    }
  }

  /**
   * One click of a knob. `current` is the spot offset now on screen, so leaving
   * drift never jumps. Only the turned axis moves, up to the radial limit.
   */
  function turnKnob(id, rotation, current) {
    const knob = Object.hasOwn(KNOBS, id) ? KNOBS[id] : null;
    const turn = { CW: 1, CCW: -1 }[rotation];
    if (!knob || !turn) return false;
    const from = manual || { dx: current.dx, dy: current.dy };
    const key = knob.axis === 'x' ? 'dx' : 'dy';
    const other = knob.axis === 'x' ? from.dy : from.dx;
    const room = Math.sqrt(Math.max(0, cfg.manualLimitPx ** 2 - other ** 2));
    const wanted = from[key] + turn * knob.cw * cfg.knobStepPx;
    manual = { ...from, [key]: Math.min(room, Math.max(-room, wanted)) };
    knobSteps[id] += turn;
    return true;
  }

  /** Back to the stock drift, plus installed, no schedule. */
  function reset(now) {
    setAuto(false, now);
    restore(now);
    clearKnobs();
  }

  /** Undo everything an operator did: reset, then the start-up auto setting. */
  function restoreStartup(now) {
    reset(now);
    setAuto(cfg.autoRemoval, now);
  }

  /** Apply one {type, ...} command. Unknown or malformed commands do nothing. */
  function apply(command, now, current) {
    tick(now);
    switch (command && command.type) {
      case 'remove_plus': return removePlus(now);
      case 'auto': setAuto(command.enabled === true, now); return true;
      case 'knob': return turnKnob(command.knob, command.rotation, current);
      case 'reset': reset(now); return true;
      default: return false;
    }
  }

  clearKnobs();

  return Object.freeze({
    tick,
    apply,
    start: (now) => setAuto(cfg.autoRemoval, now),
    restoreStartup,
    get plusInstalled() { return removeUntil === null; },
    get manualOffset() { return manual && { ...manual }; },
    snapshot: () => ({
      plusInstalled: removeUntil === null,
      autoRemoval: auto,
      mode: manual ? 'manual' : 'drift',
      manualOffset: manual && { ...manual },
      knobSteps: { ...knobSteps },
      events: events.map((e) => ({ ...e })),
    }),
  });
}
