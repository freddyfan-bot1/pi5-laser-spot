// Removable plus and manual knobs (V3 spec SIM05, SIM06, SIM08).
import test from 'node:test';
import assert from 'node:assert/strict';
import { makeRng } from '../web/motion.js';
import { KNOBS, SCENARIO_DEFAULTS, createScenario } from '../web/scenario.js';

const AT = { dx: 0, dy: 0 };
const started = (options, rng) => {
  const s = createScenario(options, rng);
  s.start(0);
  return s;
};
const removals = (s, until) => {
  const starts = [];
  let was = true;
  for (let t = 0; t <= until; t += 100) {
    s.tick(t);
    if (was && !s.plusInstalled) starts.push(t);
    was = s.plusInstalled;
  }
  return starts;
};

test('starts installed, drifting, and never removes the plus by itself', () => {
  const s = started();
  assert.equal(SCENARIO_DEFAULTS.autoRemoval, false);
  assert.deepEqual(removals(s, 600000), []);
  assert.equal(s.manualOffset, null);
});

test('removal lasts 2000 ms and a repeated trigger neither extends nor shortens it', () => {
  const s = started();
  assert.equal(s.apply({ type: 'remove_plus' }, 1000, AT), true);
  assert.equal(s.apply({ type: 'remove_plus' }, 2500, AT), false);
  s.tick(2999);
  assert.equal(s.plusInstalled, false);
  s.tick(3000);
  assert.equal(s.plusInstalled, true);
  assert.deepEqual(s.snapshot().events.map((e) => [e.type, e.atMs]),
    [['plus_removed', 1000], ['plus_restored', 3000]]);
});

test('auto removal starts every 10-30 s and replays from a seed', () => {
  const run = (seed) => removals(started({ autoRemoval: true }, makeRng(seed)), 600000);
  const starts = run(7);
  assert.ok(starts.length >= 20);
  starts.forEach((t, i) => {
    const gap = t - (i ? starts[i - 1] : 0);
    assert.ok(gap >= 9900 && gap <= 30100, `gap ${gap}`);
  });
  assert.deepEqual(run(7), starts);
  assert.notDeepEqual(run(8), starts);
});

for (const [name, command] of [
  ['switching auto off', { type: 'auto', enabled: false }],
  ['reset', { type: 'reset' }],
]) {
  test(`${name} cancels the schedule and restores the plus`, () => {
    const s = started({ autoRemoval: true, autoIntervalMs: [10000, 10000] });
    s.tick(10000);
    assert.equal(s.plusInstalled, false);
    s.apply(command, 10500, AT);
    assert.equal(s.plusInstalled, true);
    for (let t = 10500; t < 200000; t += 100) {
      s.tick(t);
      assert.equal(s.plusInstalled, true);
    }
  });
}

test('each knob moves only its own axis: CW right/down, CCW left/up', () => {
  const step = SCENARIO_DEFAULTS.knobStepPx;
  assert.equal(step, 3 / (640 / 800));
  for (const id of ['A-X', 'A-Y', 'B-X', 'B-Y']) {
    for (const [rotation, sign] of [['CW', 1], ['CCW', -1]]) {
      const s = started();
      s.apply({ type: 'knob', knob: id, rotation }, 0, { dx: 5, dy: -4 });
      const want = id.endsWith('X') ? { dx: 5 + sign * step, dy: -4 } : { dx: 5, dy: -4 + sign * step };
      assert.deepEqual(s.manualOffset, want, `${id} ${rotation}`);
      assert.equal(s.snapshot().knobSteps[id], sign);
    }
  }
  assert.deepEqual(Object.keys(KNOBS), ['A-X', 'A-Y', 'B-X', 'B-Y']);
});

test('later clicks build on the manual position, not on the drift', () => {
  const s = started();
  s.apply({ type: 'knob', knob: 'A-X', rotation: 'CW' }, 0, AT);
  s.apply({ type: 'knob', knob: 'B-X', rotation: 'CW' }, 100, { dx: -20, dy: 9 });
  assert.deepEqual(s.manualOffset, { dx: 7.5, dy: 0 });
});

test('manual offset stays inside the radial limit without moving the other axis', () => {
  const s = started();
  const click = (knob) => s.apply({ type: 'knob', knob, rotation: 'CW' }, 0, AT);
  for (let i = 0; i < 5; i++) click('A-Y');
  for (let i = 0; i < 30; i++) click('A-X');
  const { dx, dy } = s.manualOffset;
  assert.equal(dy, 18.75);
  assert.ok(Math.abs(Math.hypot(dx, dy) - SCENARIO_DEFAULTS.manualLimitPx) < 1e-9);
});

test('removal works in manual mode and does not move the spot', () => {
  const s = started();
  s.apply({ type: 'knob', knob: 'A-X', rotation: 'CW' }, 0, AT);
  const before = s.manualOffset;
  s.apply({ type: 'remove_plus' }, 100, AT);
  assert.equal(s.plusInstalled, false);
  assert.deepEqual(s.manualOffset, before);
});

test('reset returns to drift with cleared knob counts', () => {
  const s = started();
  s.apply({ type: 'knob', knob: 'B-Y', rotation: 'CCW' }, 0, AT);
  s.apply({ type: 'reset' }, 100, AT);
  assert.equal(s.snapshot().mode, 'drift');
  assert.deepEqual(Object.values(s.snapshot().knobSteps), [0, 0, 0, 0]);
});

test('losing the control server restores the start-up auto setting', () => {
  const on = started({ autoRemoval: true });
  on.apply({ type: 'auto', enabled: false }, 0, AT);
  on.restoreStartup(100);
  assert.equal(on.snapshot().autoRemoval, true);
  const off = started();
  off.apply({ type: 'auto', enabled: true }, 0, AT);
  off.apply({ type: 'knob', knob: 'A-X', rotation: 'CW' }, 0, AT);
  off.restoreStartup(100);
  assert.equal(off.snapshot().autoRemoval, false);
  assert.equal(off.manualOffset, null);
});

test('malformed commands change nothing', () => {
  const s = started();
  for (const c of [null, {}, { type: 'rotate_cross' }, { type: 'knob', knob: 'C-X', rotation: 'CW' },
    { type: 'knob', knob: 'toString', rotation: 'CW' }, { type: 'knob', knob: 'A-X', rotation: 'UP' }]) {
    assert.equal(s.apply(c, 0, AT), false);
  }
  assert.equal(s.manualOffset, null);
  assert.throws(() => createScenario({ autoIntervalMs: [1000, 5000] }));
});
