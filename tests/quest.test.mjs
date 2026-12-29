// Runs the Quest panel's own script against a tiny stand-in DOM.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const source = readFileSync(new URL('../detector/quest_panel.py', import.meta.url), 'utf8');
const script = /<script>\n([\s\S]*?)<\/script>/.exec(source)[1];

function element() {
  const node = {
    textContent: '', className: '', hidden: false, style: {}, children: [],
    classList: { toggle() {} }, addEventListener() {},
    setAttribute(name, value) { if (name === 'class') node.className = value; },
    append(...kids) { node.children.push(...kids); },
    replaceChildren() { node.children = []; },
    querySelector() { node.inner ??= element(); return node.inner; },
  };
  return node;
}

function panel() {
  const nodes = {};
  const $ = (id) => (nodes[id] ??= element());
  const window = {};
  vm.runInNewContext(script, {
    window, document: { getElementById: $, createElement: element, addEventListener() {} },
    location: { protocol: 'http:', hostname: 'pi' }, setTimeout() {}, clearTimeout() {},
    fetch: () => new Promise(() => {}),
  });
  return { $, apply: window.questPanel.applySnapshot };
}

const turn = {
  mirror: 'A', knob: 'A-X', position: 'upper_right', rotation: 'CCW', target_direction: 'left',
  mapping_profile: 'simulator', mapping_verified: false, message: '請逆時針微調偏轉鏡 A 右上方旋鈕',
};
const removed = { status: 'removed', plus_pattern_detected: false, message: '校正十字未安裝' };
const adjust = (over = {}) => ({
  seq: 1, age_ms: 50, valid: true, stale: false, status: 'please_adjust', confidence: 0.7,
  findings: [{ part: 'mirror_a', direction: 'left', magnitude: 9, unit: 'px', text: '偏轉鏡 A：向左 9.0 px' }],
  cross_detection: removed, knob_guidance: [turn], ...over,
});

test('a trusted turn lights its knob, with direction and the unverified note', () => {
  const { $, apply } = panel();
  apply(adjust());
  assert.equal($('knobs').hidden, false);
  assert.equal($('knob-text').textContent, turn.message);
  assert.match($('knob-note').textContent, /尚未在實體鏡驗證/);
  assert.equal($('knob-A-upper_right').className, 'on');
  assert.equal($('knob-A-upper_right').inner.textContent, '↺');
  assert.equal($('knob-B-lower_left').className, '');
  apply(adjust({ seq: 2, knob_guidance: [{ ...turn, mapping_verified: true }] }));
  assert.doesNotMatch($('knob-note').textContent, /尚未/);
});

test('knobs the diagram does not draw are given as text only', () => {
  const { $, apply } = panel();
  apply(adjust());
  assert.equal($('knob-diagram').hidden, false);
  const message = '請順時針微調偏轉鏡 A 靠近使用者的旋鈕（A1）';
  apply(adjust({ seq: 2, knob_guidance: [{ ...turn, knob: 'A1', position: 'near', rotation: 'CW',
    mapping_profile: 'mockup', mapping_verified: true, message }] }));
  assert.equal($('knobs').hidden, false);
  assert.equal($('knob-diagram').hidden, true);
  assert.equal($('knob-text').textContent, message);
  assert.equal($('knob-A-upper_right').className, '');
});

test('aligned and a missing plus are shown as two separate states', () => {
  const { $, apply } = panel();
  apply(adjust({ status: 'aligned', findings: [], knob_guidance: [] }));
  assert.equal($('status').textContent, '已對準');
  assert.equal($('cross').textContent, '校正十字未安裝');
  assert.equal($('cross').className, 'cross removed');
  assert.equal($('knobs').hidden, true);
});

test('stale, invalid and malformed results clear old knob and cross claims', () => {
  for (const next of [adjust({ seq: 2, stale: true }), adjust({ seq: 2, valid: false, cross_detection: null }), {}]) {
    const { $, apply } = panel();
    apply(adjust());
    apply(next);
    assert.equal($('knobs').hidden, true);
    assert.equal($('knob-text').textContent, '');
    assert.equal($('knob-A-upper_right').className, '');
    assert.equal($('cross').hidden, true);
  }
});

test('an older detector without the new fields still works', () => {
  const { $, apply } = panel();
  apply(adjust({ cross_detection: undefined, knob_guidance: undefined }));
  assert.equal($('status').textContent, '請調整');
  assert.equal($('knobs').hidden, true);
  assert.equal($('cross').hidden, true);
});
