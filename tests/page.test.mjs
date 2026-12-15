// The kiosk page must consume the tested module, never a forked copy.
//
// Supersedes the old green-spot / green quadrant-target page contract: the
// page is now a pure-image IR-catcher composite driven by alignmentAt().
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const html = readFileSync(root + 'web/index.html', 'utf8');

test('page imports the shared alignment module as an ES module', () => {
  assert.match(html, /<script type="module">/);
  assert.match(html, /import\s*\{[^}]*alignmentAt[^}]*\}\s*from\s*'\.\/motion\.js'/);
  assert.match(html, /CROSS_A_NOMINAL_DEG/, 'nominal cross angles must come from the module');
  assert.match(html, /CROSS_B_NOMINAL_DEG/, 'nominal cross angles must come from the module');
});

test('page does not fork the alignment logic', () => {
  for (const forbidden of [
    'function alignmentAt', 'function planCycle', 'function lobe',
    'function factorValue', 'mulberry32', 'Math.imul',
  ]) {
    assert.ok(!html.includes(forbidden), `index.html must not reimplement ${forbidden}`);
  }
});

test('kiosk stage is a dark 800x480 image surface with no controls and no text', () => {
  assert.match(html, /const STAGE_W = 800;/);
  assert.match(html, /const STAGE_H = 480;/);
  assert.match(html, /background:\s*#000/);
  assert.ok(!/<button/i.test(html), 'kiosk page must not contain buttons');
  assert.ok(!/<input/i.test(html), 'kiosk page must not contain inputs');
  assert.ok(!/<select/i.test(html), 'kiosk page must not contain selects');
  assert.ok(!/<label/i.test(html), 'kiosk page must not contain labels');
  assert.ok(!/ctx\.fillText\(/.test(html), 'kiosk page must not paint instructional text');
  assert.match(html, /const SHOW_HUD = q\.get\('hud'\) === '1';/, 'debug HUD must be off by default');
});

test('page has no external network dependency', () => {
  assert.ok(!/src="https?:/i.test(html));
  assert.ok(!/href="https?:/i.test(html));
  assert.ok(!/@import/i.test(html));
});

test('page renders a bright IR-catcher blob with an effective circle', () => {
  assert.match(html, /function drawCatcherBlob\(/);
  assert.match(html, /const BLOB_RADIUS_PX = num\('blobR',/);
  assert.match(html, /createRadialGradient/, 'the blob must be a luminance falloff, not a flat disc');
  assert.match(html, /const EFFECTIVE_RADIUS_PX/, 'the lit effective circle must be an explicit radius');
});

test('default green glow is physically calibrated to an 8 mm outer diameter', () => {
  assert.match(html, /const PANEL_DIAGONAL_MM = 127;/,
    'the installed 5-inch panel diagonal must be explicit');
  assert.match(html, /const TARGET_GLOW_DIAMETER_MM = 8;/,
    'the requested 0.8 cm diameter must be explicit');
  assert.match(html, /Math\.hypot\(STAGE_W, STAGE_H\) \/ PANEL_DIAGONAL_MM/,
    'pixel pitch must derive from the fixed 800x480 stage and 5-inch panel');
  assert.match(html, /TARGET_GLOW_DIAMETER_MM \* PX_PER_MM \/ 2/,
    'blob radius must be half of the calibrated physical diameter');
});

test('page overlays two dark orthogonal crosses forming the mi-pattern', () => {
  assert.match(html, /function drawCrossPair\(/);
  assert.match(html, /function drawCrossArm\(/);
  assert.match(html, /CROSS_A_NOMINAL_DEG\.map\(\(deg\) => deg \+ a\.crossADeg\)|a\.crossAArmsDeg/,
    'cross A must be driven by the crossA factor');
  assert.match(html, /CROSS_B_NOMINAL_DEG\.map\(\(deg\) => deg \+ a\.crossBDeg\)|a\.crossBArmsDeg/,
    'cross B must be driven by the crossB factor');
  assert.match(html, /const CROSS_A_COLOR = '#0[0-9a-f]{5}';/i, 'cross A must be dark');
  assert.match(html, /const CROSS_B_COLOR = '#1[0-9a-f]{5}';/i, 'cross B must be dark');
  assert.match(html, /ctx\.clip\(\)/, 'the dark crosses must be clipped to the lit effective circle');
  assert.match(html, /ctx\.rotate\(/, 'cross arms must be rotated by the angular deviation');
});

test('blob centre follows the mirror factors, crosses stay centred on the stage', () => {
  assert.match(html, /a\.x \* STAGE_W/, 'blob centre must use the mirrorA/dx driven x');
  assert.match(html, /a\.y \* STAGE_H/, 'blob centre must use the mirrorB/dy driven y');
  const blobCall = html.lastIndexOf('drawCatcherBlob(');
  const crossCall = html.lastIndexOf('drawCrossPair(');
  assert.ok(blobCall >= 0 && crossCall > blobCall,
    'the dark crosses must be painted on top of the bright blob');
});

test('catcher blob uses a fluorescent green core and soft green halo', () => {
  assert.match(html, /const BLOB_CORE = '#cfff64';/i,
    'the centre must use the yellow-green core seen in the reference light');
  for (const stop of [
    "g.addColorStop(0.30, 'rgba(128,255,48,0.96)')",
    "g.addColorStop(0.62, 'rgba(35,255,20,0.72)')",
    "g.addColorStop(0.84, 'rgba(0,184,24,0.32)')",
    "g.addColorStop(1, 'rgba(0,0,0,0)')",
  ]) {
    assert.ok(html.includes(stop), `missing fluorescent green halo stop: ${stop}`);
  }
});

test('small 8 mm glow keeps a balanced reticle width', () => {
  assert.match(html, /const CROSS_WIDTH_PX = num\('crossW', 5\);/,
    'the small halo needs visible arms without letting the reticle dominate the green disc');
});

test('retired quadrant target and centre-hit overlays stay absent', () => {
  for (const stale of [
    'drawCenterTarget', 'TARGET_GREEN_INNER', 'TARGET_GREEN_OUTER',
    'drawSpot', 'positionAt', '#ff2bd6', 'CENTER HIT', '#fff200',
  ]) {
    assert.ok(!html.includes(stale), `retired target artifact still present: ${stale}`);
  }
});

test('kiosk redraw is bounded to 10fps without changing the wall-clock timeline', () => {
  assert.match(html, /const KIOSK_RENDER_FPS = 10;/);
  assert.match(html, /const RENDER_INTERVAL_MS = 1000 \/ KIOSK_RENDER_FPS;/);
  assert.match(html, /if \(now - lastDraw < RENDER_INTERVAL_MS\)/);
  assert.match(html, /const t = now - t0;/, 'motion must continue to use wall-clock time');
});

test('page exposes a read-only four-factor probe backed by the shared module', () => {
  assert.match(html, /window, 'opticalStage'/);
  assert.match(html, /sample: \(tMs\) =>\s*\n?\s*alignmentAt\(/s);
  assert.match(html, /cycleMs: CYCLE_MS/);
});
