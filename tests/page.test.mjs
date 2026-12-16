// The kiosk page must consume the tested module, never a forked copy.
//
// Supersedes the old green-spot / green quadrant-target page contract: the
// page is now a pure-image IR-catcher composite driven by alignmentAt().
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const html = readFileSync(root + 'web/index.html', 'utf8');
const ringAsset = root + 'web/assets/formal-silver-ring.png';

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

test('page uses the supplied photograph as a local silver annulus around the simulation', () => {
  assert.ok(existsSync(ringAsset), 'the supplied silver-ring photograph must be a local asset');
  assert.deepEqual([...readFileSync(ringAsset).subarray(0, 8)],
    [137, 80, 78, 71, 13, 10, 26, 10], 'ring asset must be a real PNG');
  assert.match(html, /RING_IMAGE\.src = '\.\/assets\/formal-silver-ring\.png';/);
  assert.match(html, /const RING_SOURCE = Object\.freeze\(\{ w: 204, h: 198, cx: 102, cy: 99, outerR: 96, innerR: 74 \}\);/);
  assert.match(html, /ctx\.clip\('evenodd'\)/,
    'only the photographed annulus may be drawn; its old inner image must stay hidden');
  const receiverCall = html.lastIndexOf('drawReceiverDisc(');
  const ringCall = html.lastIndexOf('drawSilverRing(');
  const blobCall = html.lastIndexOf('drawCatcherBlob(');
  assert.ok(receiverCall < ringCall && ringCall < blobCall,
    'the photo ring must frame the simulated receiver without covering the dynamic light');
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

test('page overlays one fixed mi-pattern and never rotates either cross', () => {
  assert.match(html, /function drawCrossPair\(/);
  assert.match(html, /function drawCrossArm\(/);
  assert.match(html, /const armsADeg = CROSS_A_NOMINAL_DEG;/,
    'the thick upright cross must use the fixed nominal angles');
  assert.match(html, /const armsBDeg = CROSS_B_NOMINAL_DEG;/,
    'the thin diagonal X must use the fixed nominal angles');
  assert.ok(!/deg \+ a\.cross[AB]Deg/.test(html), 'the formal reticle must never rotate');
  assert.match(html, /const CROSS_A_COLOR = RECEIVER_FACE_COLOR;/,
    'the thick plus must reveal the gray receiver, not paint a black bar');
  assert.match(html, /const CROSS_B_COLOR = RECEIVER_FACE_COLOR;/,
    'the thin X must reveal the same gray receiver');
  assert.match(html, /ctx\.clip\(\)/, 'the fixed reticle must be clipped to the lit effective circle');
});

test('blob centre follows the mirror factors, crosses stay centred on the stage', () => {
  assert.match(html, /a\.x \* STAGE_W/, 'blob centre must use the mirrorA/dx driven x');
  assert.match(html, /a\.y \* STAGE_H/, 'blob centre must use the mirrorB/dy driven y');
  const blobCall = html.lastIndexOf('drawCatcherBlob(');
  const crossCall = html.lastIndexOf('drawCrossPair(');
  assert.ok(blobCall >= 0 && crossCall > blobCall,
    'the dark crosses must be painted on top of the bright blob');
});

test('catcher blob uses the screenshot fluorescent green instead of a yellow core', () => {
  assert.match(html, /const BLOB_CORE = '#7dff77';/i,
    'the centre must use the softer fluorescent green seen in the formal screenshot');
  for (const stop of [
    "g.addColorStop(0.30, 'rgba(92,255,91,0.96)')",
    "g.addColorStop(0.68, 'rgba(48,238,69,0.82)')",
    "g.addColorStop(0.90, 'rgba(30,205,57,0.35)')",
    "g.addColorStop(1, 'rgba(0,0,0,0)')",
  ]) {
    assert.ok(html.includes(stop), `missing fluorescent green halo stop: ${stop}`);
  }
});

test('formal catcher uses a fixed matte receiver with a thick plus and thin X', () => {
  assert.match(html, /function drawReceiverDisc\(/,
    'the formal example needs the fixed circular receiver behind the green light');
  assert.match(html, /const CROSS_A_WIDTH_PX = num\('crossAW', 6\);/,
    'the upright plus must be the thicker reticle');
  assert.match(html, /const CROSS_B_WIDTH_PX = num\('crossBW', 3\);/,
    'the diagonal X must be visibly thinner');
  assert.match(html, /const RECEIVER_RADIUS_PX = num\('receiverR', BLOB_RADIUS_PX \* 3\);/,
    'the 8 mm green petals should occupy about one third of the inner silver disc');
  assert.match(html, /const RECEIVER_FACE_COLOR = '#a4a8a5';/i,
    'the inner disc and petal gaps should use the screenshot light silver-gray');
  assert.match(html, /drawCrossArm\(cx, cy, deg, span, CROSS_B_WIDTH_PX, CROSS_B_COLOR\)/);
  assert.match(html, /drawCrossArm\(cx, cy, deg, span, CROSS_A_WIDTH_PX, CROSS_A_COLOR\)/);
});

test('formal petals reach the halo edge with optical softness', () => {
  assert.match(html, /const EFFECTIVE_RADIUS_PX = num\('effR', BLOB_RADIUS_PX \* 0\.98\);/,
    'separator gaps should nearly reach the glow edge without leaving a green ring');
  assert.match(html, /ctx\.filter = 'blur\(0\.8px\)';/,
    'the green return should have the slight optical softness of the screenshot');
  assert.match(html, /ctx\.shadowBlur = 0\.8;/,
    'the gray petal separators should not have razor-sharp synthetic edges');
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
