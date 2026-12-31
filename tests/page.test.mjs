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
const sceneAsset = root + 'web/assets/production-scene-20261230.png';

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

test('kiosk stage is a light 800x480 physical-scene surface with no controls and no text', () => {
  assert.match(html, /const STAGE_W = 800;/);
  assert.match(html, /const STAGE_H = 480;/);
  assert.ok(!/background:\s*#000\b/i.test(html),
    'company example: the surroundings must not be a black page/canvas background');
  assert.ok(!/fillStyle = '#000'/.test(html),
    'company example: no per-frame full-stage black clear');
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

// User request (2026-12-31): the simulator shows the production rig recording of
// 2026-12-30. One real 800x480 image is the background, recorded X crossing at
// stage (400,240); only the green return is simulated on top.
test('page draws the recorded production scene full-stage before the dynamic green', () => {
  assert.ok(existsSync(sceneAsset), 'the real company scene must be a local asset');
  const png = readFileSync(sceneAsset);
  assert.deepEqual([...png.subarray(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10],
    'scene asset must be a real PNG');
  assert.equal(png.toString('latin1', 12, 16), 'IHDR');
  assert.deepEqual([png.readUInt32BE(16), png.readUInt32BE(20)], [800, 480],
    'scene asset must be exactly the 800x480 stage, no runtime rescale/warp');
  assert.match(html, /SCENE_IMAGE\.src = '\.\/assets\/production-scene-20261230\.png';/);

  const start = html.indexOf('function drawRealScene(');
  assert.ok(start >= 0, 'a dedicated drawRealScene() step must paint the real scene');
  const body = html.slice(start, html.indexOf('\n}\n', start));
  assert.match(body, /ctx\.drawImage\(SCENE_IMAGE, 0, 0, STAGE_W, STAGE_H\)/,
    'the real scene must cover the full stage 1:1');

  const sceneCall = html.lastIndexOf('drawRealScene(');
  const blobCall = html.lastIndexOf('drawCatcherBlob(');
  const crossCall = html.lastIndexOf('drawCrossPair(');
  assert.ok(sceneCall > start && blobCall > sceneCall && crossCall > blobCall,
    'real scene first, then the weak green, then the separators');
});

// The panel brightness chosen on 2026-12-18 is kept: this recording is darker than
// the previous scene, so it needs less dimming for the same receiver luminance.
const UNDIMMED_RECEIVER = { r: 177, g: 188, b: 184 };
test('real scene is dimmed only around its own draw, never the green', () => {
  const m = /const SCENE_BRIGHTNESS = (\d*\.\d+);/.exec(html);
  assert.ok(m, 'one explicit SCENE_BRIGHTNESS constant required');
  const k = Number(m[1]);
  assert.equal(k, 0.96);

  const start = html.indexOf('function drawRealScene(');
  const body = html.slice(start, html.indexOf('\n}\n', start));
  const save = body.indexOf('ctx.save();');
  const filt = body.indexOf('ctx.filter = `brightness(${SCENE_BRIGHTNESS})`;');
  const draw = body.indexOf('ctx.drawImage(SCENE_IMAGE, 0, 0, STAGE_W, STAGE_H);');
  const restore = body.indexOf('ctx.restore();');
  assert.ok(save >= 0 && filt > save && draw > filt && restore > draw,
    'drawRealScene must save, set the brightness filter, draw the scene, then restore');
  assert.match(body, /ctx\.fillStyle = RECEIVER_FACE_COLOR;/,
    'pre-decode fallback must use the (dimmed) receiver neutral');

  for (const fn of ['drawCatcherBlob', 'drawCrossPair', 'drawCrossArm']) {
    const s = html.indexOf(`function ${fn}(`);
    const b = html.slice(s, html.indexOf('\n}\n', s));
    assert.ok(!b.includes('SCENE_BRIGHTNESS') && !b.includes('brightness('),
      `${fn} must not be dimmed`);
  }

  const face = /const RECEIVER_FACE_COLOR = '(#[0-9a-f]{6})';/i.exec(html);
  assert.ok(face, 'one explicit hex receiver colour required');
  const c = parseCssColor(face[1]);
  for (const ch of ['r', 'g', 'b']) {
    const want = Math.round(UNDIMMED_RECEIVER[ch] * k);
    assert.ok(Math.abs(c[ch] - want) <= 1,
      `receiver separator ${face[1]} ${ch.toUpperCase()} ${c[ch]} != dimmed ${want}`);
  }
});

test('page renders a bright IR-catcher blob with an effective circle', () => {
  assert.match(html, /function drawCatcherBlob\(/);
  assert.match(html, /const BLOB_RADIUS_PX = num\('blobR',/);
  assert.match(html, /createRadialGradient/, 'the blob must be a luminance falloff, not a flat disc');
  assert.match(html, /const EFFECTIVE_RADIUS_PX/, 'the lit effective circle must be an explicit radius');
});

test('default green glow has its recorded size relative to the recorded ring', () => {
  assert.match(html, /const SCENE_SCALE = 0\.6835;/);
  assert.match(html, /const RECORDED_GLOW_RADIUS_PX = 96;/);
  assert.match(html, /num\('blobR', RECORDED_GLOW_RADIUS_PX \* SCENE_SCALE\)/);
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
    'the thick plus must reveal the frosted receiver, not paint a dark bar');
  assert.match(html, /const CROSS_B_COLOR = RECEIVER_FACE_COLOR;/,
    'the thin X must reveal the same frosted receiver');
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

test('catcher blob uses one explicit translucent green core', () => {
  // Exact chroma is guarded by the weak-green palette test below.
  assert.match(html, /const BLOB_CORE = 'rgba\(\d+,\s*\d+,\s*\d+,\s*0?\.\d+\)';/,
    'the centre must be one explicit translucent pale-green core colour');
  assert.match(html, /g\.addColorStop\(0, BLOB_CORE\);/);
  assert.ok(html.includes("g.addColorStop(1, 'rgba(160,255,185,0)')"),
    'the weak green halo must still fade out to transparent');
});

function parseCssColor(literal) {
  const hex = /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(literal);
  if (hex) return { r: parseInt(hex[1], 16), g: parseInt(hex[2], 16), b: parseInt(hex[3], 16), a: 1 };
  const rgba = /^rgba\((\d+),(\d+),(\d+),([\d.]+)\)$/.exec(literal.replace(/\s+/g, ''));
  assert.ok(rgba, `unparseable palette colour ${literal}`);
  return { r: +rgba[1], g: +rgba[2], b: +rgba[3], a: +rgba[4] };
}
function paletteOf(fnName) {
  const start = html.indexOf(`function ${fnName}(`);
  assert.ok(start >= 0, `missing ${fnName}`);
  const body = html.slice(start, html.indexOf('\n}\n', start));
  const consts = {};
  for (const m of html.matchAll(/const (RECEIVER_FACE_COLOR|BLOB_CORE) = '([^']+)';/g)) consts[m[1]] = m[2];
  const stops = [...body.matchAll(/addColorStop\(\s*([\d.]+)\s*,\s*(?:'([^']+)'|(\w+))\s*\)/g)]
    .map((m) => ({ at: Number(m[1]), literal: m[2] ?? consts[m[3]] }));
  assert.ok(stops.length >= 3, `${fnName} must keep a radial gradient`);
  return stops.map((s) => ({ ...s, ...parseCssColor(s.literal) }));
}
const luma601 = ({ r, g, b }) => 0.299 * r + 0.587 * g + 0.114 * b;
const greenExcess = ({ r, g, b }) => g - Math.max(r, b);
const over = (top, base) => ({
  r: top.a * top.r + (1 - top.a) * base.r,
  g: top.a * top.g + (1 - top.a) * base.g,
  b: top.a * top.b + (1 - top.a) * base.b,
});

// Measured in the 2026-12-30 production recording: receiver (177,188,184), lit
// petals (166,236,186), G-max(R,B) about 50. Source-RGB proxy only; it does not
// prove live camera/detector acceptance.
const RECEIVER_LUMA = [165, 185];
const RECEIVER_SPREAD_MAX = 12;
const RECEIVER_EXCESS_MAX = 5;
const WEAK_CORE_RGB = { r: [155, 175], g: [225, 245], b: [175, 195] };
const WEAK_GREEN_EXCESS = [46, 56];
const WEAK_ALPHA_MAX = 0.75;
test('receiver and translucent green match the production recording', () => {
  const problems = [];
  const face = /const RECEIVER_FACE_COLOR = '(#[0-9a-f]{6})';/i.exec(html);
  assert.ok(face, 'one explicit hex frosted receiver colour required');
  const base = parseCssColor(face[1]);
  const spread = Math.max(base.r, base.g, base.b) - Math.min(base.r, base.g, base.b);
  const luma = luma601(base);
  if (luma < RECEIVER_LUMA[0] || luma > RECEIVER_LUMA[1]) problems.push(`receiver ${face[1]} luma ${luma.toFixed(1)} outside ${RECEIVER_LUMA.join('-')} (dimmed receiver)`);
  if (spread > RECEIVER_SPREAD_MAX) problems.push(`receiver ${face[1]} RGB spread ${spread} > ${RECEIVER_SPREAD_MAX} (tinted)`);
  if (greenExcess(base) > RECEIVER_EXCESS_MAX) problems.push(`receiver ${face[1]} carries green`);

  const green = paletteOf('drawCatcherBlob');
  for (const c of green) {
    if (c.a > WEAK_ALPHA_MAX) problems.push(`green stop ${c.at} ${c.literal} alpha ${c.a} > ${WEAK_ALPHA_MAX} (opaque, not a weak return)`);
    const seen = over(c, base);
    const excess = greenExcess(seen);
    if (excess > WEAK_GREEN_EXCESS[1]) problems.push(`green stop ${c.at} over receiver G-max(R,B) ${excess.toFixed(1)} > ${WEAK_GREEN_EXCESS[1]} (neon)`);
  }
  const coreStop = green.find((c) => c.at === 0);
  assert.ok(coreStop, 'gradient must start at BLOB_CORE');
  const core = over(coreStop, base);
  for (const ch of ['r', 'g', 'b']) {
    const [lo, hi] = WEAK_CORE_RGB[ch];
    if (core[ch] < lo || core[ch] > hi) problems.push(`core over receiver ${ch.toUpperCase()} ${core[ch].toFixed(1)} outside ${lo}-${hi}`);
  }
  const coreExcess = greenExcess(core);
  if (coreExcess < WEAK_GREEN_EXCESS[0] || coreExcess > WEAK_GREEN_EXCESS[1]) {
    problems.push(`core over receiver G-max(R,B) ${coreExcess.toFixed(1)} outside ${WEAK_GREEN_EXCESS.join('-')}`);
  }
  assert.deepEqual(problems, [], 'receiver/green palette does not match the recording');
});

test('formal catcher keeps a thick plus and thin X over the real frosted receiver', () => {
  assert.match(html, /const CROSS_A_WIDTH_PX = num\('crossAW', 10\);/,
    'the upright plus must be the thicker reticle');
  assert.match(html, /const CROSS_B_WIDTH_PX = num\('crossBW', 6\.5\);/,
    'the diagonal X must be visibly thinner');
  assert.match(html, /const RECEIVER_FACE_COLOR = '#[0-9a-f]{6}';/i,
    'petal gaps share one explicit frosted receiver tone (see weak-green palette test)');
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

test('hand-drawn environment, clutter, dark receiver and photo annulus are retired', () => {
  // The real scene already contains the actual annulus and frosted receiver;
  // redrawing any of these would cover or double the real target.
  for (const stale of [
    'drawEnvironment', 'drawControlledClutter', 'drawReceiverDisc', 'drawSilverRing',
    'formal-silver-ring.png', 'RING_IMAGE', 'RING_SOURCE', 'RECEIVER_RADIUS_PX',
    'ENV_', 'CLUTTER_',
  ]) {
    assert.ok(!html.includes(stale), `retired hand-drawn scene artifact still present: ${stale}`);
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

// V3 spec: only the plus is removable; the 米 never moves.
test('only the plus depends on plusInstalled and the reticle centre is fixed', () => {
  const start = html.indexOf('function drawCrossPair(');
  const body = html.slice(start, html.indexOf('\n}\n', start));
  const x = body.indexOf('CROSS_B_WIDTH_PX');
  const gate = body.indexOf('if (plusInstalled) {');
  const plus = body.indexOf('CROSS_A_WIDTH_PX');
  assert.ok(x >= 0 && gate > x && plus > gate, 'X is unconditional, plus is gated');
  assert.match(html, /drawCrossPair\(RETICLE_CENTRE\.cx, RETICLE_CENTRE\.cy, blobX, blobY,/);
});

test('random removal is opt-in on the kiosk page', () => {
  assert.match(html, /autoRemoval: q\.get\('crossAuto'\) === '1'/);
});
