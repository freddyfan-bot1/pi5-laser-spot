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
  // Exact chroma is guarded by the display-palette headroom test above.
  assert.match(html, /const BLOB_CORE = '#[0-9a-f]{6}';/i,
    'the centre must be one explicit fluorescent green core colour');
  assert.match(html, /g\.addColorStop\(0, BLOB_CORE\);/);
  assert.ok(html.includes("g.addColorStop(1, 'rgba(0,0,0,0)')"),
    'the fluorescent halo must still fade out to transparent');
});

// Live IMX708 evidence: with the light receiver the centre crop clipped
// (saturation 0.91) and raw green excess fell to 26 < the detector seed 40.
// The page palette must leave exposure and chroma headroom for the camera.
const DETECTOR_GREEN_SEED = 40;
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

// Second live IMX708 pass (first palette, receiver luma ~71-91): centre
// saturation still ~0.48 and raw G-max(R,B) only 27-40, so the receiver must
// sit near luma 60 and the green must be nearly pure. Source-RGB proxy only;
// it does not prove live camera acceptance.
const RECEIVER_LUMA_MAX = 62;
const RECEIVER_LUMA_MIN = 40;
const GREEN_CHROMA_RATIO_MAX = 0.15;
test('display palette keeps the receiver dark-neutral and the green return chromatically separated', () => {
  const problems = [];
  const receiver = paletteOf('drawReceiverDisc');
  for (const c of receiver) {
    const y = luma601(c);
    const spread = Math.max(c.r, c.g, c.b) - Math.min(c.r, c.g, c.b);
    if (y > RECEIVER_LUMA_MAX) problems.push(`receiver stop ${c.at} ${c.literal} luma ${y.toFixed(1)} > ${RECEIVER_LUMA_MAX} (too bright, IMX708 headroom)`);
    if (y < RECEIVER_LUMA_MIN) problems.push(`receiver stop ${c.at} ${c.literal} luma ${y.toFixed(1)} < ${RECEIVER_LUMA_MIN} (no longer a visible gray)`);
    if (spread > 8) problems.push(`receiver stop ${c.at} ${c.literal} RGB spread ${spread} > 8 (tinted, not neutral gray)`);
  }
  const green = paletteOf('drawCatcherBlob').filter((c) => c.a > 0);
  for (const c of green) {
    const excess = greenExcess(c);
    const ratio = Math.max(c.r, c.b) / c.g;
    if (excess < DETECTOR_GREEN_SEED * 4.5) {
      problems.push(`green stop ${c.at} ${c.literal} G-max(R,B) ${excess} < ${DETECTOR_GREEN_SEED * 4.5}`);
    }
    if (ratio > GREEN_CHROMA_RATIO_MAX) problems.push(`green stop ${c.at} ${c.literal} max(R,B)/G ${ratio.toFixed(3)} > ${GREEN_CHROMA_RATIO_MAX} (not near-pure green)`);
    if (c.a >= 0.5) {
      for (const base of receiver) {
        const seenExcess = greenExcess(over(c, base));
        if (seenExcess < DETECTOR_GREEN_SEED * 3) {
          problems.push(`green stop ${c.at} over receiver stop ${base.at} G-max(R,B) ${seenExcess.toFixed(1)} < ${DETECTOR_GREEN_SEED * 3}`);
        }
      }
    }
  }
  const core = green.find((c) => c.at === 0);
  if (core.g < 240) problems.push(`green core ${core.literal} G ${core.g} < 240 (no longer a bright fluorescent return)`);
  if (core.r > core.g * 0.1) problems.push(`green core ${core.literal} R ${core.r} > 10% of G (drifts to yellow/white)`);
  assert.deepEqual(problems, [], 'display palette violates camera exposure/chroma headroom');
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
  assert.match(html, /const RECEIVER_FACE_COLOR = '#[0-9a-f]{6}';/i,
    'the inner disc and petal gaps share one explicit neutral receiver gray (see palette headroom test)');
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
