"""Self-contained, read-only Quest/browser live video and API dashboard."""
from __future__ import annotations

QUEST_PANEL_HTML = r'''<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#05090d">
<title>Quest 大字操作面板｜即時影像與 API 監看</title>
<style>
:root{color-scheme:dark;--bg:#05090d;--panel:#0d1821;--panel2:#081119;--line:#243846;--text:#f4fbff;--muted:#98acb8;--green:#59e391;--amber:#ffd166;--red:#ff6478;--cyan:#58d9ea;--gray:#aab6bd}
*{box-sizing:border-box}html,body{margin:0;min-height:100%;background:var(--bg);color:var(--text);font-family:system-ui,"Noto Sans TC","Microsoft JhengHei",sans-serif}body{min-height:100vh;padding:max(14px,env(safe-area-inset-top)) max(16px,env(safe-area-inset-right)) max(16px,env(safe-area-inset-bottom)) max(16px,env(safe-area-inset-left));background:radial-gradient(circle at 18% 0,#0b2732 0,transparent 34%),var(--bg)}
button,a{font:inherit}.shell{width:min(1480px,100%);margin:auto;display:grid;gap:14px}.top{display:flex;justify-content:space-between;align-items:center;gap:18px;min-height:44px}.brand{font:850 clamp(14px,1.7vw,20px)/1.2 ui-monospace,monospace;color:var(--cyan);letter-spacing:.07em}.brand small{display:block;color:var(--muted);font:650 11px/1.5 system-ui,sans-serif;letter-spacing:.04em}.connection{display:flex;align-items:center;gap:9px;color:var(--muted);font-weight:800;white-space:nowrap}.dot{width:12px;height:12px;border-radius:50%;background:var(--gray);box-shadow:0 0 14px currentColor}
.dashboard{display:grid;grid-template-columns:minmax(0,1.28fr) minmax(390px,.72fr);gap:14px;align-items:start}.panel{border:1px solid var(--line);border-radius:22px;background:linear-gradient(145deg,#0e1d28,#09131b);box-shadow:0 22px 80px #0007;overflow:hidden}.panel-head{display:flex;align-items:center;justify-content:space-between;gap:14px;padding:13px 16px;border-bottom:1px solid var(--line);background:#0a151e}.panel-head h1,.panel-head h2{font-size:15px;margin:0}.panel-head p{margin:2px 0 0;color:var(--muted);font-size:11px}.actions{display:flex;gap:7px;flex-wrap:wrap;justify-content:flex-end}.btn{border:1px solid #355166;background:#102331;color:var(--text);border-radius:999px;padding:8px 13px;font-size:12px;font-weight:800;cursor:pointer;text-decoration:none}.btn.active{color:#031014;background:var(--cyan);border-color:var(--cyan)}.btn:focus-visible{outline:3px solid var(--cyan);outline-offset:2px}
.video-wrap{position:relative;aspect-ratio:1/1;min-height:430px;background:#020507}.video-wrap iframe{display:block;width:100%;height:100%;border:0;background:#020507}.video-label{position:absolute;left:12px;bottom:12px;z-index:2;border:1px solid #365064;background:#061019db;border-radius:999px;padding:6px 10px;color:#dff9fc;font:750 11px ui-monospace,monospace;pointer-events:none}.video-help{padding:10px 15px;color:var(--muted);font-size:11px;border-top:1px solid var(--line)}
.side{display:grid;gap:14px}.status-card{padding:clamp(20px,3vw,36px);text-align:center;min-height:300px;display:grid;align-content:center}.eyebrow{font:800 11px/1 ui-monospace,monospace;color:var(--muted);letter-spacing:.14em}.status{font-size:clamp(52px,7vw,104px);font-weight:950;line-height:.95;margin:16px 0 20px;letter-spacing:-.055em}.status.green{color:var(--green);text-shadow:0 0 38px #59e3914d}.status.red{color:var(--red);text-shadow:0 0 38px #ff64784d}.status.amber{color:var(--amber);text-shadow:0 0 38px #ffd1663d}.status.gray{color:var(--gray)}.instructions{display:grid;gap:9px}.instruction{display:grid;grid-template-columns:1fr auto;align-items:center;gap:14px;border:1px solid var(--line);border-radius:13px;background:#071118;padding:11px 14px;text-align:left}.instruction strong{font-size:clamp(17px,2.1vw,28px);line-height:1.1}.instruction span{font:800 clamp(14px,1.7vw,21px)/1 ui-monospace,monospace;color:var(--amber);white-space:nowrap}.hint{font-size:clamp(15px,1.6vw,21px);color:var(--muted);font-weight:700}
.cross{justify-self:center;margin:0 0 16px;border:1px solid var(--line);border-radius:999px;padding:8px 16px;font-weight:800;font-size:clamp(15px,1.6vw,21px)}.cross.installed{color:var(--green)}.cross.removed{color:#19060a;background:var(--red);border-color:var(--red)}.cross.undetermined{color:var(--gray)}.knobs{display:grid;grid-template-columns:auto 1fr;align-items:center;gap:16px;margin-top:14px;border:1px solid var(--cyan);border-radius:13px;background:#071820;padding:12px 16px;text-align:left}.knobs strong{display:block;font-size:clamp(17px,2vw,26px);line-height:1.25}.knobs small{display:block;margin-top:6px;color:var(--muted);font-size:13px}.knobs svg{width:112px;height:150px}.knobs rect{fill:#0d1821;stroke:#355166;stroke-width:2}.knobs circle{fill:#243846}.knobs .on circle{fill:var(--cyan)}.knobs text{fill:var(--muted);font:800 15px system-ui,sans-serif;text-anchor:middle;dominant-baseline:central}.knobs .on text{fill:#031014;font-size:24px}[hidden]{display:none!important}
.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;padding:12px}.metric{background:var(--panel2);border:1px solid #172a36;border-radius:11px;padding:10px;min-width:0}.metric b{display:block;color:var(--muted);font:700 10px ui-monospace,monospace;margin-bottom:5px}.metric span{display:block;font:800 14px ui-monospace,monospace;overflow-wrap:anywhere}.details{padding:0 12px 12px}.details details{border:1px solid #1c3342;border-radius:12px;background:#071118}.details summary{cursor:pointer;padding:11px 13px;font-weight:800;color:#ccebf1}.raw{margin:0;padding:0 13px 13px;max-height:250px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;color:#aeeaf0;font:12px/1.55 ui-monospace,monospace}.foot{text-align:center;color:#6f8592;font-size:11px;padding:2px 0 6px}
@media(max-width:980px){.dashboard{grid-template-columns:1fr}.video-wrap{min-height:0;aspect-ratio:1/1}.side{grid-template-columns:1fr}.status-card{min-height:280px}.metrics{grid-template-columns:repeat(4,1fr)}}
@media(max-width:620px){body{padding:8px}.top{align-items:flex-start}.brand small{display:none}.dashboard{gap:9px}.panel{border-radius:16px}.panel-head{align-items:flex-start;flex-direction:column}.actions{justify-content:flex-start}.status-card{min-height:250px;padding:18px 14px}.metrics{grid-template-columns:repeat(2,1fr)}.instruction{grid-template-columns:1fr}.instruction span{justify-self:start}.video-label{display:none}}
@media(prefers-reduced-motion:no-preference){.dot{animation:pulse 1.8s infinite}@keyframes pulse{50%{opacity:.45}}}
</style>
</head>
<body>
<main class="shell">
  <header class="top">
    <div class="brand">PI 5 · 即時影像與 API 監看<small>Quest 大字操作面板 · Optical Alignment</small></div>
    <div class="connection"><i id="dot" class="dot"></i><span id="connection">API 連線中</span></div>
  </header>
  <section class="dashboard">
    <article class="panel">
      <header class="panel-head"><div><h1>即時 WebRTC 影像</h1><p id="video-path">/laser · 辨識疊圖</p></div><div class="actions"><button id="show-laser" class="btn active" type="button">辨識影像</button><button id="show-cam" class="btn" type="button">原始影像</button><button id="reload-video" class="btn" type="button">重新載入</button><a id="open-video" class="btn" target="_blank" rel="noopener">另開影像</a></div></header>
      <div class="video-wrap"><iframe id="live-video" title="Raspberry Pi 5 即時 WebRTC 影像" allow="autoplay; fullscreen" referrerpolicy="no-referrer"></iframe><div id="video-label" class="video-label">WEBRTC · /laser</div></div>
      <div class="video-help">左側影像由 MediaMTX 的 WebRTC 頁面提供；右側狀態獨立讀取最新 JSON。影像若黑屏，可按「重新載入」或「另開影像」。</div>
    </article>
    <div class="side">
      <article class="panel status-card" aria-live="polite" aria-atomic="true">
        <div id="eyebrow" class="eyebrow">WAITING FOR /api/laser/latest</div>
        <div id="status" class="status gray">連線中</div>
        <div id="cross" class="cross undetermined" hidden></div>
        <div id="instructions" class="instructions"><div class="hint">正在等待最新辨識資料…</div></div>
        <div id="knobs" class="knobs" hidden>
          <div id="knob-diagram"><svg viewBox="0 0 112 150" aria-hidden="true">
            <rect x="8" y="4" width="96" height="66" rx="8"/><text x="56" y="37">A</text>
            <g id="knob-A-upper_right"><circle cx="86" cy="22" r="15"/><text x="86" y="22"></text></g>
            <g id="knob-A-lower_left"><circle cx="26" cy="52" r="15"/><text x="26" y="52"></text></g>
            <rect x="8" y="80" width="96" height="66" rx="8"/><text x="56" y="113">B</text>
            <g id="knob-B-upper_right"><circle cx="86" cy="98" r="15"/><text x="86" y="98"></text></g>
            <g id="knob-B-lower_left"><circle cx="26" cy="128" r="15"/><text x="26" y="128"></text></g>
          </svg></div>
          <div><strong id="knob-text"></strong><small id="knob-note"></small></div>
        </div>
      </article>
      <article class="panel">
        <header class="panel-head"><div><h2>API 工程資訊</h2><p>每 200 ms 更新 · stale / invalid 時清除舊指令</p></div><div class="actions"><button id="fullscreen" class="btn" type="button">全螢幕</button></div></header>
        <div class="metrics">
          <div class="metric"><b>SEQ</b><span id="m-seq">—</span></div><div class="metric"><b>AGE</b><span id="m-age">—</span></div>
          <div class="metric"><b>VALID / STALE</b><span id="m-valid">—</span></div><div class="metric"><b>CONFIDENCE</b><span id="m-confidence">—</span></div>
          <div class="metric"><b>STATUS</b><span id="m-status">—</span></div><div class="metric"><b>OFFSET</b><span id="m-offset">—</span></div>
          <div class="metric"><b>CROSS A</b><span id="m-cross-a">—</span></div><div class="metric"><b>CROSS B</b><span id="m-cross-b">—</span></div>
        </div>
        <div class="details"><details><summary>查看 API 原始 JSON</summary><pre id="raw-json" class="raw">尚未取得資料</pre></details></div>
      </article>
    </div>
  </section>
  <footer class="foot">只讀監看 · 不控制硬體 · WebRTC 影像與 JSON API 分流 · Fail-closed</footer>
</main>
<script>
(()=>{'use strict';
const POLL_MS=200,MAX_AGE_MS=1000,NETWORK_TIMEOUT_MS=1400;
const $=id=>document.getElementById(id);
const state={lastSeq:-1,lastOkAt:0,timer:null,videoPath:'laser'};
const part={mirror_a:'偏轉鏡 A',mirror_b:'偏轉鏡 B',cross_a:'校正十字 A',cross_b:'校正十字 B'};
const direction={left:'向左',right:'向右',up:'向上',down:'向下',cw:'順時針',ccw:'逆時針'};
function number(value,digits=1){return Number.isFinite(Number(value))?Number(value).toFixed(digits):'—'}
function videoUrl(path=state.videoPath){return `${location.protocol}//${location.hostname}:8889/${path}/`}
function setVideo(path){state.videoPath=path;const url=videoUrl(path);$('live-video').src=url;$('open-video').href=url;$('video-path').textContent=`/${path} · ${path==='laser'?'辨識疊圖':'原始相機'}`;$('video-label').textContent=`WEBRTC · /${path}`;$('show-laser').classList.toggle('active',path==='laser');$('show-cam').classList.toggle('active',path==='cam')}
function setConnection(text,color){$('connection').textContent=text;$('dot').style.background=color;$('dot').style.color=color}
const knobIds=['A-upper_right','A-lower_left','B-upper_right','B-lower_left'];
function setKnobs(turns){const list=Array.isArray(turns)?turns:[];$('knobs').hidden=!list.length;$('knob-diagram').hidden=!list.every(t=>knobIds.includes(`${t.mirror}-${t.position}`));$('knob-text').textContent=list.map(t=>t.message).join('；');$('knob-note').textContent=list.length?`正對螺絲頭看，一次微調一點${list.every(t=>t.mapping_verified===true)?'':' · 模擬對應，尚未在實體鏡驗證'}`:'';for(const id of knobIds){const turn=list.find(t=>`${t.mirror}-${t.position}`===id);const el=$('knob-'+id);el.setAttribute('class',turn?'on':'');el.querySelector('text').textContent=turn?(turn.rotation==='CW'?'↻':'↺'):''}}
function setCross(cross){const el=$('cross');el.hidden=!cross;const status=cross&&['installed','removed'].includes(cross.status)?cross.status:'undetermined';el.className='cross '+status;el.textContent=cross?(cross.message||''):''}
function setMain(title,tone,eyebrow,rows,hint){setKnobs(null);setCross(null);$('status').textContent=title;$('status').className='status '+tone;$('eyebrow').textContent=eyebrow;const host=$('instructions');host.replaceChildren();if(rows&&rows.length){rows.slice(0,4).forEach(row=>{const el=document.createElement('div');el.className='instruction';const label=document.createElement('strong');label.textContent=row.label;const amount=document.createElement('span');amount.textContent=row.amount;el.append(label,amount);host.append(el)})}else{const el=document.createElement('div');el.className='hint';el.textContent=hint||'';host.append(el)}}
function clearInstruction(title='追蹤中',tone='gray',reason='等待完整且可信的新量測'){setMain(title,tone,'FAIL-CLOSED · NO STALE COMMAND',[],reason)}
function findingRow(f){const label=f.text||`${part[f.part]||f.part||'調整項目'}：${direction[f.direction]||f.direction||''}`;const unit=f.unit||'';return{label,amount:Number.isFinite(Number(f.magnitude))?`${number(f.magnitude)} ${unit}`:''}}
function updateMetrics(d){$('m-seq').textContent=d.seq??'—';$('m-age').textContent=Number.isFinite(Number(d.age_ms))?`${Math.round(Number(d.age_ms))} ms`:'—';$('m-valid').textContent=`${Boolean(d.valid)} / ${Boolean(d.stale)}`;$('m-confidence').textContent=number(d.confidence,3);$('m-status').textContent=d.status||'—';const o=d.corrected_offset_px;$('m-offset').textContent=o?`${number(o.x)}, ${number(o.y)} px`:'—';$('m-cross-a').textContent=Number.isFinite(Number(d.cross_a_angle_error_deg))?`${number(d.cross_a_angle_error_deg)}°`:'—';$('m-cross-b').textContent=Number.isFinite(Number(d.cross_b_angle_error_deg))?`${number(d.cross_b_angle_error_deg)}°`:'—';$('raw-json').textContent=JSON.stringify(d,null,2)}
function applySnapshot(d){if(!d||!Number.isInteger(d.seq)){clearInstruction('資料錯誤','red','JSON 契約無效；舊指令已清除');$('raw-json').textContent=JSON.stringify(d,null,2);return false}updateMetrics(d);const tooOld=Boolean(d.stale)||!Number.isFinite(Number(d.age_ms))||Number(d.age_ms)>MAX_AGE_MS;if(tooOld){clearInstruction('影像中斷','red','資料已過期；請勿依照先前方向操作');setConnection('API 資料過期','var(--red)');return false}setConnection('API 即時','var(--green)');if(!d.valid){if(d.seq>state.lastSeq)state.lastSeq=d.seq;clearInstruction('追蹤中','gray','量測證據不足；請保持畫面穩定');setCross(d.cross_detection);return false}if(d.seq<=state.lastSeq)return false;state.lastSeq=d.seq;const status=d.status||'undetermined';if(status==='aligned'){setMain('已對準','green',`SEQ ${d.seq} · ${Math.round(d.age_ms)} ms`,[],'偏移已連續通過穩定門檻');setCross(d.cross_detection);return true}if(status==='please_adjust'){const rows=(d.findings||[]).map(findingRow);setMain('請調整','red',`SEQ ${d.seq} · ${Math.round(d.age_ms)} ms`,rows,rows.length?'':'等待具體調整方向');setCross(d.cross_detection);setKnobs(d.knob_guidance);return true}if(status==='adjusting'){setMain('調整中','amber',`SEQ ${d.seq} · ${Math.round(d.age_ms)} ms`,[],'目前在容差內，等待連續穩定確認');setCross(d.cross_detection);return true}clearInstruction('追蹤中','gray','量測信心不足；不提供調整方向');setCross(d.cross_detection);return false}
async function poll(){try{const response=await fetch('/api/laser/latest',{cache:'no-store'});if(!response.ok)throw new Error(`HTTP ${response.status}`);const data=await response.json();state.lastOkAt=Date.now();applySnapshot(data)}catch(error){if(!state.lastOkAt||Date.now()-state.lastOkAt>NETWORK_TIMEOUT_MS){clearInstruction('連線中斷','red','無法取得最新 JSON；舊指令已清除');setConnection('API 離線','var(--red)');$('raw-json').textContent=String(error)}}finally{state.timer=setTimeout(poll,POLL_MS)}}
$('show-laser').addEventListener('click',()=>setVideo('laser'));
$('show-cam').addEventListener('click',()=>setVideo('cam'));
$('reload-video').addEventListener('click',()=>setVideo(state.videoPath));
$('fullscreen').addEventListener('click',async()=>{try{if(!document.fullscreenElement)await document.documentElement.requestFullscreen();else await document.exitFullscreen()}catch(_){}});
document.addEventListener('visibilitychange',()=>{if(!document.hidden){clearTimeout(state.timer);poll()}});
window.questPanel={applySnapshot,state,setVideo};
setVideo('laser');clearInstruction('連線中','gray','正在等待最新辨識資料…');poll();
})();
</script>
</body>
</html>'''


def panel_bytes() -> bytes:
    return QUEST_PANEL_HTML.encode("utf-8")
