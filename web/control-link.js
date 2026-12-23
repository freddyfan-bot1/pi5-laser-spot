// Optional link from the kiosk page to bin/sim_control_server.py (loopback).
//
// The server is started by hand for a test session. While it is absent the page
// only probes for it now and then and behaves exactly like the stock kiosk. If
// it disappears mid-session, onLost() lets the page undo the operator's changes.

const PROBE_MS = 3000;
const POLL_MS = 200;
const TIMEOUT_MS = 2000;
const LOST_AFTER_MS = 5000;

export function startControlLink({ url, getStatus, onCommand, onLost }) {
  const page = Math.random().toString(36).slice(2, 10);
  let session = null;
  let after = null;
  let lastOk = null;

  async function poll() {
    const query = new URLSearchParams({ page, status: JSON.stringify(getStatus()) });
    if (session !== null) {
      query.set('session', session);
      query.set('after', String(after));
    }
    const res = await fetch(`${url}/poll?${query}`, {
      cache: 'no-store',
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
    if (!res.ok) throw new Error(`control server ${res.status}`);
    const reply = await res.json();
    // A new server session starts from its latest id: old clicks never replay.
    session = reply.session;
    after = reply.latest;
    lastOk = performance.now();
    for (const command of reply.commands) onCommand(command);
  }

  async function loop() {
    try {
      await poll();
    } catch {
      if (lastOk !== null && performance.now() - lastOk > LOST_AFTER_MS) {
        lastOk = null;
        session = null;
        onLost();
      }
    }
    setTimeout(loop, lastOk === null ? PROBE_MS : POLL_MS);
  }
  loop();
}
