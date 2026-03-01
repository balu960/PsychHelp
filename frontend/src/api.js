// In dev: use explicit backend URL so requests reach uvicorn (avoids proxy issues). In prod: use /api or VITE_API_URL.
const API_BASE = import.meta.env.DEV
  ? (import.meta.env.VITE_API_URL || 'http://localhost:8000')
  : (import.meta.env.VITE_API_URL || '/api');

export async function sendMessage(message) {
  const res = await fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Request failed');
  }
  return res.json();
}

/**
 * Stream assistant reply via SSE. Calls onChunk(content) for each chunk and onDone() when finished.
 * onError(error) on failure. Returns abort function.
 */
export function sendMessageStream(message, { onChunk, onDone, onError }) {
  const ac = new AbortController();
  (async () => {
    try {
      const res = await fetch(`${API_BASE}/chat/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message }),
        signal: ac.signal,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        onError(new Error(err.detail || 'Request failed'));
        return;
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const line of lines) {
          if (line.startsWith('data: ')) {
            const raw = line.slice(6).trim();
            if (!raw) continue;
            try {
              const data = JSON.parse(raw);
              if (data.content != null) onChunk(data.content);
              if (data.error) onError(new Error(data.error));
            } catch (_) {}
          }
        }
      }
      onDone();
    } catch (e) {
      if (e.name !== 'AbortError') onError(e);
    }
  })();
  return () => ac.abort();
}

/** List calendar events. fromTs/toTs are ISO strings (optional). */
export async function getCalendarEvents(fromTs, toTs) {
  const params = new URLSearchParams();
  if (fromTs) params.set('from_ts', fromTs);
  if (toTs) params.set('to_ts', toTs);
  const url = `${API_BASE}/calendar/events${params.toString() ? '?' + params : ''}`;
  const res = await fetch(url);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Failed to load calendar');
  }
  return res.json();
}

/** Create a calendar event. start_at and end_at are ISO datetime strings. */
export async function createCalendarEvent({ title, start_at, description, end_at }) {
  const res = await fetch(`${API_BASE}/calendar/events`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title, start_at, description: description || null, end_at: end_at || null }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Failed to create event');
  }
  return res.json();
}

/** Execute Python code in sandbox. Returns { stdout, stderr, error, timed_out }. */
export async function executePython(code) {
  const res = await fetch(`${API_BASE}/tools/execute-python`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ code }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Execution request failed');
  }
  return res.json();
}
