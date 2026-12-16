
 // server.js — Dynamic NVIDIA NIM proxy (Node.js 22+)
const http = require('node:http');
const { timingSafeEqual } = require('node:crypto');
const { Readable } = require('node:stream');
const { pipeline } = require('node:stream/promises');

const env = process.env;
const PORT = Number(env.PORT) || 3000;
const BASE = (env.NIM_API_BASE || 'https://integrate.api.nvidia.com/v1').replace(/\/+$/, '');
const NIM_API_KEY = env.NIM_API_KEY;
const CLIENT_AUTH_KEY = env.CLIENT_AUTH_KEY;
const MAX_TOKENS_LIMIT = 65536;
const REFRESH_MS = 300000;
const REQUEST_TIMEOUT = Number(env.REQUEST_TIMEOUT_MS) || 180000;
const REASONING_TIMEOUT = Number(env.REASONING_REQUEST_TIMEOUT_MS) || 480000;
const SHOW_REASONING = env.SHOW_REASONING === 'true';
const THINKING = env.ENABLE_THINKING_MODE === 'true';
const ENABLE_FALLBACK = env.ENABLE_FALLBACK === 'true';
const DEFAULT_MODEL = env.DEFAULT_MODEL || 'moonshotai/kimi-k3.1-pro';
const FALLBACK_MODELS = (env.FALLBACK_MODELS || 'nvidia/nemotron-3-ultra-550b-a55b,moonshotai/kimi-k3.1-pro').split(',').map(s => s.trim()).filter(Boolean);

if (!NIM_API_KEY || !CLIENT_AUTH_KEY) {
  console.error('[FATAL] NIM_API_KEY and CLIENT_AUTH_KEY are required.');
  process.exit(1);
}

let catalog = [];
let models = new Map();
let refreshedAt = 0;
let refreshAttemptAt = 0;
let refreshing = null;

// Prefer endpoint metadata; otherwise exclude known non-chat model families.
function isChat(m) {
  if (Array.isArray(m.supported_endpoints) && m.supported_endpoints.length) {
    return m.supported_endpoints.some(p => /(?:^|\/)chat\/completions\/?$/.test(p));
  }
  return !/(embed|retriever|nemoguard|safety|topic-control|detector|decider|decision|gliner|nvclip|translate|starcoder|cosmos-reason|ising-calibration|rerank|whisper|speech|tts|diffusion)/i.test(m.id)
    && !/^(embedding|reranker|classification|audio|image_generation)$/i.test(m.model_type || '');
}

async function refreshModels(force = false) {
  if (refreshing) return refreshing;
  const age = Date.now() - refreshedAt;
  if (!force && refreshedAt && age < REFRESH_MS) return;
  if (refreshedAt && Date.now() - refreshAttemptAt < 15000) return;
  refreshAttemptAt = Date.now();
  refreshing = (async () => {
    try {
      const r = await fetch(`${BASE}/models`, {
        headers: { Authorization: `Bearer ${NIM_API_KEY}` },
        signal: AbortSignal.timeout(15000)
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const data = await r.json();
      if (!Array.isArray(data.data)) throw new Error('Invalid model catalog');
      const all = data.data.filter(m => typeof m.id === 'string');
      const chat = all.filter(isChat);
      const next = new Map(chat.map(m => [m.id, m]));
      const counts = new Map();
      for (const m of chat) {
        const short = m.id.split('/').pop();
        counts.set(short, (counts.get(short) || 0) + 1);
      }
      for (const m of chat) {
        const short = m.id.split('/').pop();
        if (counts.get(short) === 1 && !next.has(short)) next.set(short, m);
      }
      // Preserve the old gpt-4 alias ONLY for the same Nemotron backend.
      const ultra = next.get('nvidia/nemotron-3-ultra-550b-a55b');
      if (ultra && !next.has('gpt-4')) next.set('gpt-4', ultra);
      catalog = all;
      models = next;
      refreshedAt = Date.now();
      console.log(`[CATALOG] ${all.length} total, ${chat.length} likely chat models`);
      for (const m of chat) console.log(`[AVAILABLE] ${m.id}`);
    } catch (e) {
      console.warn('[CATALOG] Refresh failed:', e.message);
      if (!refreshedAt) throw e;
    }
  })();
  try { await refreshing; } finally { refreshing = null; }
}

function json(res, status, data) {
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' });
  res.end(JSON.stringify(data));
}
function fail(res, status, message, type = 'proxy_error') {
  return json(res, status, { error: { message, type, code: status } });
}
function authorized(req) {
  const token = /^Bearer\s+(.+)$/i.exec(req.headers.authorization || '')?.[1];
  const a = Buffer.from(token || '');
  const b = Buffer.from(CLIENT_AUTH_KEY);
  return a.length === b.length && timingSafeEqual(a, b);
}
async function readBody(req) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > 50 * 1024 * 1024) throw Object.assign(new Error('Request exceeds 50 MB'), { status: 413 });
    chunks.push(chunk);
  }
  try { return JSON.parse(Buffer.concat(chunks).toString('utf8')); }
  catch { throw Object.assign(new Error('Invalid JSON'), { status: 400 }); }
}

function payloadFor(body, model) {
  const p = { ...body, model };
  const max = Number(p.max_tokens ?? p.max_completion_tokens ?? 2048);
  p.max_tokens = Math.min(MAX_TOKENS_LIMIT, Number.isFinite(max) && max > 0 ? Math.floor(max) : 2048);
  p.max_tokens = Math.max(1, p.max_tokens);
  delete p.max_completion_tokens;
  p.stream = body.stream === true;
  const effort = p.reasoning_effort;
  if (effort === 'on' || effort === 'off') delete p.reasoning_effort;

  // NVIDIA documents Kimi K3.1's effort levels and fixed sampling fields.
  if (model === 'moonshotai/kimi-k3.1-pro') {
    if (!['low', 'medium', 'high', 'max'].includes(p.reasoning_effort)) {
      p.reasoning_effort = effort === 'on' || (THINKING && effort !== 'off') ? 'high' : 'low';
    }
    const supported = new Set(['model', 'messages', 'tools', 'max_tokens', 'seed', 'stream', 'stream_options', 'temperature', 'reasoning_effort']);
    for (const key of Object.keys(p)) if (!supported.has(key)) delete p[key];
    if (typeof p.temperature === 'number') p.temperature = Math.max(0, Math.min(1, p.temperature));
  }
  if (model === 'nvidia/nemotron-3-ultra-550b-a55b') {
    if (effort === 'on' || (THINKING && effort !== 'off') || effort === 'low') {
      p.chat_template_kwargs = { ...p.chat_template_kwargs, enable_thinking: true };
      if (effort === 'low') p.chat_template_kwargs.low_effort = true;
    }
    if (effort === 'off') p.chat_template_kwargs = { ...p.chat_template_kwargs, enable_thinking: false };
    delete p.reasoning_effort;
  }
  return p;
}

function cleanReasoning(data) {
  if (!SHOW_REASONING) {
    for (const c of data.choices || []) {
      for (const part of [c.delta, c.message]) {
        if (part) { delete part.reasoning; delete part.reasoning_content; }
      }
    }
  }
  return data;
}

// NVIDIA sends data-only SSE. Preserve all ordinary content and tool calls.
async function* cleanStream(source) {
  const decoder = new TextDecoder();
  let buffer = '';
  function clean(line) {
    if (!line.startsWith('data:')) return line;
    const raw = line.slice(5).trim();
    if (!raw || raw === '[DONE]') return line;
    try { return 'data: ' + JSON.stringify(cleanReasoning(JSON.parse(raw))); }
    catch { return line; }
  }
  for await (const chunk of source) {
    buffer += decoder.decode(chunk, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop();
    for (const line of lines) yield clean(line.replace(/\r$/, '')) + '\n';
    if (buffer.length > 8 * 1024 * 1024) throw new Error('SSE line too large');
  }
  buffer += decoder.decode();
  if (buffer) yield clean(buffer.replace(/\r$/, '')) + '\n\n';
}

const server = http.createServer(async (req, res) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', req.headers['access-control-request-headers'] || 'Authorization, Content-Type, X-Reasoning-Format');
  res.setHeader('Access-Control-Expose-Headers', 'X-Model-Used');
  if (req.method === 'OPTIONS') { res.writeHead(204); return res.end(); }
  const client = new AbortController();
  res.on('close', () => { if (!res.writableEnded) client.abort(); });

  try {
    const url = new URL(req.url, 'http://localhost');
    const path = url.pathname;
    if (['GET', 'HEAD'].includes(req.method) && (path === '/' || path === '/health')) {
      return json(res, 200, { status: 'ok', version: '5.0.0', catalog_ready: !!refreshedAt, catalog_count: catalog.length, refreshed_at: refreshedAt ? new Date(refreshedAt).toISOString() : null, fallback_enabled: ENABLE_FALLBACK });
    }
    if (req.method === 'GET' && (path === '/v1/models' || path === '/models')) {
      await refreshModels(url.searchParams.get('live') === 'true');
      const data = url.searchParams.get('all') === 'true' ? catalog : [...models].map(([id, m]) => ({ ...m, id, backend: m.id }));
      return json(res, 200, { object: 'list', data, stale: Date.now() - refreshedAt >= REFRESH_MS });
    }
    if (req.method !== 'POST' || !['/v1/chat/completions', '/chat/completions'].includes(path)) {
      return fail(res, 404, 'Endpoint not found');
    }
    if (!authorized(req)) return fail(res, 403, 'Invalid proxy key', 'authentication_error');
    const body = await readBody(req);
    if (!body || !Array.isArray(body.messages) || !body.messages.length) return fail(res, 400, 'messages must be a nonempty array');
    await refreshModels();
    const auto = body.model == null || body.model === 'auto';
    const requested = auto ? DEFAULT_MODEL : body.model;
    if (!models.has(requested) && !auto) await refreshModels(true);
    const primary = models.get(requested)?.id || (auto ? models.values().next().value?.id : null);
    if (!primary) return fail(res, 404, `Model not in current chat catalog: ${requested}`, 'model_not_found');
    const chain = [primary];
    if (ENABLE_FALLBACK) {
      for (const id of FALLBACK_MODELS) {
        const m = models.get(id)?.id;
        if (m && !chain.includes(m)) chain.push(m);
      }
    }
    let last = { status: 502, message: 'No response from NVIDIA' };
    for (const model of chain) {
      if (client.signal.aborted) return;
      const p = payloadFor(body, model);
      const reasoning = THINKING || ['medium', 'high', 'max', 'on'].includes(body.reasoning_effort);
      const timeout = AbortSignal.timeout(reasoning ? REASONING_TIMEOUT : REQUEST_TIMEOUT);
      const signal = AbortSignal.any([client.signal, timeout]);
      console.log(`[PROXY] Attempting: ${model}`);
      try {
        const r = await fetch(`${BASE}/chat/completions`, {
          method: 'POST', signal,
          headers: { Authorization: `Bearer ${NIM_API_KEY}`, 'Content-Type': 'application/json', Accept: p.stream ? 'text/event-stream' : 'application/json' },
          body: JSON.stringify(p)
        });
        if (!r.ok || r.status === 202) {
          const error = await r.text();
          let message = `NVIDIA HTTP ${r.status}`;
          try { const parsed = JSON.parse(error); if (typeof parsed.error?.message === 'string') message += ': ' + parsed.error.message.slice(0, 500); } catch {}
          if (r.status === 202) message += ': inference pending; retry later';
          last = { status: r.status === 202 ? 503 : r.status, message };
          console.warn(`[UPSTREAM] ${model}: HTTP ${r.status}`);
          if (![408, 410, 429, 500, 502, 503, 504].includes(last.status)) break;
          continue;
        }
        if (p.stream && /text\/event-stream/i.test(r.headers.get('content-type') || '') && r.body) {
          res.setHeader('X-Model-Used', model);
          res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache, no-transform', 'X-Accel-Buffering': 'no' });
          console.log(`[PROXY] Model used: ${model}`);
          await pipeline(Readable.from(cleanStream(r.body)), res, { signal });
          return;
        }
        const result = await r.json();
        if (!Array.isArray(result.choices)) throw new Error('Invalid upstream completion');
        if (p.stream) { last = { status: 502, message: 'NVIDIA returned JSON instead of SSE' }; continue; }
        res.setHeader('X-Model-Used', model);
        console.log(`[PROXY] Model used: ${model}`);
        return json(res, 200, cleanReasoning(result));
      } catch (e) {
        if (client.signal.aborted || res.destroyed) return;
        console.warn(`[UPSTREAM] ${model}: ${e.name}`);
        if (res.headersSent) { res.destroy(); return; }
        last = { status: timeout.aborted ? 504 : 502, message: timeout.aborted ? `NVIDIA timed out: ${model}` : `NVIDIA connection or response error: ${model}` };
      }
    }
    return fail(res, last.status, last.message);
  } catch (e) {
    if (res.destroyed || client.signal.aborted) return;
    if (res.headersSent) { res.destroy(); return; }
    console.warn('[PROXY] Request failed:', e.name);
    return fail(res, e.status || 503, e.status ? e.message : 'Model catalog or upstream unavailable');
  }
});

server.listen(PORT, '0.0.0.0', () => {
  console.log(`[PROXY] Dynamic proxy running on port ${PORT}`);
  console.log(`[PROXY] Max tokens limit: ${MAX_TOKENS_LIMIT}`);
  console.log(`[PROXY] Fallback: ${ENABLE_FALLBACK ? 'ON' : 'OFF'}`);
  refreshModels().catch(e => console.warn('[STARTUP]', e.message));
});
setInterval(() => refreshModels().catch(() => {}), REFRESH_MS).unref();
