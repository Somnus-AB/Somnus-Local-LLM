// A small MCP server over stdio for tests: initialize, tools/list (paginated), tools/call, ping.
// Env: FAKE_MCP_FAIL=1 → exits with code 3 before answering; FAKE_MCP_PROTOCOL=<v> → answers with that version;
// FAKE_MCP_NO_TOOLS=1 → no tools capability.
import readline from 'node:readline';

const SUPPORTED = ['2025-06-18', '2025-03-26', '2024-11-05'];

if (process.env.FAKE_MCP_FAIL === '1') {
  console.error('fake mcp: refusing to start');
  process.exit(3);
}

const TOOLS = [
  {
    name: 'echo',
    description: 'Echoes the text back.',
    inputSchema: { type: 'object', properties: { text: { type: 'string', description: 'text to echo' } }, required: ['text'] },
    annotations: { readOnlyHint: true },
  },
  {
    name: 'buy',
    description: 'Places a paper order.',
    inputSchema: { type: 'object', properties: { side: { type: 'string' }, amount_usd: { type: 'number' } }, required: ['side', 'amount_usd'] },
  },
  {
    name: 'boom',
    description: 'Always fails.',
    inputSchema: { type: 'object', properties: {} },
  },
  {
    name: 'slow',
    description: 'Answers after ms milliseconds.',
    inputSchema: { type: 'object', properties: { ms: { type: 'number' } } },
    annotations: { readOnlyHint: true },
  },
  {
    name: 'picture',
    description: 'Returns an image.',
    inputSchema: { type: 'object', properties: {} },
    annotations: { readOnlyHint: true },
  },
];
let extraTools = [];

const send = (msg) => process.stdout.write(`${JSON.stringify(msg)}\n`);

async function callTool(name, a = {}) {
  switch (name) {
    case 'echo':
      return { content: [{ type: 'text', text: `echo: ${a.text}` }] };
    case 'buy':
      return { content: [{ type: 'text', text: JSON.stringify({ ok: true, side: a.side, amount: a.amount_usd, env: process.env.FAKE_MCP_ENV ?? null }) }], structuredContent: { ok: true } };
    case 'boom':
      return { content: [{ type: 'text', text: 'the desk rejected the order' }], isError: true };
    case 'slow':
      await new Promise((r) => setTimeout(r, Number(a.ms ?? 1000)));
      return { content: [{ type: 'text', text: 'done' }] };
    case 'picture':
      return { content: [{ type: 'image', data: 'iVBORw0KGgo=', mimeType: 'image/png' }, { type: 'text', text: 'a picture' }] };
    case 'add_tool':
      extraTools.push({ name: 'later', description: 'Added at runtime.', inputSchema: { type: 'object', properties: {} } });
      send({ jsonrpc: '2.0', method: 'notifications/tools/list_changed' });
      return { content: [{ type: 'text', text: 'added' }] };
    default:
      throw Object.assign(new Error(`unknown tool ${name}`), { code: -32602 });
  }
}

async function handle(msg) {
  const { id, method, params } = msg;
  const isRequest = id !== undefined && id !== null;
  try {
    let result;
    if (method === 'initialize') {
      const capabilities = process.env.FAKE_MCP_NO_TOOLS === '1' ? {} : { tools: { listChanged: true } };
      result = {
        protocolVersion: process.env.FAKE_MCP_PROTOCOL ?? (SUPPORTED.includes(params?.protocolVersion) ? params.protocolVersion : SUPPORTED[0]),
        capabilities,
        serverInfo: { name: 'fake-desk', version: '1.2.3' },
        instructions: 'Call echo first. Orders fill after 2 s.',
      };
    } else if (method === 'ping') {
      result = {};
    } else if (method === 'tools/list') {
      const all = [...TOOLS, ...extraTools, { name: 'add_tool', description: 'Adds a tool and notifies.', inputSchema: { type: 'object', properties: {} } }];
      if (params?.cursor === 'page2') result = { tools: all.slice(3) };
      else result = { tools: all.slice(0, 3), nextCursor: 'page2' };
    } else if (method === 'tools/call') {
      try {
        result = await callTool(params?.name, params?.arguments);
      } catch (e) {
        if (e.code) throw e;
        result = { content: [{ type: 'text', text: e.message }], isError: true };
      }
    } else if (!isRequest) {
      if (method === 'notifications/initialized') {
        // ask the client for its roots and ping it (exercises the client's server-request handling)
        send({ jsonrpc: '2.0', id: 'srv-1', method: 'roots/list' });
        send({ jsonrpc: '2.0', id: 'srv-2', method: 'ping' });
      }
      return;
    } else {
      throw Object.assign(new Error(`method not found: ${method}`), { code: -32601 });
    }
    if (isRequest) send({ jsonrpc: '2.0', id, result });
  } catch (e) {
    if (isRequest) send({ jsonrpc: '2.0', id, error: { code: e.code || -32603, message: e.message } });
  }
}

const rl = readline.createInterface({ input: process.stdin });
rl.on('line', (line) => {
  if (!line.trim()) return;
  let msg;
  try {
    msg = JSON.parse(line);
  } catch {
    return send({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'parse error' } });
  }
  for (const m of Array.isArray(msg) ? msg : [msg]) {
    if (m && m.method) void handle(m);
    // replies to our own server requests (roots/list, ping) are ignored
  }
});
rl.on('close', () => process.exit(0));
console.error('fake mcp: ready');
