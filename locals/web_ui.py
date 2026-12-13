"""Self-contained HTTP Web Chat and Live Telemetry UI served at ``GET /``."""

WEB_UI_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Locals · Chat &amp; Telemetry</title>
<style>
:root{
  --bg:#f6f7f9;--panel:#ffffff;--panel-2:#f0f2f5;--border:#dfe3ea;
  --text:#171a21;--muted:#636b78;--accent:#2563eb;--accent-fg:#ffffff;
  --accent-soft:rgba(37,99,235,.10);--code-bg:#eef1f6;--think-bg:#f8f9fc;
  --user-bg:#2563eb;--user-fg:#ffffff;--danger:#dc2626;--ok:#16a34a;
  --shadow:0 1px 3px rgba(0,0,0,.06);
  --sans:-apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  --mono:"SF Mono",ui-monospace,Menlo,Monaco,Consolas,monospace;
}
@media(prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    --bg:#0d1016;--panel:#151922;--panel-2:#1c222e;--border:#272f3f;
    --text:#e6ebf2;--muted:#8e99ab;--accent:#5b8cff;--accent-fg:#0b1020;
    --accent-soft:rgba(91,140,255,.14);--code-bg:#0c0f15;--think-bg:#121722;
    --user-bg:#2563eb;--user-fg:#ffffff;--danger:#f87171;--ok:#4ade80;
    --shadow:0 1px 4px rgba(0,0,0,.35);
  }
}
:root[data-theme="dark"]{
  --bg:#0d1016;--panel:#151922;--panel-2:#1c222e;--border:#272f3f;
  --text:#e6ebf2;--muted:#8e99ab;--accent:#5b8cff;--accent-fg:#0b1020;
  --accent-soft:rgba(91,140,255,.14);--code-bg:#0c0f15;--think-bg:#121722;
  --user-bg:#2563eb;--user-fg:#ffffff;--danger:#f87171;--ok:#4ade80;
  --shadow:0 1px 4px rgba(0,0,0,.35);
}
*{box-sizing:border-box}
html,body{height:100%;margin:0;background:var(--bg);color:var(--text);font:14px/1.55 var(--sans);-webkit-font-smoothing:antialiased}
button,input,select,textarea{font:inherit;color:inherit}
button{cursor:pointer;border:1px solid var(--border);background:var(--panel);border-radius:8px;padding:6px 10px;transition:background .12s,border-color .12s}
button:hover:not(:disabled){background:var(--panel-2)}
button:disabled{opacity:.5;cursor:not-allowed}
button.primary{background:var(--accent);color:var(--accent-fg);border-color:transparent;font-weight:600}
button.primary:hover:not(:disabled){filter:brightness(1.06)}
button.ghost{background:transparent;border-color:transparent}
button.ghost:hover:not(:disabled){background:var(--panel-2)}
button.danger{color:var(--danger)}
.app{display:flex;height:100vh;overflow:hidden}
.sidebar{width:268px;flex:0 0 268px;background:var(--panel);border-right:1px solid var(--border);display:flex;flex-direction:column;transition:transform .18s ease}
.sb-head{padding:12px 14px;border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;gap:8px}
.brand{display:flex;align-items:center;gap:8px;font-weight:700;font-size:15px}
.dot{width:8px;height:8px;border-radius:50%;background:var(--muted);flex:none}
.dot.ok{background:var(--ok)}
.dot.err{background:var(--danger)}
.sb-actions{padding:10px 12px;display:flex;gap:8px}
.sb-actions button{flex:1}
.chat-list{flex:1;overflow:auto;padding:4px 8px 12px}
.chat-item{display:flex;align-items:center;gap:6px;padding:8px 10px;border-radius:8px;cursor:pointer;margin-bottom:2px;border:1px solid transparent}
.chat-item:hover{background:var(--panel-2)}
.chat-item.active{background:var(--accent-soft);border-color:rgba(91,140,255,.30)}
.chat-item-title{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:13px}
.chat-item-del{opacity:0;padding:2px 6px;font-size:12px;border:none;background:transparent;color:var(--muted)}
.chat-item:hover .chat-item-del{opacity:1}
.chat-item-del:hover{color:var(--danger);background:transparent}
.sb-foot{padding:10px 12px;border-top:1px solid var(--border);font-size:12px;color:var(--muted);display:flex;justify-content:space-between;align-items:center}
.main{flex:1;min-width:0;display:flex;flex-direction:column;height:100vh}
.topbar{background:var(--panel);border-bottom:1px solid var(--border);padding:8px 14px;display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.top-left,.top-right{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.menu-btn{display:none}
.pill{display:inline-flex;align-items:center;gap:6px;padding:4px 9px;border-radius:999px;background:var(--panel-2);border:1px solid var(--border);font-size:12px;color:var(--muted);white-space:nowrap}
.pill b{color:var(--text);font-weight:600}
select.ctl,input.ctl{background:var(--panel);border:1px solid var(--border);border-radius:8px;padding:4px 8px;font-size:12.5px}
.drawer{background:var(--panel);border-bottom:1px solid var(--border);padding:12px 16px;display:none;max-height:48vh;overflow:auto}
.drawer.open{display:block}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px}
.field{display:flex;flex-direction:column;gap:4px}
.field label{font-size:11.5px;color:var(--muted);font-weight:600}
textarea.ctl{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:7px 9px;resize:vertical;min-height:60px;font-size:13px}
.tabs{display:flex;gap:6px;margin-bottom:10px;border-bottom:1px solid var(--border);padding-bottom:8px;flex-wrap:wrap}
.tab.active{background:var(--accent-soft);border-color:var(--accent);color:var(--accent);font-weight:600}
table{width:100%;border-collapse:collapse;font-size:12.5px;margin-top:6px}
th,td{padding:5px 8px;border-bottom:1px solid var(--border);text-align:right}
th:first-child,td:first-child{text-align:left}
.messages{flex:1;overflow:auto;padding:20px 16px 12px}
.msg-wrap{max-width:860px;margin:0 auto 16px;display:flex;flex-direction:column;gap:6px}
.empty{max-width:680px;margin:8vh auto 0;text-align:center;color:var(--muted)}
.empty h2{color:var(--text);margin:0 0 6px;font-size:20px}
.starters{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px;margin-top:16px;text-align:left}
.starter{padding:10px 12px;border-radius:10px;background:var(--panel);border:1px solid var(--border);font-size:13px;box-shadow:var(--shadow)}
.msg{padding:12px 14px;border-radius:12px;border:1px solid var(--border);background:var(--panel);box-shadow:var(--shadow);overflow-wrap:anywhere}
.msg.user{align-self:flex-end;background:var(--user-bg);color:var(--user-fg);border-color:transparent;max-width:82%}
.msg.assistant{width:100%}
.msg-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;font-size:11.5px;color:var(--muted)}
.msg.user .msg-head{color:rgba(255,255,255,.8)}
.msg-actions{display:flex;gap:4px;opacity:.75}
.msg:hover .msg-actions{opacity:1}
.msg-actions button{padding:2px 6px;font-size:11.5px;border-radius:6px;background:transparent}
.msg.user .msg-actions button{border-color:rgba(255,255,255,.3);color:#fff}
details.think{background:var(--think-bg);border:1px solid var(--border);border-radius:8px;padding:6px 10px;margin-bottom:10px}
details.think summary{cursor:pointer;font-size:12px;color:var(--muted);font-weight:600;user-select:none}
.think-body{margin-top:6px;font-size:12.5px;color:var(--muted);white-space:pre-wrap;font-family:var(--mono);max-height:320px;overflow:auto}
.tool-blk{margin:8px 0;border:1px solid var(--border);border-radius:8px;overflow:hidden;background:var(--think-bg)}
.tool-hd{display:flex;justify-content:space-between;align-items:center;padding:4px 10px;border-bottom:1px solid var(--border);font:11.5px var(--mono);color:var(--muted);background:var(--panel-2)}
.tool-blk pre{margin:0;padding:8px 10px;overflow:auto;font:12px/1.45 var(--mono)}
.md h1,.md h2,.md h3{margin:12px 0 6px;line-height:1.3}
.md h1{font-size:1.25em}.md h2{font-size:1.12em}.md h3{font-size:1.02em}
.md p{margin:6px 0}
.md ul,.md ol{margin:6px 0;padding-left:20px}
.md blockquote{margin:8px 0;padding:4px 10px;border-left:3px solid var(--accent);color:var(--muted);background:var(--panel-2);border-radius:0 6px 6px 0}
.md code{font-family:var(--mono);font-size:.9em;background:var(--code-bg);padding:1px 5px;border-radius:5px}
.msg.user .md code{background:rgba(0,0,0,.2)}
.code-blk{margin:8px 0;border:1px solid var(--border);border-radius:8px;overflow:hidden;background:var(--code-bg)}
.code-hd{display:flex;justify-content:space-between;align-items:center;padding:4px 10px;border-bottom:1px solid var(--border);font:11.5px var(--mono);color:var(--muted);background:var(--panel-2)}
.code-hd button{padding:2px 7px;font-size:11px}
.code-blk pre{margin:0;padding:10px 12px;overflow:auto;font:12.5px/1.45 var(--mono)}
.code-blk pre code{background:none;padding:0}
.composer-wrap{background:var(--panel);border-top:1px solid var(--border);padding:10px 16px 12px}
.composer{max-width:860px;margin:0 auto;display:flex;flex-direction:column;gap:8px}
.input-row{display:flex;gap:8px;align-items:flex-end}
.input-row textarea{flex:1;min-height:46px;max-height:220px;padding:10px 12px;border-radius:10px;border:1px solid var(--border);background:var(--bg);resize:none;line-height:1.45}
.input-row textarea:focus{outline:2px solid var(--accent);outline-offset:-1px}
.composer-meta{display:flex;justify-content:space-between;align-items:center;font-size:11.5px;color:var(--muted);flex-wrap:wrap;gap:6px}
.err-box{color:var(--danger);font-size:12.5px;margin-top:4px}
@media(max-width:820px){
  .sidebar{position:fixed;left:0;top:0;bottom:0;z-index:20;transform:translateX(-100%)}
  .sidebar.open{transform:translateX(0)}
  .menu-btn{display:inline-flex}
}
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar" id="sidebar">
    <div class="sb-head">
      <div class="brand"><span class="dot" id="healthDot"></span><span>Locals</span></div>
      <button class="ghost" id="themeBtn" title="Toggle theme">Theme</button>
    </div>
    <div class="sb-actions">
      <button class="primary" id="newChatBtn">+ New chat</button>
      <button id="exportBtn" title="Export current chat as Markdown">Export</button>
    </div>
    <div class="chat-list" id="chatList"></div>
    <div class="sb-foot">
      <span id="sidebarStatus">connecting…</span>
      <a href="/status" target="_blank" style="color:var(--accent);text-decoration:none">/status</a>
    </div>
  </aside>

  <main class="main">
    <header class="topbar">
      <div class="top-left">
        <button class="menu-btn" id="menuBtn">Chats</button>
        <select class="ctl" id="modelSel" title="Served model / engine"></select>
        <label class="pill" title="Enable reasoning / think block">
          <input type="checkbox" id="thinkChk"> <span>Thinking</span>
        </label>
        <select class="ctl" id="effortSel" title="Reasoning effort" style="display:none"></select>
      </div>
      <div class="top-right">
        <span class="pill" id="memPill">GPU: <b>—</b></span>
        <span class="pill" id="tpsPill">Decode: <b>—</b></span>
        <span class="pill" id="cachePill">Cache: <b>—</b></span>
        <button id="settingsBtn">Settings</button>
        <button id="telemetryBtn">Status &amp; API</button>
      </div>
    </header>

    <section class="drawer" id="settingsDrawer">
      <div class="grid">
        <div class="field">
          <label for="tempInp">Temperature (blank = server default)</label>
          <input class="ctl" id="tempInp" type="number" step="0.05" min="0" max="2" placeholder="server default">
        </div>
        <div class="field">
          <label for="maxTokInp">Max tokens (blank = server default)</label>
          <input class="ctl" id="maxTokInp" type="number" step="256" min="64" max="131072" placeholder="server default">
        </div>
      </div>
      <div class="field" style="margin-top:10px">
        <label for="sysInp">System prompt (saved per chat)</label>
        <textarea class="ctl" id="sysInp" placeholder="Optional system instructions…"></textarea>
      </div>
    </section>

    <section class="drawer" id="telemetryDrawer">
      <div class="tabs">
        <button class="tab active" data-tab="live">Live Telemetry</button>
        <button class="tab" data-tab="api">API &amp; OpenCode Snippets</button>
      </div>
      <div id="tabLive"></div>
      <div id="tabApi" style="display:none"></div>
    </section>

    <div class="messages" id="messages"></div>

    <div class="composer-wrap">
      <div class="composer">
        <div class="input-row">
          <textarea id="promptInp" placeholder="Message Locals… (Enter to send, Shift+Enter for newline)" rows="1"></textarea>
          <button class="primary" id="sendBtn">Send</button>
          <button class="danger" id="stopBtn" style="display:none">Stop</button>
        </div>
        <div class="composer-meta">
          <span id="metaHint">Same-origin streaming via <code>/v1/chat/completions</code></span>
          <span id="lastUsage"></span>
        </div>
      </div>
    </div>
  </main>
</div>

<script>
(() => {
  const $ = id => document.getElementById(id);
  const STORE_CHATS = "locals.ui.chats.v1";
  const STORE_ACTIVE = "locals.ui.active.v1";
  const STORE_THEME = "locals.ui.theme.v1";
  const STORE_PREFS = "locals.ui.prefs.v1";

  let stats = null;
  let models = [];
  let chats = loadJson(STORE_CHATS, []);
  let activeId = localStorage.getItem(STORE_ACTIVE) || "";
  let prefs = loadJson(STORE_PREFS, {model: "", thinking: null, effort: "", temp: "", maxTokens: ""});
  let aborter = null;
  let streamingChatId = null;

  function loadJson(key, fallback) {
    try { const v = localStorage.getItem(key); return v ? JSON.parse(v) : fallback; }
    catch { return fallback; }
  }
  function saveChats() { localStorage.setItem(STORE_CHATS, JSON.stringify(chats)); }
  function savePrefs() { localStorage.setItem(STORE_PREFS, JSON.stringify(prefs)); }
  function uid() { return Date.now().toString(36) + Math.random().toString(36).slice(2, 7); }
  function esc(s) {
    return String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
  }

  function applyTheme(t) {
    if (t === "dark" || t === "light") document.documentElement.setAttribute("data-theme", t);
    else document.documentElement.removeAttribute("data-theme");
  }
  applyTheme(localStorage.getItem(STORE_THEME) || "");
  $("themeBtn").onclick = () => {
    const cur = document.documentElement.getAttribute("data-theme") || "";
    const next = cur === "dark" ? "light" : cur === "light" ? "" : "dark";
    localStorage.setItem(STORE_THEME, next);
    applyTheme(next);
  };

  function ensureChat() {
    let c = chats.find(x => x.id === activeId);
    if (!c) {
      if (!chats.length) {
        c = {id: uid(), title: "New chat", system: "", messages: []};
        chats.unshift(c);
        saveChats();
      } else {
        c = chats[0];
      }
      activeId = c.id;
      localStorage.setItem(STORE_ACTIVE, activeId);
    }
    return c;
  }

  function newChat() {
    if (aborter) return;
    const c = {id: uid(), title: "New chat", system: "", messages: []};
    chats.unshift(c);
    activeId = c.id;
    localStorage.setItem(STORE_ACTIVE, activeId);
    saveChats();
    renderAll();
    $("promptInp").focus();
  }

  function formatInline(s) {
    let out = esc(s);
    const codes = [];
    out = out.replace(/`([^`]+)`/g, (_, c) => {
      codes.push(`<code>${c}</code>`);
      return `\x00C${codes.length - 1}\x00`;
    });
    out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
      (_, label, url) => `<a href="${url}" target="_blank" rel="noopener noreferrer" style="color:var(--accent)">${label}</a>`);
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
    return out.replace(/\x00C(\d+)\x00/g, (_, i) => codes[+i]);
  }

  function renderMarkdown(text) {
    const src = String(text || "").replace(/\r\n/g, "\n");
    const blocks = [];
    const fenced = src.replace(/```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = blocks.length;
      blocks.push(`<div class="code-blk"><div class="code-hd"><span>${esc(lang || "text")}</span>` +
        `<button type="button" data-copy-code="${idx}">Copy</button></div>` +
        `<pre><code>${esc(code.replace(/\n$/, ""))}</code></pre></div>`);
      return `\n\x00B${idx}\x00\n`;
    });
    const lines = fenced.split("\n");
    const html = [];
    let listTag = null;
    const closeList = () => { if (listTag) { html.push(`</${listTag}>`); listTag = null; } };
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const bMatch = line.match(/^\x00B(\d+)\x00$/);
      if (bMatch) { closeList(); html.push(blocks[+bMatch[1]]); continue; }
      if (!line.trim()) { closeList(); continue; }
      const h = line.match(/^(#{1,3})\s+(.*)$/);
      if (h) { closeList(); html.push(`<h${h[1].length}>${formatInline(h[2])}</h${h[1].length}>`); continue; }
      if (line.startsWith("> ")) { closeList(); html.push(`<blockquote>${formatInline(line.slice(2))}</blockquote>`); continue; }
      const ul = line.match(/^\s*[-*]\s+(.*)$/);
      if (ul) {
        if (listTag !== "ul") { closeList(); listTag = "ul"; html.push("<ul>"); }
        html.push(`<li>${formatInline(ul[1])}</li>`);
        continue;
      }
      const ol = line.match(/^\s*\d+\.\s+(.*)$/);
      if (ol) {
        if (listTag !== "ol") { closeList(); listTag = "ol"; html.push("<ol>"); }
        html.push(`<li>${formatInline(ol[1])}</li>`);
        continue;
      }
      if (line.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
        closeList();
        const splitRow = r => r.trim().replace(/^\||\|$/g, "").split("|").map(x => formatInline(x.trim()));
        const hdr = splitRow(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].includes("|") && lines[i].trim()) { rows.push(splitRow(lines[i])); i++; }
        i--;
        let t = "<table><thead><tr>" + hdr.map(c => `<th>${c}</th>`).join("") + "</tr></thead><tbody>";
        for (const r of rows) t += "<tr>" + hdr.map((_, j) => `<td>${r[j] || ""}</td>`).join("") + "</tr>";
        html.push(t + "</tbody></table>");
        continue;
      }
      closeList();
      html.push(`<p>${formatInline(line)}</p>`);
    }
    closeList();
    return html.join("");
  }

  function renderSidebar() {
    const el = $("chatList");
    el.innerHTML = chats.map(c => `
      <div class="chat-item ${c.id === activeId ? "active" : ""}" data-id="${esc(c.id)}">
        <div class="chat-item-title">${esc(c.title || "New chat")}</div>
        <button class="chat-item-del" data-del="${esc(c.id)}" title="Delete chat">×</button>
      </div>
    `).join("");
    el.querySelectorAll(".chat-item").forEach(node => {
      node.onclick = e => {
        if (e.target.dataset.del) {
          if (aborter) return;
          chats = chats.filter(x => x.id !== e.target.dataset.del);
          if (activeId === e.target.dataset.del) activeId = "";
          saveChats();
          renderAll();
          return;
        }
        if (aborter) return;
        activeId = node.dataset.id;
        localStorage.setItem(STORE_ACTIVE, activeId);
        $("sidebar").classList.remove("open");
        renderAll();
      };
    });
  }

  function renderMessages() {
    const chat = ensureChat();
    $("sysInp").value = chat.system || "";
    const box = $("messages");
    const stick = box.scrollHeight - box.scrollTop - box.clientHeight < 120;
    if (!chat.messages.length) {
      box.innerHTML = `<div class="empty">
        <h2>${esc((stats && stats.short) ? "Chat with " + stats.short : "Locals Web Chat")}</h2>
        <p>Local Apple Silicon MLX inference with native reasoning, prompt caching, and live GPU telemetry.</p>
        <div class="starters">
          <button class="starter" data-p="Write a fast Python function to check primality cleanly, with type hints.">Python coding helper</button>
          <button class="starter" data-p="Explain Metal simdgroup reductions vs threadgroup memory barriers on Apple Silicon.">Apple GPU architecture</button>
          <button class="starter" data-p="Summarize the key tradeoffs between speculative decoding with MTP vs n-gram lookup.">Speculative decoding</button>
        </div>
      </div>`;
      box.querySelectorAll(".starter").forEach(b => {
        b.onclick = () => { $("promptInp").value = b.dataset.p; send(); };
      });
      return;
    }
    box.innerHTML = chat.messages.map((m, idx) => {
      const isUser = m.role === "user";
      const thinkHtml = (!isUser && m.reasoning) ? `
        <details class="think" ${m.streaming && !m.content ? "open" : ""}>
          <summary>${m.streaming && !m.content ? "Thinking…" : "Thought"}${m.think_s ? ` (${m.think_s.toFixed(1)}s)` : ""}</summary>
          <div class="think-body">${esc(m.reasoning)}</div>
        </details>` : "";
      const callsHtml = (!isUser && Array.isArray(m.tool_calls) && m.tool_calls.length) ? m.tool_calls.filter(Boolean).map(tc => {
        const fn = tc.function || {};
        let args = fn.arguments || "";
        try { args = JSON.stringify(JSON.parse(args), null, 2); } catch {}
        return `<div class="tool-blk"><div class="tool-hd"><span>Tool call: <b>${esc(fn.name || "tool")}</b></span>` +
          `${tc.id ? `<span>${esc(tc.id)}</span>` : ""}</div><pre><code>${esc(args || "{}")}</code></pre></div>`;
      }).join("") : "";
      const hasCalls = !isUser && Array.isArray(m.tool_calls) && m.tool_calls.some(Boolean);
      const bodyHtml = isUser
        ? `<div class="md"><p>${esc(m.content).replace(/\n/g, "<br>")}</p></div>`
        : `<div class="md">${renderMarkdown(m.content || (m.streaming && !m.reasoning && !hasCalls ? "…" : ""))}</div>`;
      const errHtml = m.error ? `<div class="err-box">${esc(m.error)}</div>` : "";
      const usageMeta = m.meta ? `<span>${esc(m.meta)}</span>` : "";
      const regenBtn = (!isUser && idx === chat.messages.length - 1 && !aborter)
        ? `<button type="button" data-regen="${idx}">Regenerate</button>` : "";
      const editBtn = (isUser && !aborter)
        ? `<button type="button" data-edit="${idx}">Edit</button>` : "";
      return `<div class="msg-wrap">
        <div class="msg ${isUser ? "user" : "assistant"}">
          <div class="msg-head">
            <span>${isUser ? "You" : esc(m.model || "Assistant")} ${usageMeta}</span>
            <div class="msg-actions">
              ${editBtn}${regenBtn}
              <button type="button" data-copy-msg="${idx}">Copy</button>
            </div>
          </div>
          ${thinkHtml}${bodyHtml}${callsHtml}${errHtml}
        </div>
      </div>`;
    }).join("");

    box.querySelectorAll("[data-copy-code]").forEach(btn => {
      btn.onclick = () => {
        const code = btn.closest(".code-blk").querySelector("pre code").textContent;
        navigator.clipboard?.writeText(code);
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = "Copy"; }, 1200);
      };
    });
    box.querySelectorAll("[data-copy-msg]").forEach(btn => {
      btn.onclick = () => {
        const m = chat.messages[+btn.dataset.copyMsg];
        navigator.clipboard?.writeText(m ? m.content : "");
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = "Copy"; }, 1200);
      };
    });
    box.querySelectorAll("[data-regen]").forEach(btn => {
      btn.onclick = () => {
        if (aborter) return;
        chat.messages.pop();
        saveChats();
        renderMessages();
        generate(chat);
      };
    });
    box.querySelectorAll("[data-edit]").forEach(btn => {
      btn.onclick = () => {
        if (aborter) return;
        const idx = +btn.dataset.edit;
        const m = chat.messages[idx];
        if (!m) return;
        $("promptInp").value = m.content;
        chat.messages = chat.messages.slice(0, idx);
        saveChats();
        renderMessages();
        $("promptInp").focus();
      };
    });
    if (stick) box.scrollTop = box.scrollHeight;
  }

  function renderAll() {
    renderSidebar();
    renderMessages();
    $("tempInp").value = prefs.temp;
    $("maxTokInp").value = prefs.maxTokens;
  }

  function syncControlsFromStats() {
    if (!stats) return;
    if (prefs.thinking === null && typeof stats.thinking_default === "boolean") {
      prefs.thinking = stats.thinking_default;
    }
    $("thinkChk").checked = !!prefs.thinking;

    const effSel = $("effortSel");
    const efforts = Array.isArray(stats.reasoning_efforts) ? stats.reasoning_efforts : [];
    const style = stats.thinking_style;
    if (efforts.length) {
      const key = JSON.stringify(efforts);
      if (effSel.dataset.effortsKey !== key) {
        const opts = efforts.map(e => `<option value="${esc(e)}">effort: ${esc(e)}</option>`).join("");
        effSel.innerHTML = `<option value="">effort: default</option>` + opts;
        effSel.dataset.effortsKey = key;
      }
      effSel.style.display = "inline-block";
      effSel.disabled = !$("thinkChk").checked;
      const want = prefs.effort || "";
      if (effSel.value !== want) effSel.value = want;
    } else if (style && style !== "none" && style !== "switch") {
      const key = "mode:" + style;
      if (effSel.dataset.effortsKey !== key) {
        effSel.innerHTML = `<option value="">mode: ${esc(style)}</option>`;
        effSel.dataset.effortsKey = key;
      }
      effSel.style.display = "none";
    } else {
      effSel.style.display = "none";
    }
  }

  function fmtMb(v) {
    if (v == null) return "—";
    return v >= 1000 ? (v / 1000).toFixed(1) + " GB" : Math.round(v) + " MB";
  }

  function renderTelemetry() {
    if (!stats) return;
    const m = stats.memory || {};
    $("healthDot").className = "dot ok";
    $("sidebarStatus").textContent = stats.short || "ready";
    $("memPill").innerHTML = `GPU: <b>${Math.round(m.gpu_active_mb || 0)} / ${Math.round(m.gpu_peak_mb || 0)} MB</b>`;

    const engines = stats.engines || {};
    const selEng = ($("modelSel").value || "").split("/")[0];
    const primary = engines[selEng] || engines.locals || Object.values(engines)[0] || {};
    const pToks = primary.decode_tokens != null ? primary.decode_tokens : primary.completion_tokens;
    const pTps = primary.decode_tok_s != null && primary.decode_tok_s > 0 ? primary.decode_tok_s : (primary.decode_s ? pToks / primary.decode_s : 0);
    const tps = pTps ? Number(pTps).toFixed(1) : "—";
    const cachePct = primary.prompt_tokens ? Math.round((100 * (primary.cached_tokens || 0)) / primary.prompt_tokens) + "%" : "—";
    $("tpsPill").innerHTML = `Decode: <b>${tps} tok/s</b>`;
    $("cachePill").innerHTML = `Cache: <b>${cachePct}</b>`;

    if ($("telemetryDrawer").classList.contains("open")) {
      let live = `<p style="margin:0 0 6px">Model <code>${esc(stats.model)}</code> · short <code>${esc(stats.short)}</code>` +
        ` · format <code>${esc(stats.tool_call_format || "—")}</code> · thinking <code>${esc(stats.thinking_style || "none")}</code>` +
        ` · uptime ${Math.round(stats.uptime_s || 0)}s · queue ${stats.queue_depth || 0}</p>`;
      live += `<p style="margin:0 0 8px;color:var(--muted);font-size:12px">GPU active ${fmtMb(m.gpu_active_mb)} · peak ${fmtMb(m.gpu_peak_mb)} · cache ${fmtMb(m.gpu_cache_mb)} · wired limit ${fmtMb(m.gpu_wired_limit_mb)} · OS free ${fmtMb(m.os_free_mb)} / avail ${fmtMb(m.os_available_mb)} / ${fmtMb(m.os_total_mb)} · RSS ${fmtMb(m.rss_mb)}</p>`;
      live += `<table><tr><th>Engine</th><th>Loaded</th><th>Reqs</th><th>Prompt</th><th>Cached</th><th>Out</th><th>Passes</th><th>Queue</th><th>Cache Mem</th><th>tok/s</th></tr>`;
      for (const [e, d] of Object.entries(engines)) {
        const dToks = d.decode_tokens != null ? d.decode_tokens : d.completion_tokens;
        const dVal = d.decode_tok_s != null && d.decode_tok_s > 0 ? d.decode_tok_s : (d.decode_s ? dToks / d.decode_s : 0);
        const dtps = dVal ? Number(dVal).toFixed(1) : "—";
        const cp = d.prompt_tokens ? Math.round((100 * (d.cached_tokens || 0)) / d.prompt_tokens) + "%" : "—";
        const q = (d.queued || 0) + (d.waiting_admission || 0);
        const cm = d.prompt_cache_mb != null ? `${fmtMb(d.prompt_cache_mb)}${d.prompt_cache_max_mb ? "/" + fmtMb(d.prompt_cache_max_mb) : ""} (${d.prompt_cache_entries || 0})` : "—";
        live += `<tr><td>${esc(e)}</td><td>${d.loaded ? "yes" : "no"}</td><td>${d.requests}</td>` +
          `<td>${d.prompt_tokens}</td><td>${cp}</td><td>${d.completion_tokens}</td><td>${d.passes}</td><td>${q}</td><td>${cm}</td><td>${dtps}</td></tr>`;
      }
      live += `</table>`;
      if (stats.active && stats.active.length) {
        live += `<h4 style="margin:10px 0 4px">Active rows (${stats.active.length})</h4>` +
          `<table><tr><th>Engine</th><th>Prompt tok</th><th>Out tok</th><th>Elapsed</th></tr>`;
        for (const a of stats.active) {
          live += `<tr><td>${esc(a.engine)}</td><td>${a.prompt_tokens}</td><td>${a.tokens}</td><td>${(Date.now() / 1000 - a.started).toFixed(1)}s</td></tr>`;
        }
        live += `</table>`;
      }
      $("tabLive").innerHTML = live;

      const base = location.origin;
      const mid = (models[0] && models[0].id) || ("locals/" + (stats.short || "active"));
      $("tabApi").innerHTML = `<div class="code-blk"><div class="code-hd"><span>Endpoints &amp; CLI</span></div><pre><code>Web UI:     ${esc(base)}/
Metrics:    ${esc(base)}/status   (${esc(base)}/stats)
OpenAI API: ${esc(base)}/v1
Anthropic:  ${esc(base)}/v1/messages
Ollama API: ${esc(base)}/api

curl ${esc(base)}/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${esc(mid)}","messages":[{"role":"user","content":"Hello"}]}'

opencode run -m ${esc(mid)} "Explain this repo"</code></pre></div>`;
    }
  }

  async function refreshServerInfo() {
    try {
      const [sRes, mRes] = await Promise.all([fetch("/stats"), fetch("/v1/models")]);
      if (sRes.ok) stats = await sRes.json();
      if (mRes.ok) {
        const mj = await mRes.json();
        models = (mj.data || []).filter(m => !String(m.id || "").endsWith("-thinking"));
        const sel = $("modelSel");
        const prev = prefs.model || sel.value;
        sel.innerHTML = models.map(m => `<option value="${esc(m.id)}">${esc(m.id)}</option>`).join("") ||
          `<option value="locals">locals</option>`;
        if (prev && [...sel.options].some(o => o.value === prev)) sel.value = prev;
        else if (sel.options.length) sel.value = sel.options[0].value;
        prefs.model = sel.value;
      }
      syncControlsFromStats();
      renderTelemetry();
    } catch {
      $("healthDot").className = "dot err";
      $("sidebarStatus").textContent = "offline";
    }
  }

  async function generate(chat) {
    const modelId = $("modelSel").value || "locals";
    const thinking = $("thinkChk").checked;
    const effort = $("effortSel").value;
    const reqMsgs = [];
    if (chat.system && chat.system.trim()) reqMsgs.push({role: "system", content: chat.system.trim()});
    for (const m of chat.messages) {
      if (m.role === "user" || m.role === "assistant") reqMsgs.push({role: m.role, content: m.content});
    }
    const payload = {
      model: modelId,
      messages: reqMsgs,
      stream: true,
      stream_options: {include_usage: true},
      chat_template_kwargs: {enable_thinking: thinking},
    };
    if (!thinking) payload.reasoning_effort = "none";
    else if (effort) payload.reasoning_effort = effort;
    if (prefs.temp !== "" && !Number.isNaN(+prefs.temp)) payload.temperature = +prefs.temp;
    if (prefs.maxTokens !== "" && !Number.isNaN(+prefs.maxTokens)) payload.max_tokens = +prefs.maxTokens;

    const reply = {role: "assistant", model: modelId, content: "", reasoning: "", tool_calls: [], streaming: true, think_s: 0, meta: "", error: ""};
    chat.messages.push(reply);
    streamingChatId = chat.id;
    aborter = new AbortController();
    $("sendBtn").style.display = "none";
    $("stopBtn").style.display = "inline-block";
    renderMessages();

    const t0 = performance.now();
    let thinkStart = 0;
    let tokCount = 0;
    let firstToken = 0;
    let usage = null;
    try {
      const resp = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload),
        signal: aborter.signal,
      });
      if (!resp.ok) {
        let msg = `HTTP ${resp.status}`;
        try { const e = await resp.json(); msg = (e.error && e.error.message) || msg; } catch {}
        throw new Error(msg);
      }
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      let dirty = false;
      const pump = setInterval(() => { if (dirty) { dirty = false; renderMessages(); } }, 60);
      try {
        while (true) {
          const {value, done} = await reader.read();
          if (done) break;
          buf += dec.decode(value, {stream: true});
          let nl;
          while ((nl = buf.indexOf("\n")) !== -1) {
            const line = buf.slice(0, nl).trim();
            buf = buf.slice(nl + 1);
            if (!line || !line.startsWith("data:")) continue;
            const raw = line.slice(5).trim();
            if (raw === "[DONE]") continue;
            let chunk;
            try { chunk = JSON.parse(raw); } catch { continue; }
            if (chunk.error) throw new Error(chunk.error.message || JSON.stringify(chunk.error));
            if (chunk.usage) usage = chunk.usage;
            const ch = chunk.choices && chunk.choices[0];
            const d = ch && ch.delta;
            if (!d) continue;
            if (d.reasoning_content) {
              if (!firstToken) firstToken = performance.now();
              if (!thinkStart) thinkStart = performance.now();
              reply.reasoning += d.reasoning_content;
              reply.think_s = (performance.now() - thinkStart) / 1000;
              tokCount++;
              dirty = true;
            }
            if (d.content) {
              if (!firstToken) firstToken = performance.now();
              if (thinkStart && !reply.think_s) reply.think_s = (performance.now() - thinkStart) / 1000;
              reply.content += d.content;
              tokCount++;
              dirty = true;
            }
            if (Array.isArray(d.tool_calls)) {
              if (!firstToken) firstToken = performance.now();
              if (thinkStart && !reply.think_s) reply.think_s = (performance.now() - thinkStart) / 1000;
              for (const tc of d.tool_calls) {
                const idx = Number.isInteger(tc.index) ? tc.index : 0;
                let cur = reply.tool_calls[idx];
                if (!cur) {
                  cur = {id: tc.id || "", type: tc.type || "function", function: {name: "", arguments: ""}};
                  reply.tool_calls[idx] = cur;
                }
                if (tc.id) cur.id = tc.id;
                if (tc.function) {
                  if (tc.function.name) cur.function.name += tc.function.name;
                  if (tc.function.arguments) cur.function.arguments += tc.function.arguments;
                }
              }
              tokCount++;
              dirty = true;
            }
          }
        }
      } finally {
        clearInterval(pump);
      }
    } catch (err) {
      if (err.name === "AbortError") reply.meta = "stopped";
      else reply.error = String(err.message || err);
    } finally {
      reply.streaming = false;
      const now = performance.now();
      const dt = Math.max(0.001, (now - t0) / 1000);
      const compTok = (usage && usage.completion_tokens) || tokCount;
      const promptTok = usage && usage.prompt_tokens;
      const loc = usage && usage.locals;
      const ttftS = (loc && typeof loc.ttft_s === "number" && loc.ttft_s > 0) ? loc.ttft_s : (firstToken ? (firstToken - t0) / 1000 : 0);
      const decDt = firstToken && compTok > 1 ? Math.max(0.001, (now - firstToken) / 1000) : dt;
      const tpsVal = (loc && typeof loc.decode_tok_s === "number" && loc.decode_tok_s > 0) ? loc.decode_tok_s : (firstToken && compTok > 1 ? (compTok - 1) / decDt : compTok / dt);
      const tps = Number(tpsVal).toFixed(1);
      if (!reply.error) {
        const ttftTxt = ttftS > 0 ? `TTFT ${ttftS.toFixed(2)}s · ` : "";
        reply.meta = (reply.meta ? reply.meta + " · " : "") + `${ttftTxt}${compTok} tok · ${tps} tok/s`;
        $("lastUsage").textContent = promptTok ? `Last: ${promptTok} prompt + ${compTok} output (${ttftTxt}${tps} tok/s)` : `${compTok} output (${ttftTxt}${tps} tok/s)`;
      }
      aborter = null;
      streamingChatId = null;
      $("sendBtn").style.display = "inline-block";
      $("stopBtn").style.display = "none";
      saveChats();
      renderSidebar();
      renderMessages();
      refreshServerInfo();
    }
  }

  function send() {
    if (aborter) return;
    const text = $("promptInp").value.trim();
    if (!text) return;
    const chat = ensureChat();
    if (!chat.messages.length) {
      chat.title = text.replace(/\s+/g, " ").slice(0, 48);
    }
    chat.messages.push({role: "user", content: text});
    $("promptInp").value = "";
    $("promptInp").style.height = "auto";
    saveChats();
    renderSidebar();
    generate(chat);
  }

  $("newChatBtn").onclick = newChat;
  $("menuBtn").onclick = () => $("sidebar").classList.toggle("open");
  $("sendBtn").onclick = send;
  $("stopBtn").onclick = () => { if (aborter) aborter.abort(); };
  $("exportBtn").onclick = () => {
    const chat = ensureChat();
    const md = [`# ${chat.title || "Locals Chat"}`, ""];
    if (chat.system) md.push(`> System: ${chat.system}`, "");
    for (const m of chat.messages) {
      md.push(`## ${m.role === "user" ? "User" : "Assistant"}`, "");
      if (m.reasoning) md.push("<details><summary>Thinking</summary>\n\n" + m.reasoning + "\n\n</details>", "");
      md.push(m.content || "", "");
    }
    const blob = new Blob([md.join("\n")], {type: "text/markdown"});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = (chat.title || "locals-chat").toLowerCase().replace(/[^a-z0-9]+/g, "-") + ".md";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  $("promptInp").addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
  });
  $("promptInp").addEventListener("input", () => {
    const el = $("promptInp");
    el.style.height = "auto";
    el.style.height = Math.min(220, el.scrollHeight) + "px";
  });

  $("modelSel").onchange = () => { prefs.model = $("modelSel").value; savePrefs(); };
  $("thinkChk").onchange = () => { prefs.thinking = $("thinkChk").checked; savePrefs(); syncControlsFromStats(); };
  $("effortSel").onchange = () => { prefs.effort = $("effortSel").value; savePrefs(); };
  $("tempInp").onchange = () => { prefs.temp = $("tempInp").value.trim(); savePrefs(); };
  $("maxTokInp").onchange = () => { prefs.maxTokens = $("maxTokInp").value.trim(); savePrefs(); };
  $("sysInp").onchange = () => { const c = ensureChat(); c.system = $("sysInp").value; saveChats(); };

  $("settingsBtn").onclick = () => {
    $("telemetryDrawer").classList.remove("open");
    $("settingsDrawer").classList.toggle("open");
  };
  $("telemetryBtn").onclick = () => {
    $("settingsDrawer").classList.remove("open");
    $("telemetryDrawer").classList.toggle("open");
    renderTelemetry();
  };
  document.querySelectorAll(".tab").forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b === btn));
      $("tabLive").style.display = btn.dataset.tab === "live" ? "block" : "none";
      $("tabApi").style.display = btn.dataset.tab === "api" ? "block" : "none";
    };
  });

  renderAll();
  refreshServerInfo();
  setInterval(() => {
    if (document.visibilityState === "visible") refreshServerInfo();
  }, 1500);
})();
</script>
</body>
</html>
"""
