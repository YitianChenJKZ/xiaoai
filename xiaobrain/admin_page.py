"""The admin page, kept as a string so the package needs no data files.

One self-contained document: no external assets, plain JavaScript. It holds no
data itself. It asks for the admin token, keeps it for the browser tab only, and
sends it as a bearer token with every API call. Whatever comes back is put into
the page as text, never as HTML, because it includes what people said to the
speaker and what the model answered.
"""

from __future__ import annotations

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>xiaobrain</title>
<style>
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { font: 16px/1.5 system-ui, sans-serif; max-width: 44rem; margin: 0 auto; padding: 0.75rem 0.75rem 5rem; }
header, .row { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; }
header { justify-content: space-between; }
h1 { font-size: 1.3rem; margin: 0; }
h2 { font-size: 1.1rem; margin: 1.75rem 0 0.5rem; border-bottom: 1px solid GrayText; }
input, textarea, button { font: inherit; padding: 0.5rem 0.65rem; max-width: 100%; }
input[type="text"], input[type="password"], textarea { display: block; width: 100%; margin: 0.4rem 0; }
ul { list-style: none; margin: 0.5rem 0 0.75rem; padding: 0; }
li { padding: 0.5rem 0; border-bottom: 1px dotted GrayText; }
li.first { border-top: 2px solid GrayText; }
pre { overflow-x: auto; }
.text { white-space: pre-wrap; overflow-wrap: anywhere; }
.meta { color: GrayText; font-size: 0.85rem; }
#notice { position: fixed; left: 0; right: 0; bottom: 0; margin: 0; padding: 0.7rem 1rem; background: Canvas; border-top: 2px solid GrayText; }
#notice.error { background: #b71c1c; border-color: #b71c1c; color: #fff; }
#notice:empty { display: none; }
[hidden] { display: none !important; }
</style>
</head>
<body>
<header>
  <h1>xiaobrain</h1>
  <button id="signout" type="button" hidden>Sign out</button>
</header>
<noscript>This page needs JavaScript.</noscript>

<form id="login" hidden>
  <input type="text" autocomplete="username" value="xiaobrain" hidden>
  <label for="token">Admin token (<code>admin_token</code> in the service settings)</label>
  <input id="token" type="password" autocomplete="current-password" required>
  <button>Open</button>
</form>

<main id="app" hidden>
  <p id="status" class="meta text"></p>
  <details id="details">
    <summary>Status details</summary>
    <pre id="status-json"></pre>
  </details>

  <h2>Ask</h2>
  <form id="ask">
    <textarea id="question" rows="2" required aria-label="Question" placeholder="Type what you would say to the speaker"></textarea>
    <div class="row">
      <button>Ask</button>
      <button id="say" type="button" hidden>Say it on the speaker</button>
    </div>
  </form>
  <p id="reply" class="text"></p>

  <h2>Documents</h2>
  <p id="usage" class="meta"></p>
  <ul id="documents"></ul>
  <form id="upload" class="row">
    <input id="files" type="file" multiple required aria-label="Text files to upload">
    <button>Upload</button>
  </form>
  <form id="paste">
    <input id="doc-name" type="text" required aria-label="Document name" placeholder="Or name some text, for example House rules">
    <textarea id="doc-text" rows="4" required aria-label="Document text" placeholder="and paste it here"></textarea>
    <button>Save text</button>
  </form>

  <h2>Memory</h2>
  <p id="memory-note" class="meta"></p>
  <ul id="memories"></ul>
  <form id="remember">
    <textarea id="memory-text" rows="2" required aria-label="New memory" placeholder="A fact to remember, in one sentence"></textarea>
    <div class="row">
      <button>Add</button>
      <button id="distill" type="button">Distill now</button>
    </div>
  </form>

  <h2>Conversation</h2>
  <button id="refresh" type="button">Refresh</button>
  <ul id="turns"></ul>
</main>

<p id="notice" role="status"></p>
<script>
"use strict";
const $ = (id) => document.getElementById(id);

// Reads the saved token, after saving `value` when one is given. It is kept
// for this tab only; where the browser blocks storage it lasts until a reload.
function keep(value) {
  try {
    if (value !== undefined) sessionStorage.setItem("xiaobrain-token", value);
    return sessionStorage.getItem("xiaobrain-token") || "";
  } catch (error) {
    return "";
  }
}

let token = keep();
let assistant = "Assistant";

// Builds an element. Children are appended as text nodes, never parsed as
// HTML, so nothing a person said or a model wrote can turn into markup.
function el(tag, props, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function notice(text, failed) {
  $("notice").textContent = text;
  $("notice").className = failed ? "error" : "";
}

const when = (ms) => new Date(ms).toLocaleString();
const count = (number) => number.toLocaleString();

async function api(method, path, body) {
  // A header is bytes: sending the token as UTF-8 lets any token work.
  const bytes = new TextEncoder().encode(token);
  const headers = {Authorization: "Bearer " + String.fromCharCode(...bytes)};
  const options = {method, headers};
  if (body instanceof FormData) {
    options.body = body;
  } else if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(data.error || `The service answered ${response.status}.`);
    error.status = response.status;
    throw error;
  }
  return data;
}

// Runs one action: locks its button meanwhile and shows what went wrong.
async function run(button, action) {
  notice("");
  if (button) button.disabled = true;
  try {
    await action();
  } catch (error) {
    if (error.status === 401 || error.status === 403) signOut();
    notice(error.status ? error.message : `Cannot reach the service: ${error.message}`, true);
  } finally {
    if (button) button.disabled = false;
  }
}

function button(label, action) {
  const node = el("button", {type: "button"}, label);
  node.addEventListener("click", () => run(node, action));
  return node;
}

function onClick(id, action) {
  $(id).addEventListener("click", () => run($(id), action));
}

function onSubmit(id, action) {
  $(id).addEventListener("submit", (event) => {
    event.preventDefault();
    run(event.submitter, action);
  });
}

function fill(id, items, empty) {
  $(id).replaceChildren(...(items.length ? items : [el("li", {className: "meta"}, empty)]));
}

// The plain values of a status object as "key: value"; times become readable.
function facts(data) {
  const out = [];
  for (const [key, value] of Object.entries(data || {})) {
    if (value === null || value === "" || typeof value === "object") continue;
    if (!key.endsWith("_ms")) out.push(`${key}: ${value}`);
    else if (value) out.push(`${key.slice(0, -3)}: ${when(value)}`);
  }
  return out;
}

async function loadStatus() {
  const status = await api("GET", "api/status");
  assistant = status.assistant_name;
  // One line each, so it is clear whose last_error is whose.
  $("status").textContent = [
    `${status.assistant_name} (${status.provider} ${status.model}) · mode: ${status.mode}`,
    status.speaker ? ["Speaker", ...facts(status.speaker)].join(" · ") : "No speaker attached",
    status.engine && ["Engine", ...facts(status.engine)].join(" · "),
  ].filter(Boolean).join("\n");
  $("status-json").textContent = JSON.stringify(status, null, 2);
  $("say").hidden = !status.speaker;
}

async function loadDocuments() {
  const data = await api("GET", "api/documents");
  $("usage").textContent = `About ${count(data.total_tokens)} of ${count(data.token_budget)} tokens used. `
    + "The assistant reads these with every question. Text or PDF files, up to 20 MB each. Uploading a name again replaces it.";
  fill("documents", data.documents.map((doc) => el("li", {},
    el("strong", {className: "text"}, doc.name),
    el("div", {className: "meta"},
      `about ${count(doc.est_tokens)} tokens, ${count(doc.chars)} characters, added ${when(doc.added_ms)}`),
    button("Delete", async () => {
      if (!confirm(`Delete the document "${doc.name}"?`)) return;
      await api("DELETE", `api/documents/${doc.id}`);
      await loadDocuments();
    }))), "No documents yet.");
}

async function loadMemories() {
  const data = await api("GET", "api/memories");
  $("memory-note").textContent = data.enabled
    ? "What the assistant keeps between conversations. Distill now saves what is worth keeping from the conversations so far."
    : "Memory is switched off (memory_enabled), so the assistant does not see these.";
  fill("memories", data.memories.map(memoryItem), "Nothing remembered yet.");
}

function memoryItem(memory) {
  const item = el("li", {},
    el("div", {className: "text"}, memory.text),
    el("div", {className: "meta"}, `${memory.origin}, ${when(memory.updated_ms)}`),
    el("div", {className: "row"},
      button("Edit", async () => editMemory(item, memory)),
      button("Delete", async () => {
        if (!confirm("Forget this?")) return;
        await api("DELETE", `api/memories/${memory.id}`);
        await loadMemories();
      })));
  return item;
}

function editMemory(item, memory) {
  const box = el("textarea", {rows: 3, value: memory.text, ariaLabel: "Memory text"});
  item.replaceChildren(box, el("div", {className: "row"},
    button("Save", async () => {
      await api("PUT", `api/memories/${memory.id}`, {text: box.value});
      await loadMemories();
    }),
    button("Cancel", loadMemories)));
  box.focus();
}

async function loadTurns() {
  const data = await api("GET", "api/turns?limit=50");
  let session = null;
  fill("turns", data.turns.map((turn) => {
    const who = turn.role === "user" ? "Person" : assistant;
    const item = el("li", {className: turn.session_id === session ? "" : "first"},
      el("div", {className: "meta"}, `${when(turn.ts_ms)} · ${who}${turn.interrupted ? " · interrupted" : ""}`),
      el("div", {className: "text"}, turn.text));
    session = turn.session_id;
    return item;
  }), "No conversation yet.");
}

function signOut() {
  token = keep("");
  $("login").hidden = false;
  $("app").hidden = $("signout").hidden = true;
  // Leave nothing private behind in the page.
  for (const id of ["status", "status-json", "reply", "documents", "memories", "turns"]) {
    $(id).replaceChildren();
  }
}

async function load() {
  await loadStatus();  // fails on a wrong token, before anything is shown
  keep(token);
  $("login").hidden = true;
  $("app").hidden = $("signout").hidden = false;
  await Promise.all([loadDocuments(), loadMemories(), loadTurns()]);
}

onSubmit("login", async () => {
  token = $("token").value.trim();
  await load();
  $("login").reset();
});

onSubmit("ask", async () => {
  $("reply").textContent = "…";
  try {
    // The question is logged even when the model fails, so reload either way.
    const data = await api("POST", "api/ask", {text: $("question").value}).finally(loadTurns);
    $("reply").textContent = data.reply || "(The model returned nothing.)";
  } catch (error) {
    $("reply").textContent = "";
    throw error;
  }
});

onClick("say", async () => {
  await api("POST", "api/say", {text: $("question").value});
  notice("The speaker said it.");
});

onSubmit("upload", async () => {
  const send = async () => {
    for (const file of $("files").files) {
      const form = new FormData();
      form.append("file", file);
      await api("POST", "api/documents", form).catch((error) => {
        error.message = `${file.name}: ${error.message}`;
        throw error;
      });
    }
  };
  await send().finally(loadDocuments);
  $("upload").reset();
  notice("Uploaded.");
});

onSubmit("paste", async () => {
  await api("POST", "api/documents", {name: $("doc-name").value, text: $("doc-text").value});
  $("paste").reset();
  await loadDocuments();
  notice("Saved.");
});

onSubmit("remember", async () => {
  await api("POST", "api/memories", {text: $("memory-text").value});
  $("remember").reset();
  await loadMemories();
});

onClick("distill", async () => {
  const done = await api("POST", "api/memories/consolidate");
  await loadMemories();
  if (!done.memory_enabled) {
    notice("Memory is switched off (memory_enabled), so nothing was distilled.", true);
    return;
  }
  let text = `Distilled ${done.distilled} conversation(s).`;
  if (done.in_use) text += ` ${done.in_use} still going on; it will be distilled when it ends.`;
  if (done.failed) text += ` ${done.failed} could not be distilled; see the service log.`;
  notice(text, Boolean(done.failed));
});

onClick("refresh", () => Promise.all([loadTurns(), loadStatus()]));
// The counts in the details change with every action: reload when they are opened.
$("details").addEventListener("toggle", () => $("details").open && run(null, loadStatus));
$("signout").addEventListener("click", signOut);
$("notice").addEventListener("click", () => notice(""));

// A token from earlier in this tab is tried first; otherwise ask for one.
(async () => {
  if (token) await run(null, load);
  if ($("app").hidden) $("login").hidden = false;
})();
</script>
</body>
</html>
"""
