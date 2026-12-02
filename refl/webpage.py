"""The page of the web view. It shows all text with textContent and text nodes, so nothing that a model or a file
writes is read as HTML."""

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reflect</title>
<style>
:root { color-scheme: light dark; --bg: #f6f6f3; --panel: #fff; --text: #1d1d1b; --dim: #6b6b65; --line: #deded7;
  --accent: #2563eb; --good: #15803d; --bad: #b91c1c; --think: #55554d; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #151514; --panel: #1f1f1d; --text: #e8e8e3; --dim: #9b9b93; --line: #35352f;
    --accent: #7aa2ff; --good: #5fd38a; --bad: #ff8a80; --think: #b6b6ac; }
}
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body { display: flex; flex-direction: column; background: var(--bg); color: var(--text);
  font: 14px/1.45 system-ui, sans-serif; }
header { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 18px; padding: 8px 16px;
  background: var(--panel); border-bottom: 1px solid var(--line); }
header span { color: var(--dim); }
header #phase { color: var(--text); font-weight: 600; }
header .warn { color: var(--bad); }
#results { flex-shrink: 0; max-height: 32%; overflow-y: auto; margin-bottom: 8px; }
#results:empty { display: none; }
#tally { margin: 0 0 6px; font-size: 12px; color: var(--dim); }
.result { display: grid; grid-template-columns: 7.5em 10em minmax(0, 1fr); gap: 8px; font-size: 12px;
  padding: 2px 0; border-top: 1px solid var(--line); }
.result span:last-child { overflow-wrap: anywhere; color: var(--dim); }
main { flex: 1; min-height: 0; display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  grid-template-rows: minmax(0, 1fr); gap: 14px; padding: 12px 16px; }
section { display: flex; flex-direction: column; min-height: 0; }
h2 { margin: 0 0 8px; font-size: 12px; letter-spacing: .06em; text-transform: uppercase; color: var(--dim); }
.feed { flex: 1; min-height: 0; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; }
.feed > * { flex-shrink: 0; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 8px 12px; }
summary { cursor: pointer; font-weight: 600; }
summary span { margin-left: 10px; font-weight: 400; color: var(--dim); }
hr { margin: 10px 0 0; border: 0; border-top: 1px dashed var(--line); }
.meta { margin-top: 8px; font-size: 12px; color: var(--dim); }
pre { margin: 4px 0 0; white-space: pre-wrap; overflow-wrap: anywhere; font: inherit; }
pre.thinking { color: var(--think); font-style: italic; border-left: 2px solid var(--line); padding-left: 8px; }
pre.tool, pre.call { font: 12px/1.45 ui-monospace, Consolas, monospace; }
pre.call { color: var(--accent); max-height: 12em; overflow: auto; }
.line { white-space: pre-wrap; overflow-wrap: anywhere; padding: 0 12px; color: var(--dim);
  font: 12px/1.45 ui-monospace, Consolas, monospace; }
.task { white-space: pre-wrap; overflow-wrap: anywhere; font-weight: 600; border-left: 4px solid var(--accent); }
.done, .good { color: var(--good) !important; }
.error, .bad { color: var(--bad) !important; }
@media (max-width: 800px) { main { grid-template-columns: minmax(0, 1fr); grid-template-rows: 1fr 1fr; } }
</style>
</head>
<body>
<header>
  <strong>Reflect</strong>
  <span id="phase"></span>
  <span id="counts"></span>
  <span id="task"></span>
  <span id="context" title="Tokens of the latest main request, of the context per slot"></span>
  <span id="models"></span>
  <span id="state">connecting...</span>
</header>
<main>
  <section><h2>Main task</h2><div class="feed" id="main"></div></section>
  <section>
    <h2>Reflectors and checks</h2>
    <p id="tally"></p>
    <div class="card" id="results"></div>
    <div class="feed" id="forks"></div>
  </section>
</main>
<script>
"use strict";
const $ = (id) => document.getElementById(id);
const feeds = { main: $("main"), forks: $("forks") };
const requests = new Map();   // item ID -> the block of one model request
const cards = new Map();      // actor name -> its card of the running phase
const latest = new Map();     // actor name -> its latest card
const doing = new Map();      // actor name -> [what it does, tone]
let counts = {};
let ended = false;
let info = {};
let task = null;              // the running or last task: when it started and ended, and its requests
const tallies = new Map();    // result word -> how often
// How a result reads: good, bad, or neither.
const TONES = { proven: "good", chosen: "good", verified: "good", "to follow": "good",
  dropped: "bad", refuted: "bad", false: "bad", dismissed: "bad" };

// In English like the rest of the page, so thousands do not look like the decimal points of the speeds.
const number = (value) => Math.round(value).toLocaleString("en-US");
const clock = (seconds) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
const share = (used, size) => `${number(used)} of ${number(size)} (${Math.round(100 * used / size)}%)`;

function showTask() {
  if (!task) return;
  const seconds = (task.ended || Date.now() / 1000) - task.started;
  const limit = info.max_requests ? ` of ${info.max_requests}` : "";
  $("task").textContent = `task ${clock(Math.max(0, seconds))}, ${task.main + task.forks}${limit} requests ` +
    `(main ${task.main}, forks ${task.forks}), ${number(task.tokens)} tokens out`;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// A card that can be folded away, with a title, the model, and the actor's status.
function card(title, model) {
  const box = el("details", "card");
  box.open = true;
  const summary = el("summary", "", title);
  box.status = el("span");
  summary.append(el("span", "", model), box.status);
  box.content = el("div");
  box.append(summary, box.content);
  return box;
}

function showStatus(name) {
  const box = latest.get(name), state = doing.get(name);
  if (box && state) {
    box.status.textContent = state[0];
    box.status.className = state[1];
  }
}

function request(item) {
  let box;
  if (item.fork) {
    box = cards.get(item.actor);
    if (!box) {
      box = card(item.actor, item.model);
      cards.set(item.actor, box);
      feeds.forks.append(box);
    } else if (box.branch !== item.branch) {
      box.content.append(el("hr"));  // Another fork of this actor, such as the verifier of its facts.
    }
    box.branch = item.branch;
    latest.set(item.actor, box);
    showStatus(item.actor);
  } else {
    box = card(item.actor, item.model);
    feeds.main.append(box);
  }
  const meta = el("div", "meta", "waiting for the server...");
  const body = el("div");
  box.content.append(meta, body);
  requests.set(item.id, { meta, body, kind: null, pre: null, model: item.model, fork: item.fork, at: item.at,
    speed: "" });
  if (task) {
    task[item.fork ? "forks" : "main"] += 1;
    showTask();
  }
}

// What a running request does: waiting for the server, or thinking and writing with its speed.
function showRunning(block) {
  const doing = { thinking: "thinking", writing: "writing", tool: "calling a tool" }[block.kind]
    || "waiting for the server";
  const seconds = block.at ? `, ${clock(Math.max(0, Date.now() / 1000 - block.at))}` : "";
  block.meta.textContent = `${doing}...${block.speed}${seconds}`;
}

// A finished request: its time, the server's token counts and speeds, and how full the context was.
function summary(block, record) {
  const n = record.numbers || {};
  const parts = [record.error || "done", `${record.seconds} s`];
  if (record.first !== null && record.first !== undefined) parts.push(`first token after ${record.first} s`);
  if (n.prompt !== undefined) {
    const cached = n.cached ? ` (${number(n.cached)} cached)` : "";
    const read = n.read_speed ? ` read at ${number(n.read_speed)} tok/s` : "";
    parts.push(`prompt ${number(n.prompt)} tokens${cached}${read}`);
  }
  const reply = n.reply !== undefined ? n.reply : record.tokens;
  if (reply) parts.push(`reply ${number(reply)} tokens${n.speed ? ` at ${n.speed.toFixed(1)} tok/s` : ""}`);
  if (n.drafted) parts.push(`${Math.round(100 * (n.accepted || 0) / n.drafted)}% of drafted tokens kept`);
  const size = (info.context || {})[block.model];
  if (size && n.prompt !== undefined) parts.push(`context ${share(n.prompt + (n.reply || 0), size)}`);
  return parts.join(" · ");
}

const handlers = {
  reset(record) {
    feeds.main.textContent = "";
    feeds.forks.textContent = "";
    for (const map of [requests, cards, latest, doing, tallies]) map.clear();
    counts = {};
    ended = false;
    info = {};
    task = null;
    for (const id of ["phase", "counts", "task", "context", "models", "results", "tally"]) $(id).textContent = "";
    handlers.info(record);
  },
  info(record) {
    info = record.info;
    if (!info.model) return;
    $("models").textContent = info.fork_model && info.fork_model !== info.model
      ? `main ${info.model}, forks ${info.fork_model}` : `model ${info.model}`;
    $("models").title = [info.workspace, info.session].filter(Boolean).join("\n");
    document.title = `Reflect - ${(info.workspace || "").split(/[\\/]/).pop()}`;
  },
  item(record) {
    if (record.type === "request") {
      request(record);
    } else if (record.type === "task") {
      task = { started: record.at, ended: null, main: 0, forks: 0, tokens: 0 };
      feeds.main.append(el("div", "card task", record.text));
      feeds.forks.append(el("div", "line", `Task: ${record.text.slice(0, 120)}`));
      counts = {};
      $("counts").textContent = "";
    } else {
      if (record.ends) {
        if (task) {
          task.ended = record.at;
          showTask();
        }
        $("phase").textContent = record.style === "error" ? "Task stopped" : "Task finished";
        $("counts").textContent = "";
      }
      feeds[record.column].append(el("div", `line ${record.style || ""}`, record.text));
    }
  },
  text(record) {
    const block = requests.get(record.id);
    if (!block) return;
    if (block.kind !== record.kind) {
      block.kind = record.kind;
      block.pre = el("pre", record.kind);
      block.body.append(block.pre);
      showRunning(block);
    }
    block.pre.append(record.text);
  },
  rate(record) {
    const block = requests.get(record.id);
    if (!block) return;
    block.speed = ` ${number(record.tokens)} tokens, ${record.rate} tok/s`;
    showRunning(block);
  },
  result(record) {
    const row = el("div", "result");
    row.append(el("strong", TONES[record.result] || "", record.result), el("span", "", record.name),
      el("span", "", record.detail));
    row.title = record.kind;
    $("results").append(row);
    $("results").scrollTop = $("results").scrollHeight;
    const key = `${record.kind}: ${record.result}`;
    tallies.set(key, (tallies.get(key) || 0) + 1);
    $("tally").textContent = [...tallies].map(([name, count]) => `${name} ${count}`).join(" · ");
  },
  end(record) {
    const block = requests.get(record.id);
    if (!block) return;
    if (record.calls.length) {
      // The streamed arguments carry no names, so the finished calls take their place.
      for (const pre of block.body.querySelectorAll("pre.tool")) pre.remove();
      for (const [name, args] of record.calls) block.body.append(el("pre", "call", `${name} ${args}`));
    }
    block.meta.textContent = summary(block, record);
    const n = record.numbers || {};
    if (task) {
      task.tokens += n.reply !== undefined ? n.reply : record.tokens;
      showTask();
    }
    const size = (info.context || {})[block.model];
    if (!block.fork && size && n.prompt !== undefined) {
      const used = n.prompt + (n.reply || 0);
      $("context").textContent = `context ${share(used, size)}`;
      $("context").className = used > 0.7 * size ? "warn" : "";
    }
    block.meta.className = record.error ? "meta error" : "meta";
    requests.delete(record.id);
  },
  phase(record) {
    cards.clear();  // The next check, reflection, or plan check starts its own cards.
    counts = {};
    $("phase").textContent = record.phase;
    $("counts").textContent = "";
  },
  counts(record) {
    Object.assign(counts, record.counts);
    $("counts").textContent = Object.entries(counts).map(([name, [done, total]]) => `${name} ${done}/${total}`)
      .join(", ");
  },
  actor(record) {
    doing.set(record.name, [record.doing, record.tone]);
    showStatus(record.name);
  },
  bye() {
    ended = true;
    $("state").textContent = "refl has exited";
  },
};

// The running times, which pass without new records, such as while the server reads a long prompt.
setInterval(() => {
  if (ended) return;
  showTask();
  for (const block of requests.values()) showRunning(block);
}, 1000);

const events = new EventSource("/events");
events.onopen = () => { $("state").textContent = "live"; };
events.onerror = () => { if (!ended) $("state").textContent = "disconnected, retrying..."; };
events.onmessage = (event) => {
  // A feed follows its end while the reader is there, and stays put once they scroll up.
  const following = Object.values(feeds).filter((feed) => feed.scrollHeight - feed.scrollTop - feed.clientHeight < 40);
  for (const record of JSON.parse(event.data)) {
    if (handlers[record.t]) handlers[record.t](record);
  }
  for (const feed of following) feed.scrollTop = feed.scrollHeight;
};
</script>
</body>
</html>
"""
