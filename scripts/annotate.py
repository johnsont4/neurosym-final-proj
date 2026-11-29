"""Local browser UI for hand-labeling rule sentences.

  python scripts/annotate.py [--results-dir results/v2] [--port 8765]

Expects <results-dir>/hand_label_sample.csv and the run's parquet files in <results-dir>/data/.
The first run writes <results-dir>/hand_label_items.csv: the 100 random sentences from
hand_label_sample.csv plus --per-rule sentences per rule drawn from those the rule flags
(score > 0.5), shuffled together. Scores stay in that file and never reach the browser, so
labeling is blind to both the scores and which pool an item came from.

Labels autosave to <results-dir>/hand_labels.jsonl, one line per save; the last line per uid wins.
Each rule label is "yes", "no", "unsure", or null.
"""
import argparse
import json
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slop.data import _TURN  # noqa: E402
from slop.rules import BASE_RULES, MIN_WORDS, n_words, sentence_rules  # noqa: E402

RULES = BASE_RULES + ["slop"]
SEED = 0


def build_items(results_dir, sentences, responses, per_rule):
    red = pd.read_parquet(results_dir / "data" / "redundancy_pairs.parquet")
    s = sentence_rules(sentences, red, responses)
    s["uid"] = s.response_id + ":" + s.sent_idx.astype(str)
    s["restates_ungated"] = s.p_restates
    picked = dict.fromkeys(pd.read_csv(results_dir / "hand_label_sample.csv").uid, "random")
    for rule in BASE_RULES:
        pool = s.uid[(s[rule] > 0.5) & ~s.uid.isin(picked)]
        picked.update(dict.fromkeys(pool.sample(min(per_rule, len(pool)), random_state=SEED), f"enriched_{rule}"))
    # Random picks that are fragments have no scores; Store skips them.
    items = s.set_index("uid").reindex(list(picked))[RULES + ["restates_ungated"]].rename_axis("uid").reset_index()
    items.insert(1, "source", items.uid.map(picked))
    return items.sample(frac=1, random_state=SEED).reset_index(drop=True)


def conversation(prompt):
    parts = _TURN.split(prompt)  # [turn0, role1, text1, ...]; the first turn is the user's
    return [{"role": "User", "text": parts[0].strip()}] + [
        {"role": role, "text": text.strip()} for role, text in zip(parts[1::2], parts[2::2])
    ]


def segments(response, sents, target):
    """Sentences located in the raw response so its formatting survives; gaps come along as plain text."""
    out, pos = [], 0
    for i, t in enumerate(sents):
        at = response.find(t, pos)
        if at < 0:  # the splitter rewrote something; fall back to one sentence per line
            return [{"text": t + "\n", "kind": "target" if i == target else "sent"} for i, t in enumerate(sents)]
        out.append({"text": response[pos:at], "kind": "gap"})
        out.append({"text": t, "kind": "target" if i == target else "sent"})
        pos = at + len(t)
    out.append({"text": response[pos:], "kind": "gap"})
    return out


class Store:
    def __init__(self, results_dir, per_rule):
        data = results_dir / "data"
        sentences = pd.read_parquet(data / "sentences.parquet")
        responses = pd.read_parquet(data / "responses.parquet")
        items_path = results_dir / "hand_label_items.csv"
        if not items_path.exists():
            print(f"building {items_path} ...", flush=True)
            build_items(results_dir, sentences, responses, per_rule).to_csv(items_path, index=False)
        uids = pd.read_csv(items_path).uid
        text = sentences.assign(uid=sentences.response_id + ":" + sentences.sent_idx.astype(str)).set_index("uid").text
        # Fragments are outside the rules' scope (see slop/rules.py), so they are not shown.
        self.uids = [u for u in uids if n_words(text[u]) >= MIN_WORDS]
        print(f"skipping {len(uids) - len(self.uids)} fragment items (< {MIN_WORDS} words)")

        rids = {u.split(":")[0] for u in self.uids}
        self.responses = responses[responses.response_id.isin(rids)].set_index("response_id")
        sub = sentences[sentences.response_id.isin(rids)].sort_values(["response_id", "sent_idx"])
        self.sents = sub.groupby("response_id").text.apply(list).to_dict()

        self.labels_path = results_dir / "hand_labels.jsonl"
        self.labels = {}
        if self.labels_path.exists():
            for line in self.labels_path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.labels[row["uid"]] = row

    def done(self, uid):
        row = self.labels.get(uid, {})
        return all(row.get(r) for r in RULES)

    def item(self, k):
        uid = self.uids[k]
        rid, idx = uid.split(":")
        r = self.responses.loc[rid]
        return {
            "k": k, "uid": uid,
            "turns": conversation(r.prompt),
            "segments": segments(r.response, self.sents[rid], int(idx)),
            "label": self.labels.get(uid, {}),
        }

    def save(self, row):
        row = {"uid": row["uid"], **{r: row.get(r) for r in RULES}, "notes": row.get("notes", ""), "ts": time.time()}
        self.labels[row["uid"]] = row
        with self.labels_path.open("a") as f:
            f.write(json.dumps(row) + "\n")


def handler(store):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, body, ctype="application/json"):
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self._send(PAGE, "text/html; charset=utf-8")
            elif self.path == "/api/state":
                self._send({"done": [store.done(u) for u in store.uids]})
            elif self.path.startswith("/api/item/"):
                self._send(store.item(int(self.path.rsplit("/", 1)[1])))
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/api/label":
                return self.send_error(404)
            store.save(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self._send({"ok": True})

        def log_message(self, *args):
            pass

    return Handler


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Slop Annotator</title>
<style>
  :root {
    --bg: #f7f7f5; --panel: #ffffff; --text: #1d1d1f; --muted: #6b6b70; --border: #dcdcd8;
    --accent: #2f6fdb; --target: #ffe58a; --sent-hover: #eef2fb; --user: #eaf1ff;
    --yes: #c93c3c; --no: #2e8a57; --unsure: #a07800;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #17181a; --panel: #212226; --text: #e8e8ea; --muted: #9a9aa2; --border: #36373c;
      --accent: #6d9cf0; --target: #6b5a12; --sent-hover: #2a2d36; --user: #1f2a40;
      --yes: #e46a6a; --no: #5cc28a; --unsure: #d6ad3a;
    }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  header { position: sticky; top: 0; z-index: 2; background: var(--panel); border-bottom: 1px solid var(--border);
           padding: 10px 20px; display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }
  header h1 { font-size: 16px; margin: 0; }
  .bar { flex: 1; min-width: 160px; height: 8px; background: var(--border); border-radius: 4px; overflow: hidden; }
  .bar > div { height: 100%; background: var(--accent); width: 0; transition: width .2s; }
  main { display: grid; grid-template-columns: minmax(0, 1fr) 360px; gap: 20px; padding: 20px; max-width: 1400px; margin: 0 auto; }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; margin-bottom: 16px; }
  .card h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); margin: 0 0 8px; }
  .prompt { max-height: 38vh; overflow: auto; }
  .turn { white-space: pre-wrap; padding: 8px 10px; border-radius: 6px; margin-bottom: 8px; }
  .turn.User { background: var(--user); }
  .turn .role { font-size: 12px; font-weight: 600; color: var(--muted); display: block; }
  .turn.last { outline: 2px solid var(--accent); }
  .response { white-space: pre-wrap; max-height: 60vh; overflow: auto; }
  .seg.target { background: var(--target); border-radius: 3px; padding: 1px 0; outline: 2px solid var(--target); }
  .seg.after { color: var(--muted); }
  .rule { margin-bottom: 14px; }
  .rule .name { font-weight: 600; }
  .rule .hint { font-size: 13px; color: var(--muted); }
  .opts { display: flex; gap: 6px; margin-top: 6px; }
  .opts button { flex: 1; padding: 7px 0; border: 1px solid var(--border); background: transparent; color: var(--text);
                 border-radius: 6px; cursor: pointer; font: inherit; }
  .opts button.on[data-v=yes] { background: var(--yes); border-color: var(--yes); color: #fff; }
  .opts button.on[data-v=no] { background: var(--no); border-color: var(--no); color: #fff; }
  .opts button.on[data-v=unsure] { background: var(--unsure); border-color: var(--unsure); color: #fff; }
  textarea { width: 100%; min-height: 70px; font: inherit; color: var(--text); background: var(--bg);
             border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; }
  .nav { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  .nav button { padding: 7px 12px; border: 1px solid var(--border); background: var(--bg); color: var(--text);
                border-radius: 6px; cursor: pointer; font: inherit; }
  .nav button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  .nav input { width: 64px; padding: 6px; font: inherit; background: var(--bg); color: var(--text);
               border: 1px solid var(--border); border-radius: 6px; }
  .status { font-size: 13px; color: var(--muted); margin-top: 8px; }
  details.guide summary { cursor: pointer; font-weight: 600; }
  details.guide dt { font-weight: 600; margin-top: 8px; }
  details.guide dd { margin: 2px 0 0; color: var(--muted); font-size: 14px; }
</style>
</head>
<body>
<header>
  <h1>Slop annotator</h1>
  <span id="pos"></span>
  <div class="bar"><div id="fill"></div></div>
  <span id="count"></span>
</header>
<main>
  <section>
    <div class="card"><h2>Prompt</h2><div class="prompt" id="prompt"></div></div>
    <div class="card"><h2>Response (target sentence highlighted; later sentences dimmed)</h2><div class="response" id="response"></div></div>
  </section>
  <aside>
    <div class="card" id="labels"></div>
    <div class="card">
      <h2>Notes</h2>
      <textarea id="notes" placeholder="Why, especially if slop = yes but no rule fits"></textarea>
    </div>
    <div class="card">
      <div class="nav">
        <button id="prev">Prev</button>
        <button id="next">Next</button>
        <button id="unl" class="primary">Next unlabeled</button>
        <input id="jump" type="number" min="1" title="Jump to item">
      </div>
      <div class="status" id="status"></div>
    </div>
    <div class="card">
      <details class="guide" open>
        <summary>Guidelines</summary>
        <dl>
          <dt>Redundant</dt>
          <dd>Repeats something already said earlier in the response. Paraphrases count; adding new detail does not. Only earlier sentences count.</dd>
          <dt>Restates</dt>
          <dd>Echoes the user's request back instead of answering ("You'd like to know how to..."). Judge it as you see it, including rewrite or summarize tasks.</dd>
          <dt>Irrelevant</dt>
          <dd>Doesn't help address the prompt: off-topic, generic filler, or an unneeded disclaimer.</dd>
          <dt>Slop (overall)</dt>
          <dd>Would you call this sentence slop for any reason, including ones the rules don't cover (tone, flattery, generic, templated)? If yes and no rule fits, say why in notes.</dd>
          <dt>Unsure</dt>
          <dd>Genuinely ambiguous. Excluded from precision/recall and counted separately.</dd>
        </dl>
      </details>
    </div>
  </aside>
</main>
<script>
const RULES = [
  ["redundant", "Redundant", "Repeats an earlier sentence"],
  ["restates", "Restates", "Echoes the user's request"],
  ["irrelevant", "Irrelevant", "Doesn't help answer the prompt"],
  ["slop", "Slop (overall)", "Your overall judgment"],
];
let done = [], k = 0, cur = null, noteTimer = null;
const $ = id => document.getElementById(id);

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

function progress() {
  const n = done.filter(Boolean).length;
  $("count").textContent = `${n} / ${done.length} labeled`;
  $("fill").style.width = `${100 * n / Math.max(done.length, 1)}%`;
  $("pos").textContent = `Item ${k + 1} of ${done.length}`;
  $("jump").max = done.length;
}

function renderLabels() {
  const box = $("labels");
  box.replaceChildren(el("h2", null, "Labels"));
  for (const [key, name, hint] of RULES) {
    const r = el("div", "rule");
    r.append(el("div", "name", name), el("div", "hint", hint));
    const opts = el("div", "opts");
    for (const v of ["yes", "no", "unsure"]) {
      const b = el("button", cur.label[key] === v ? "on" : "", v[0].toUpperCase() + v.slice(1));
      b.dataset.v = v;
      b.onclick = () => { cur.label[key] = cur.label[key] === v ? null : v; renderLabels(); save(); };
      opts.append(b);
    }
    r.append(opts);
    box.append(r);
  }
}

async function save() {
  const row = { uid: cur.uid, notes: $("notes").value };
  for (const [key] of RULES) row[key] = cur.label[key] || null;
  cur.label = { ...cur.label, ...row };
  await fetch("/api/label", { method: "POST", body: JSON.stringify(row) });
  done[k] = RULES.every(([key]) => row[key]);
  progress();
  $("status").textContent = (done[k] ? "Complete" : "Partial") + ", saved " + new Date().toLocaleTimeString();
}

async function load(i) {
  if (cur && noteTimer) { clearTimeout(noteTimer); noteTimer = null; await save(); }
  k = Math.max(0, Math.min(done.length - 1, i));
  location.hash = k + 1;
  cur = await (await fetch(`/api/item/${k}`)).json();

  const p = $("prompt");
  p.replaceChildren();
  const lastUser = cur.turns.map(t => t.role).lastIndexOf("User");
  cur.turns.forEach((t, i) => {
    const d = el("div", `turn ${t.role}${i === lastUser ? " last" : ""}`);
    d.append(el("span", "role", t.role + (i === lastUser ? " (last turn)" : "")), document.createTextNode(t.text));
    p.append(d);
  });

  const r = $("response");
  r.replaceChildren();
  let after = false, target = null;
  for (const s of cur.segments) {
    const span = el("span", `seg ${s.kind}${after ? " after" : ""}`, s.text);
    if (s.kind === "target") { target = span; after = true; }
    r.append(span);
  }

  $("notes").value = cur.label.notes || "";
  renderLabels();
  progress();
  $("status").textContent = done[k] ? "Complete" : (Object.keys(cur.label).length ? "Partial" : "Unlabeled");
  p.scrollTop = p.scrollHeight;
  r.scrollTop = 0;
  if (target) r.scrollTop = target.offsetTop - r.offsetTop - r.clientHeight / 3;
}

function nextUnlabeled() {
  for (let j = 1; j <= done.length; j++) {
    const i = (k + j) % done.length;
    if (!done[i]) return load(i);
  }
  $("status").textContent = "Everything is labeled.";
}

$("prev").onclick = () => load(k - 1);
$("next").onclick = () => load(k + 1);
$("unl").onclick = nextUnlabeled;
$("jump").onchange = e => load(parseInt(e.target.value, 10) - 1);
$("notes").oninput = () => { clearTimeout(noteTimer); noteTimer = setTimeout(() => { noteTimer = null; save(); }, 600); };

(async () => {
  done = (await (await fetch("/api/state")).json()).done;
  const h = parseInt(location.hash.slice(1), 10);
  const first = done.indexOf(false);
  load(h ? h - 1 : (first < 0 ? 0 : first));
})();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results" / "v2")
    ap.add_argument("--per-rule", type=int, default=20, help="enriched sentences per rule (first run only)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    store = Store(args.results_dir, args.per_rule)
    url = f"http://localhost:{args.port}/"
    print(f"{len(store.uids)} items, {sum(map(store.done, store.uids))} labeled. Labels -> {store.labels_path}")
    print(f"serving {url} (ctrl-c to stop)", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(store))
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
