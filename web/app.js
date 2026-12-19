"use strict";
const $ = (id) => document.getElementById(id);
const node = (tag, text, cls) => {
  const n = document.createElement(tag);
  n.textContent = text;
  if (cls) n.className = cls;
  return n;
};
const pct = (n) => (n * 100).toFixed(1) + "%";
const gain = (n) => (n > 0 ? "+" : "") + (n * 100).toFixed(1) + " pp";
const seconds = (ms) =>
  ms < 1000 ? ms + " ms" : (ms / 1000).toFixed(2) + " s";
const names = {
  ink: "Original Inkling",
  ink_full: "Original · detailed",
  gem: "Gemma 4 · teacher",
  release: "Switchboard · LoRA",
  ridge_export: "Switchboard · Ridge",
  bias: "Rank-one calibration",
  ridge: "Ridge edit",
  lora: "LoRA",
};
const languageNames = new Intl.DisplayNames(["en"], { type: "language" });
const language = (loc) => languageNames.of(loc.split("-")[0]);
const examples = [
  ["Español", $("text").value],
  ["日本語", "明日の朝六時に起こして。"],
  ["العربية", "هل ستمطر في القاهرة غدًا؟"],
  ["English", "Find me a ticket to Leeds for Friday."],
  ["한국어", "김치찌개 만드는 방법 알려 줘."],
  ["Français", "Lis mes derniers e-mails."],
  ["Kiswahili", "Ni saa ngapi Nairobi?"],
  ["Hindi", "मेरे लिए टैक्सी बुलाओ।"],
  ["Deutsch", "Lösch den Termin am Montag."],
  ["Português", "Toca jazz para mim."],
  ["Türkçe", "Bu hafta sonu şehirde hangi etkinlikler var?"],
  ["中文", "播放本地广播电台。"],
];
let routes = {},
  ready = false,
  busy = false,
  offset = 0,
  cases = [],
  page = 0;
const ports = {};
function tab(id) {
  for (const b of document.querySelectorAll("[data-tab]")) {
    b.setAttribute("aria-pressed", b.dataset.tab === id);
    $(b.dataset.tab).hidden = b.dataset.tab !== id;
  }
}
for (const b of document.querySelectorAll("[data-tab]"))
  b.onclick = () => tab(b.dataset.tab);
$("score").onclick = () => tab("results");
function readout(label, desc, time = "") {
  $("answer").textContent = label;
  $("desc").textContent = desc;
  $("timer").textContent = time;
  for (const [name, n] of Object.entries(ports))
    n.classList.toggle("on", name === label);
}
function reset() {
  $("comparisons").hidden = true;
  readout("Ready", "Run the router to light up a destination.");
  $("go").disabled = !ready || !$("text").value.trim();
  for (const b of $("examples").children)
    b.classList.toggle("active", b.title === $("text").value);
}
function choose(text) {
  if (busy) return;
  $("text").value = text;
  reset();
}
function examplesPage() {
  $("examples").replaceChildren();
  for (const [name, text] of examples.slice(offset, offset + 4)) {
    const b = node("button", name);
    b.title = text;
    b.onclick = () => choose(text);
    $("examples").append(b);
  }
  choose(examples[offset][1]);
}
$("shuffle").onclick = () => {
  offset = (offset + 4) % examples.length;
  examplesPage();
};
$("text").oninput = reset;
$("text").onkeydown = (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    $("go").click();
  }
};
examplesPage();
async function connect() {
  try {
    const state = await (await fetch("/status")).json();
    routes = state.routes;
    if (!$("ports").children.length) {
      Object.entries(routes).forEach(([key, [, desc]], i) => {
        const el = node("span", key, "port");
        el.title = desc;
        el.style.setProperty("--delay", -i * 0.12 + "s");
        $("ports").append(el);
        ports[key] = el;
        const line = node("div", "");
        line.append(node("b", key), desc);
        $("directory").append(line);
      });
    }
    ready = state.available.includes(state.models.release);
  } catch {
    ready = false;
  }
  $("status").textContent = ready ? "oMLX online" : "oMLX offline";
  $("status").classList.toggle("online", ready);
  $("go").disabled = !ready || busy || !$("text").value.trim();
  if (!ready) setTimeout(connect, 5000);
}
async function run() {
  if (!ready || busy) return;
  const text = $("text").value.trim(),
    compare = $("compare").checked;
  const primary = $("edition").value;
  const keys = compare
    ? [
        primary,
        primary === "release" ? "ridge_export" : "release",
        "ink",
        "ink_full",
        "gem",
      ]
    : [primary];
  const controls = document.querySelectorAll(
    "#studio button:not(#score),#text,#compare,#edition",
  );
  busy = true;
  controls.forEach((el) => (el.disabled = true));
  $("receiver").classList.add("busy");
  readout(
    "Routing…",
    "The first request can take a moment while the model loads.",
  );
  $("comparisons").hidden = !compare;
  $("compareRows").replaceChildren();
  const cells = {};
  for (const key of keys) {
    const tr = node("tr", "");
    cells[key] = [
      names[key],
      ["gem", "ink_full"].includes(key) ? "Detailed" : "Short",
      "Waiting…",
      "—",
      "—",
    ].map((s) => node("td", s));
    tr.append(...cells[key]);
    $("compareRows").append(tr);
  }
  for (const key of keys) {
    const row = cells[key];
    row[2].textContent = "Running…";
    try {
      const response = await fetch("/classify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, key }),
      });
      const d = await response.json();
      if (!response.ok) throw new Error(d.error || "Request failed");
      row[2].textContent = d.label || "Invalid output · " + (d.raw || "empty");
      row[3].textContent = d.tokens ?? "—";
      row[4].textContent = seconds(d.ms);
      if (key === primary)
        readout(
          d.label || "No match",
          d.label
            ? routes[d.label][1]
            : "Unexpected output · " + (d.raw || "empty"),
          seconds(d.ms),
        );
    } catch (e) {
      row[2].textContent = e.message;
      if (key === primary) readout("Unavailable", e.message);
    }
    if (key === primary) $("receiver").classList.remove("busy");
  }
  busy = false;
  controls.forEach((el) => (el.disabled = false));
  connect();
}
$("go").onclick = run;
let metrics;
function setScore() {
  if (metrics)
    $("score").textContent =
      pct(metrics[$("edition").value].accuracy) + " test accuracy ↗";
}
$("edition").onchange = () => {
  reset();
  setScore();
};
function renderCases() {
  const locale = $("locale").value,
    filter = $("filter").value;
  const rows = cases.filter(
    (r) =>
      (locale === "all" || r.locale === locale) &&
      {
        wins: r.ink !== r.gold && r.ridge_export === r.gold,
        losses: r.ink === r.gold && r.ridge_export !== r.gold,
        errors: r.ridge_export !== r.gold,
        all: true,
      }[filter],
  );
  $("count").textContent = rows.length + " requests";
  $("cases").replaceChildren();
  for (const r of rows.slice(page * 8, page * 8 + 8)) {
    const tr = node("tr", ""),
      td = node("td", ""),
      button = node("button", r.text);
    button.dir = "auto";
    button.onclick = () => {
      if (!busy) {
        tab("studio");
        choose(r.text);
        $("text").focus();
        window.scrollTo(0, 0);
      }
    };
    td.append(node("small", language(r.locale)), button);
    tr.append(td, node("td", r.gold));
    for (const key of ["ink", "gem", "release", "ridge_export"])
      tr.append(
        node("td", r[key] || "Other", r[key] === r.gold ? "good" : "bad"),
      );
    $("cases").append(tr);
  }
  $("prev").disabled = page === 0;
  $("next").disabled = (page + 1) * 8 >= rows.length;
  $("page").textContent = rows.length
    ? "Page " + (page + 1) + " of " + Math.ceil(rows.length / 8)
    : "No matches";
}
$("prev").onclick = () => {
  page--;
  renderCases();
};
$("next").onclick = () => {
  page++;
  renderCases();
};
$("locale").onchange = $("filter").onchange = () => {
  page = 0;
  renderCases();
};
async function report() {
  const response = await fetch("/report");
  if (!response.ok) {
    $("summary").textContent = "Evaluation data is unavailable.";
    return;
  }
  const r = await response.json(),
    m = r.metrics,
    c = r.ridge_comparisons.ink;
  $("score").hidden = false;
  metrics = m;
  setScore();
  $("summary").textContent =
    r.size.toLocaleString() +
    " requests across 12 languages. The Ridge model corrected " +
    c.wins +
    " original errors and introduced " +
    c.losses +
    " new ones.";
  for (const key of [
    "ink",
    "ink_full",
    "gem",
    "bias",
    "release",
    "ridge_export",
  ]) {
    const bar = node(
      "div",
      "",
      "bar" + (key === "ridge_export" ? " featured" : ""),
    );
    const track = node("div", ""),
      fill = node("i", "");
    fill.style.width = pct(m[key].accuracy);
    track.append(fill);
    bar.append(
      node("span", names[key]),
      track,
      node("b", pct(m[key].accuracy)),
    );
    $("benchmark").append(bar);
  }
  $("benchmark").append(
    node(
      "p",
      "Accuracy counts an unrestricted first answer token as correct only if it matches the reference. Live comparison checks the entire reply. Rank-one calibration uses cached states. Both Switchboard checkpoints were reloaded from disk. LoRA won validation by one request. Ridge was exported after the first test comparison.",
    ),
  );
  $("benchmark").append(
    node(
      "p",
      "Ridge vs. original short prompt: " +
        gain(c.gain) +
        " (95% paired bootstrap interval " +
        c.interval.map(gain).join(" to ") +
        "). Short prompts averaged " +
        m.ink.tokens.toFixed(0) +
        " tokens, detailed Inkling prompts " +
        m.ink_full.tokens.toFixed(0) +
        ".",
    ),
  );
  for (const loc of Object.keys(m.release.by_language).filter((s) =>
    s.includes("-"),
  )) {
    const name = language(loc),
      tr = node("tr", "");
    const option = node("option", name);
    option.value = loc;
    $("locale").append(option);
    tr.append(
      node(
        "td",
        name +
          (["sw", "tr", "ko", "pt"].includes(loc.slice(0, 2))
            ? " · held out"
            : ""),
      ),
    );
    for (const key of ["ink", "ink_full", "gem", "release", "ridge_export"])
      tr.append(node("td", pct(m[key].by_language[loc])));
    const diff = m.ridge_export.by_language[loc] - m.ink.by_language[loc];
    tr.append(
      node("td", gain(diff), diff > 0 ? "good" : diff < 0 ? "bad" : ""),
    );
    $("languages").append(tr);
  }
  cases = await (await fetch("/predictions")).json();
  $("details").hidden = false;
  renderCases();
}
connect();
report();

let training,
  filtered = [],
  position = 0;
async function loadTraining() {
  if (training) return;
  const response = await fetch("/training");
  if (!response.ok) {
    $("phrase").textContent = "Training records unavailable.";
    return;
  }
  training = await response.json();
  for (const loc of [...new Set(training.rows.map((r) => r.locale))].sort()) {
    const option = node("option", language(loc));
    option.value = loc;
    $("trainingLocale").append(option);
  }
  filterTraining();
}
const topLabel = (z) => z.indexOf(Math.max(...z));
function filterTraining() {
  const loc = $("trainingLocale").value,
    all = $("disagree").value === "all";
  filtered = training.rows.filter(
    (r) =>
      (!loc || loc === r.locale) &&
      (all || topLabel(r.gem) !== topLabel(r.ink)),
  );
  position = 0;
  showTraining();
}
function showTraining() {
  const r = filtered[position];
  $("phrase").textContent = r.text;
  $("sourceInfo").textContent = language(r.locale) + " · MASSIVE " + r.id;
  $("lessonIndex").textContent =
    position + 1 + " of " + filtered.length.toLocaleString();
  $("prior").disabled = position === 0;
  $("after").disabled = position === filtered.length - 1;
  $("distribution").replaceChildren();
  for (const key of ["gem", "ink", "ridge", "lora"]) {
    const box = node("div", "", "dist");
    box.append(node("b", names[key]));
    const weights = r[key].map((v) =>
        Math.exp((v - Math.max(...r[key])) / (key === "gem" ? 2 : 1)),
      ),
      sum = weights.reduce((a, b) => a + b);
    const order = weights
      .map((n, i) => i)
      .sort((a, b) => weights[b] - weights[a]);
    for (const i of order.slice(0, 3)) {
      const probability = weights[i] / sum;
      const line = node("div", "", "pair");
      line.append(
        node("span", training.labels[i]),
        node("span", probability < 0.001 ? "<0.1%" : pct(probability)),
      );
      const track = node("div", "", "track"),
        fill = node("i", "");
      fill.style.width = pct(probability);
      track.append(fill);
      box.append(line, track);
    }
    $("distribution").append(box);
  }
}
$("prior").onclick = () => {
  position--;
  showTraining();
};
$("after").onclick = () => {
  position++;
  showTraining();
};
$("trainingLocale").onchange = $("disagree").onchange = filterTraining;
$("try").onclick = () => {
  if (!busy && filtered[position]) {
    choose(filtered[position].text);
    tab("studio");
    $("text").focus();
  }
};
document
  .querySelector('[data-tab="transfer"]')
  .addEventListener("click", loadTraining);
