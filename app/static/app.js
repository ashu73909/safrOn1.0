"use strict";

const SESSION_KEY = "safron-session";
const LEGACY_SESSION_KEY = "luminix-session";
const legacySession = sessionStorage.getItem(LEGACY_SESSION_KEY);
if (legacySession !== null) {
  if (sessionStorage.getItem(SESSION_KEY) === null) sessionStorage.setItem(SESSION_KEY, legacySession);
  sessionStorage.removeItem(LEGACY_SESSION_KEY);
}

const state = {
  page: "overview", docs: [], diagnostics: null, device: null, experiments: { runs: [], failures: [] },
  evidenceStatus: "Loading measured results…",
  index: null, inference: null, document: null, lastOperation: null, guided: null, experimentBusy: false,
  session: sessionStorage.getItem(SESSION_KEY), chatBusy: false
};
const pages = Object.fromEntries([...document.querySelectorAll("[data-page]")].map(link => [link.dataset.page, link.textContent.trim().replace(/^\S+\s+/, "")]));
const presets = { healthy: [3800, 85, "normal"], battery: [3800, 12, "normal"], thermal: [3800, 85, "hot"],
  memory: [650, 85, "normal"], critical: [350, 6, "hot"] };
const guideSteps = [
  ["overview", "Research problem", "Full rebuilds repeat embedding work. Fixed token budgets ignore resource constraints. Test both approaches with isolated experiments."],
  ["index", "Incremental indexing", "Run the indexing demo. Inspect an orange chunk to see the new hash, then compare embedding counts and the two final retrieval rankings."],
  ["routing", "Adaptive routing", "Run the routing demo. Battery observations are simulated. The local model executes both configurations, and the trace reveals when the router restores each tier."],
  ["benchmarks", "Experimental evidence", "Review measured timings, labelled retrieval metrics, and recorded tests. Each quick run has a small sample size."],
  ["chat", "Practical application", "Ask a question about an indexed source. Inference Details exposes actual retrieval, prompt, output, and latency."]
];

async function api(path, options = {}) {
  const response = await fetch(path, options);
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error("The local service did not return a JSON response.");
  }
  if (!response.ok) {
    const message = Array.isArray(data.detail) ? data.detail.map(item => item.msg).join(" · ") : data.detail;
    throw new Error(message || "Request failed (" + response.status + ").");
  }
  return data;
}
const json = (method, data) => ({method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)});

function status(id, text, error = false) {
  $(id).textContent = text;
  $(id).classList.toggle("error", error);
}
function showPage() {
  const key = location.hash.slice(1);
  state.page = Object.hasOwn(pages, key) ? key : "overview";
  document.querySelectorAll("[data-view]").forEach(view => { view.hidden = view.dataset.view !== state.page; });
  document.querySelectorAll("[data-page]").forEach(link => {
    if (link.dataset.page === state.page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  $("breadcrumb").textContent = pages[state.page];
  updateGuide();
  window.scrollTo(0, 0);
}
function showOverview() {
  const {diagnostics: d, device, experiments} = state;
  $("overview-metrics").innerHTML = metrics([
    ["Indexed documents", num(d?.storage.documents), num(d?.storage.chunks) + " chunk occurrences"],
    ["Dense index", num(d?.storage.vectors), d?.embedding.identity?.name || "Embedding model"],
    ["Active route", device?.decision.tier || "Checking", device?.decision.context ? num(device.decision.context) + " context tokens" : "Live policy"],
    ["Available RAM", formatRam(device?.ram_available_mb), device?.origin || "Telemetry"]
  ]);
  const index = experiments.runs.find(run => run.track === "index");
  const inference = experiments.runs.find(run => run.track === "inference");
  if (index) {
    const run = index.runs[0];
    $("overview-index").innerHTML = '<p><strong class="green">' + pct(run.embedding_work_avoided_percent) +
      ' fewer embedding inputs</strong> · ' + num(run.incremental.embedded_chunks) + ' incremental / ' +
      num(run.full.embedded_chunks) + ' full rebuild</p>' +
      chunks(run.incremental.changes.slice(0, 24), "overview") +
      '<p>Measured · ' + ms(run.incremental.total_ms) + ' incremental / ' + ms(run.full.total_ms) +
      ' rebuild · ' + (run.ranking_equivalent ? "Matching hybrid ranks" : "Ranking difference") + '</p>';
  } else {
    $("overview-index").textContent = state.evidenceStatus === "ready" ?
      "No measured indexing results yet. Run the lab demo." : state.evidenceStatus;
  }
  if (inference) {
    const run = inference.runs[0];
    $("overview-inference").innerHTML = '<p><strong class="violet">Fixed ' + h(run.fixed.routing.tier) + ' → Adaptive ' +
      h(run.adaptive.routing.tier) + '</strong> · ' + num(run.fixed.prompt_tokens) + ' → ' + num(run.adaptive.prompt_tokens) +
      ' prompt tokens</p>' + bars([["Fixed Green", run.fixed.end_to_end_ms], ["Adaptive", run.adaptive.end_to_end_ms]], ms) +
      '<p>Measured CPU inference · simulated resource inputs</p>';
  } else {
    $("overview-inference").textContent = state.evidenceStatus === "ready" ?
      "No measured inference results yet. Run the lab demo." : state.evidenceStatus;
  }
  if (device) {
    $("overview-inference").insertAdjacentHTML("beforeend", '<p>Live ' + h(device.decision.tier) + ' · ' +
      num(device.decision.context) + ' context / ' + num(device.decision.top_k) + ' chunks / ' +
      num(device.decision.max_tokens) + ' output · Battery ' +
      (device.battery_percent == null ? "unavailable" : pct(device.battery_percent)) + '</p>');
  }
  $("overview-evidence").textContent = (state.evidenceStatus === "ready" ?
    experiments.runs.length + " recent measured records" : state.evidenceStatus) + " · " +
    (d?.tests ? d.tests.passed + " recorded tests passed" : "No test report recorded") +
    ". The paper’s analytical illustrations are separate from these runs.";
}
async function refreshDevice() {
  try {
    state.device = await api("/device-state");
    $("connection").innerHTML = '<i class="status-dot up"></i> Local service online';
  } catch {
    state.device = null;
    $("connection").innerHTML = '<i class="status-dot"></i> Local service unavailable';
  }
  const live = $("routing-live");
  if (!live.querySelector("details[open]")) live.innerHTML = liveDevice(state.device);
  showOverview();
}
async function refreshDiagnostics() {
  const d = await api("/research/diagnostics");
  state.diagnostics = d;
  $("side-model").innerHTML = '<i class="status-dot ' + (d.chat.loaded ? 'up' : '') + '"></i> ' +
    h(d.chat.identity?.name || "Chat model unavailable");
  $("side-embedding").textContent = d.embedding.identity?.name || "Embedding model unavailable";
  $("system-details").innerHTML = '<div class="grid split"><article class="card"><h2>Local GGUF models</h2>' +
    info([["Chat", d.chat.identity?.name || "Unavailable"], ["Embedding", d.embedding.identity?.name || "Unavailable"],
      ["Physical context", num(d.runtime.physical_context) + " tokens"], ["Inference threads", d.runtime.threads],
      ["Environment", d.runtime.platform]]) + raw("Chat metadata", d.chat) + raw("Embedding metadata", d.embedding) +
    '</article><article class="card"><h2>Index and storage</h2>' +
    info([["Database", d.storage.path], ["Corpus version", d.storage.corpus_version], ["Documents", d.storage.documents],
      ["Chunk references", d.storage.chunks], ["Unique hashes", d.storage.content], ["BM25 postings", d.storage.postings],
      ["Dense vectors", d.storage.vectors]]) + '<p>Battery and thermal data can be unavailable in Docker Desktop.</p></article></div>';
  $("test-evidence").innerHTML = '<article class="card"><h2>Recorded automated tests</h2>' +
    (d.tests ? info([["Run date", d.tests.timestamp], ["Passed", d.tests.passed], ["Failed", d.tests.failed],
      ["Skipped", d.tests.skipped], ["Command", d.tests.command], ["Scope", d.tests.scope]]) + raw("Test report", d.tests) :
      '<p>No recorded test report is bundled with this build.</p>') + '</article>';
  showOverview();
}
async function refreshExperiments() {
  state.experiments = await api("/research/experiments");
  state.evidenceStatus = "ready";
  const recordedIndex = state.experiments.runs.find(item => item.track === "index" && item.size === 20 && item.mutation === "modify");
  const recordedInference = state.experiments.runs.find(item => item.track === "inference" && item.profile === "battery");
  if (!state.index && recordedIndex) {
    state.index = recordedIndex;
    showIndex();
  }
  if (!state.inference && recordedInference) showInference(recordedInference);
  $("bench-results").innerHTML = benchmarkReport(state.experiments);
  showOverview();
}
async function refreshDocs(prefer) {
  const { documents } = await api("/documents");
  state.docs = documents;
  const select = $("document-select");
  const chat = $("chat-document");
  const active = prefer || select.value;
  const chatActive = chat.value;
  const options = documents.map(doc => '<option value="' + h(doc.doc_id) + '">' + h(doc.filename) + '</option>').join("");
  select.innerHTML = '<option value="">Choose a document</option>' + options;
  chat.innerHTML = '<option value="">All documents</option>' + options;
  if (documents.some(doc => doc.doc_id === active)) select.value = active;
  if (documents.some(doc => doc.doc_id === chatActive)) chat.value = chatActive;
  await inspectDoc();
}
async function inspectDoc() {
  const id = $("document-select").value;
  state.document = null;
  $("doc-tools").hidden = true;
  $("rename-form").hidden = true;
  $("edit-form").hidden = true;
  $("doc-inspect").innerHTML = "";
  if (!id) return;
  const data = await api("/documents/" + encodeURIComponent(id));
  if (id !== $("document-select").value) return;
  state.document = data;
  $("doc-tools").hidden = false;
  $("edit-form").hidden = data.text == null;
  if (data.text != null) $("edit-text").value = data.text;
  $("doc-inspect").innerHTML = '<h3>Committed chunks · ' + num(data.chunks.length) + '</h3>' +
    chunks(data.chunks, "doc") + '<div id="chunk-doc-detail" class="chunk-detail"></div>';
}
async function refreshOperationHistory() {
  const operations = await api("/research/operations");
  $("operation-history").innerHTML = operations.length ? operations.map(op => {
    const text = op.error || (op.embedding_invocations == null ? "" : op.embedding_invocations + " embedding calls");
    return '<details><summary>' + h(op.action || op.filename || "Update") + ' · ' + h(op.status) +
      ' · ' + h(date(op.timestamp)) + '</summary><p>' + h(text) + '</p>' + raw("Operation telemetry", op) + '</details>';
  }).join("") : "<p>No operations recorded.</p>";
}
async function documentOperation(fn, statusId = "document-status") {
  status(statusId, "Processing document…");
  try {
    const result = await fn();
    if (result.metrics) {
      state.lastOperation = result.metrics;
      showIndex();
    }
    status(statusId, (result.filename || "Document") + " · " + result.status.replaceAll("_", " "));
    await Promise.all([refreshDocs(result.doc_id), refreshOperationHistory(), refreshDiagnostics()]);
    if (statusId === "chat-status" && result.doc_id) $("chat-document").value = result.doc_id;
  } catch (error) {
    status(statusId, error.message, true);
  }
}
function showIndex() {
  $("index-results").innerHTML = state.index ? indexResult(state.index) : '<div class="card empty">Run the isolated demo to compare indexed snapshots.</div>';
  const op = state.lastOperation;
  if (op) {
    $("index-results").insertAdjacentHTML("beforeend", '<article class="card"><h2>Latest document update · ' + h(op.filename) +
      '</h2>' + info([["Embeddings reused", op.embeddings_reused], ["Embeddings computed", op.embedded_chunks],
        ["Corpus version", op.corpus_version], ["Wall time", ms(op.total_ms)]]) + chunks(op.changes, "operation") +
      '<div id="chunk-operation-detail" class="chunk-detail"></div>' + raw("Operation details", op) + '</article>');
  }
}
function showInference(result) {
  state.inference = result;
  $("routing-results").innerHTML = inferenceResult(result);
  $("simulation-trace").innerHTML = timeline(result.trace);
}
function setPreset(name) {
  const [ram, battery, thermal] = presets[name];
  $("profile").value = name;
  $("ram").value = ram;
  $("battery").value = battery;
  $("thermal").value = thermal;
  $("charging").checked = false;
}
function simState() {
  return {ram: $("ram").valueAsNumber, battery: $("battery").valueAsNumber, thermal: $("thermal").value, charging: $("charging").checked};
}
function updateGuide() {
  const panel = $("guide");
  panel.hidden = state.guided == null;
  if (panel.hidden) return;
  const [, title, detail] = guideSteps[state.guided];
  panel.innerHTML = '<div><strong>Research Demo · ' + (state.guided + 1) + ' / ' + guideSteps.length + ' · ' + h(title) +
    '</strong><p>' + h(detail) + '</p></div><div class="button-row"><button class="secondary" data-action="guide-reset">Restart</button>' +
    '<button class="primary" data-action="guide-next">' + (state.guided + 1 === guideSteps.length ? "Finish" : "Next step →") +
    '</button><button class="secondary" data-action="guide-close" aria-label="Close guide">×</button></div>';
}
function guideTo(step) {
  state.guided = step;
  if (step != null) location.hash = guideSteps[step][0];
  updateGuide();
}
async function experiment(id, callback) {
  if (state.experimentBusy) {
    status(id, "An experiment is already running.");
    return;
  }
  state.experimentBusy = true;
  const buttons = [...document.querySelectorAll('[data-action$="-demo"],[data-action$="-matrix"],#simulation-form button,#custom-index button,#custom-inference button')];
  buttons.forEach(button => { button.disabled = true; });
  try {
    await callback();
    await refreshExperiments();
  } catch (error) {
    status(id, error.message, true);
  } finally {
    state.experimentBusy = false;
    buttons.forEach(button => { button.disabled = false; });
  }
}
async function singleIndex() {
  await experiment("index-status", async () => {
    status("index-status", "Embedding the baseline and measuring both update strategies…");
    state.index = await api("/research/index", json("POST", {}));
    showIndex();
    status("index-status", "Measured comparison saved to Research Benchmarks.");
  });
}
async function singleInference(payload = {}) {
  await experiment("routing-status", async () => {
    status("routing-status", "Running both local inference configurations…");
    showInference(await api("/research/inference", json("POST", payload)));
    status("routing-status", "Measured comparison saved to Research Benchmarks.");
  });
}
async function matrix(track) {
  await experiment("bench-status", async () => {
    const values = track === "index" ? [0.01, 0.05, 0.20] : ["healthy", "battery", "thermal", "memory"];
    for (let i = 0; i < values.length; i++) {
      status("bench-status", "Measuring " + (i + 1) + " of " + values.length + " conditions…");
      const body = track === "index" ? {size: 100, fraction: values[i]} : {profile: values[i]};
      await api("/research/" + track, json("POST", body));
      await refreshExperiments();
    }
    status("bench-status", "Sweep complete. Records saved.");
  });
}
for (const track of ["index", "inference"]) {
  $("custom-" + track).addEventListener("submit", event => {
    event.preventDefault();
    const payload = Object.fromEntries(new FormData(event.target));
    ["size", "fraction", "repetitions", "seed", "warmup"].forEach(key => {
      if (Object.hasOwn(payload, key)) payload[key] = Number(payload[key]);
    });
    if (track === "index") payload.fraction /= 100;
    experiment("bench-status", async () => {
      status("bench-status", "Running the selected experiment…");
      await api("/research/" + track, json("POST", payload));
      status("bench-status", "Measured comparison saved.");
    });
  });
}
function download(name, type, content) {
  const url = URL.createObjectURL(new Blob([content], {type}));
  const link = document.createElement("a");
  link.download = name;
  link.href = url;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function csv() {
  const rows = [["track","conditions","repetition","fixed_or_full_ms","adaptive_or_incremental_ms","full_or_fixed_tokens_or_embeddings","adaptive_or_incremental_tokens_or_embeddings"]];
  for (const experiment of state.experiments.runs) {
    experiment.runs.forEach((run, position) => {
      if (experiment.track === "index") {
        rows.push(["index", run.actual_changed_fraction, position + 1, run.full.total_ms, run.incremental.total_ms,
          run.full.embedded_chunks, run.incremental.embedded_chunks]);
      } else {
        rows.push(["inference", experiment.profile, position + 1, run.fixed.end_to_end_ms, run.adaptive.end_to_end_ms,
          run.fixed.prompt_tokens, run.adaptive.prompt_tokens]);
      }
    });
  }
  return rows.map(row => row.join(",")).join("\r\n");
}
function message(role, content, response) {
  const messaging = $("messages");
  if (messaging.querySelector(":scope > .muted")) messaging.innerHTML = "";
  const node = document.createElement("article");
  node.className = "message " + role;
  node.innerHTML = "<p>" + h(content || "No answer was generated.") + "</p>";
  if (response) {
    const sources = response.sources.length ? '<ol class="sources">' + response.sources.map(item =>
      '<li><strong>' + h(item.filename) + '</strong>' + (item.page ? " · p. " + h(item.page) : "") + " · " +
      h(item.retrievers.join(" + ") || "BM25") + '<br>' + h(item.snippet) + '</li>').join("") + '</ol>' : "";
    node.insertAdjacentHTML("beforeend", '<details><summary>Inference Details · ' + h(response.routing.tier) + '</summary>' +
      info([["Routing reason", response.routing.reasons.join(" · ")], ["Prompt tokens", response.prompt_tokens],
        ["Retrieved / used", response.retrieved_chunks + " / " + response.evidence_chunks],
        ["Output tokens", response.completion_tokens], ["TTFT", ms(response.ttft_ms)],
        ["Wall time", ms(response.end_to_end_ms)], ["Early stop", response.termination_reason]]) + sources + '</details>');
  }
  messaging.append(node);
  messaging.scrollTop = messaging.scrollHeight;
}
async function reloadSession() {
  if (!state.session) return;
  try {
    const session = await api("/sessions/" + encodeURIComponent(state.session));
    session.turns.forEach(turn => message(turn.role, turn.content));
  } catch {
    state.session = null;
    sessionStorage.removeItem(SESSION_KEY);
  }
}
$("chat-form").addEventListener("submit", async event => {
  event.preventDefault();
  if (state.chatBusy) return;
  const prompt = $("chat-prompt").value.trim();
  if (!prompt) return;
  state.chatBusy = true;
  event.submitter.disabled = true;
  message("user", prompt);
  $("chat-prompt").value = "";
  status("chat-status", "Generating locally…");
  try {
    const mode = $("chat-mode").value;
    const response = await api("/chat", json("POST", {prompt, session_id: state.session,
      use_retrieval: mode !== "off", retrieval_mode: mode === "off" ? "hybrid" : mode,
      document_id: $("chat-document").value || null}));
    state.session = response.session_id;
    sessionStorage.setItem(SESSION_KEY, state.session);
    message("assistant", response.response, response);
    status("chat-status", "");
  } catch (error) {
    status("chat-status", error.message, true);
    $("chat-prompt").value = prompt;
  } finally {
    state.chatBusy = false;
    event.submitter.disabled = false;
    $("chat-prompt").focus();
  }
});
$("simulation-form").addEventListener("submit", async event => {
  event.preventDefault();
  const input = simState();
  if (event.submitter.value === "measure") {
    const prompt = $("research-prompt").value.trim();
    await singleInference({state: input, ...(prompt ? {prompt} : {})});
  } else {
    try {
      const result = await api("/research/route", json("POST", input));
      $("simulation-trace").innerHTML = timeline(result);
      status("routing-status", "Simulated selection · " + result.decision.tier + " · " + result.decision.reasons.join(" · "));
    } catch (error) {
      status("routing-status", error.message, true);
    }
  }
});
$("profile").addEventListener("change", event => setPreset(event.target.value));
$("document-select").addEventListener("change", () => inspectDoc().catch(error => status("document-status", error.message, true)));
for (const id of ["upload", "replace-file", "chat-upload"]) {
  $(id).addEventListener("change", event => {
    const file = event.target.files[0];
    if (!file) return;
    const body = new FormData();
    body.append("file", file);
    const doc = $("document-select").value;
    if (id === "replace-file" && !doc) return;
    const replacement = id === "replace-file";
    documentOperation(() => api(replacement ? "/documents/" + encodeURIComponent(doc) + "/file" : "/ingest",
      {method: replacement ? "PUT" : "POST", body}), id === "chat-upload" ? "chat-status" : "document-status");
    event.target.value = "";
  });
}
$("rename-form").addEventListener("submit", event => {
  event.preventDefault();
  documentOperation(() => api("/documents/" + encodeURIComponent($("document-select").value),
    json("PATCH", {filename: $("rename-name").value.trim()})));
});
$("edit-form").addEventListener("submit", event => {
  event.preventDefault();
  documentOperation(() => api("/documents/" + encodeURIComponent($("document-select").value) + "/text",
    json("PUT", {text: $("edit-text").value})));
});
document.addEventListener("click", async event => {
  const chunk = event.target.closest("[data-chunk]");
  if (chunk) {
    const group = chunk.dataset.group;
    const position = Number(chunk.dataset.chunk);
    const source = group === "doc" ? state.document : group === "operation" ? state.lastOperation : state.index.runs[0].incremental;
    const item = (source.chunks || source.changes).find(row => (row.position ?? row.chunk_index) === position);
    $("chunk-" + group + "-detail").innerHTML = chunkDetail(item, source.filename || source.document.filename);
    document.querySelectorAll('[data-group="' + group + '"]').forEach(el => el.setAttribute("aria-pressed", el === chunk));
    return;
  }
  const action = event.target.closest("[data-action]")?.dataset.action;
  switch (action) {
    case "start-guide":
    case "guide-reset": guideTo(0); break;
    case "guide-next": guideTo(state.guided + 1 < guideSteps.length ? state.guided + 1 : null); break;
    case "guide-close": guideTo(null); break;
    case "index-demo": await singleIndex(); break;
    case "routing-demo": setPreset("battery"); await singleInference(); break;
    case "index-matrix": await matrix("index"); break;
    case "routing-matrix": await matrix("inference"); break;
    case "export-json": download("safrOn1.0-experiments.json", "application/json", JSON.stringify(state.experiments, null, 2)); break;
    case "export-csv": download("safrOn1.0-experiments.csv", "text/csv", csv()); break;
    case "reset-simulation":
      setPreset("battery");
      $("research-prompt").value = "";
      $("simulation-trace").innerHTML = "";
      $("routing-results").innerHTML = "";
      status("routing-status", "");
      break;
    case "rename":
      $("rename-form").hidden = !$("rename-form").hidden;
      $("rename-name").value = state.document.document.filename;
      if (!$("rename-form").hidden) $("rename-name").focus();
      break;
    case "delete":
      if (window.confirm("Delete the selected document from the index? Shared chunks referenced by other sources will remain.")) {
        await documentOperation(() => api("/documents/" + encodeURIComponent($("document-select").value), {method: "DELETE"}));
      }
      break;
    case "new-chat":
      if (state.chatBusy) break;
      state.session = null;
      sessionStorage.removeItem(SESSION_KEY);
      $("messages").innerHTML = '<p class="muted">Start a new local conversation.</p>';
      $("chat-prompt").focus();
      break;
    case "refresh":
      try { await Promise.all([refreshDiagnostics(), refreshDevice()]); }
      catch (error) { $("system-details").textContent = error.message; }
      break;
  }
});
window.addEventListener("hashchange", showPage);
document.addEventListener("toggle", event => {
  const panel = event.target;
  if (!panel.open || !panel.dataset.record) return;
  const entry = state.experiments.runs.find(item => String(item.id) === panel.dataset.record);
  if (entry) panel.querySelector("pre").textContent = JSON.stringify(entry, null, 2);
}, true);
showPage();
const loadErrors = [
  [refreshDocs(), "document-status"], [refreshOperationHistory(), "document-status"]
];
loadErrors.forEach(([promise, id]) => promise.catch(error => status(id, error.message, true)));
refreshExperiments().catch(error => {
  state.evidenceStatus = "Measured results unavailable";
  showOverview();
  status("bench-status", error.message, true);
});
refreshDiagnostics().catch(error => { $("system-details").textContent = error.message; });
refreshDevice();
reloadSession();
setInterval(refreshDevice, 10000);
