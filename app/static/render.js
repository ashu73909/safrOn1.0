"use strict";

const $ = id => document.getElementById(id);
const h = value => String(value ?? "—").replace(/[&<>"']/g, char => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
})[char]);
const num = (value, decimals = 0) => value == null || !Number.isFinite(value) ? "—" :
  value.toLocaleString(undefined, { maximumFractionDigits: decimals, minimumFractionDigits: decimals });
const ms = value => value == null ? "—" : value >= 1000 ? num(value / 1000, 2) + " s" : num(value, 1) + " ms";
const pct = value => value == null ? "—" : num(value, 1) + "%";
const date = time => time ? new Date(time * 1000).toLocaleString() : "—";
const formatRam = value => value == null ? "Unavailable" : num(value / 1024, 2) + " GiB";

function info(rows) {
  return '<dl class="info">' + rows.map(([key, value]) => '<dt>' + h(key) + '</dt><dd>' + h(value) + '</dd>').join("") + "</dl>";
}
function table(head, rows) {
  return '<div class="table-scroll"><table><thead><tr>' + head.map(value => "<th scope=\"col\">" + h(value) + "</th>").join("") +
    '</tr></thead><tbody>' + rows.map(row => '<tr>' + row.map(value => "<td>" + h(value) + "</td>").join("") + "</tr>").join("") +
    "</tbody></table></div>";
}
function bars(rows, format) {
  const max = Math.max(1, ...rows.map(row => row[1] ?? 0));
  return '<div class="bars">' + rows.map(([label, value]) =>
    '<div class="bar-line"><span>' + h(label) + '</span><div class="bar-track" aria-hidden="true"><span style="width:' +
    Math.max(0, value ?? 0) * 100 / max + '%"></span></div><strong>' + h(format(value)) + '</strong></div>'
  ).join("") + '</div>';
}
function metrics(rows) {
  return rows.map(([name, value, description]) =>
    '<div class="metric"><dt>' + h(name) + '</dt><dd>' + h(value) + '</dd><small>' + h(description) + '</small></div>'
  ).join("");
}
function raw(label, object) {
  return '<details><summary>' + h(label) + '</summary><pre>' + h(JSON.stringify(object, null, 2)) + "</pre></details>";
}
function tierGrid(tiers, current) {
  return '<div class="tiers">' + tiers.map(tier =>
    '<div class="tier' + (tier.name === current ? ' active' : '') + '"><strong>' + h(tier.name) +
    '</strong><br>' + num(tier.context) + ' / ' + num(tier.top_k) + ' / ' + num(tier.max_tokens) + '</div>'
  ).join("") + '</div>';
}
function chunks(changes, group, phase = "after") {
  return '<div class="chunks ' + (group === "overview" ? "inline-chunks" : "") + '">' + changes
    .filter(item => group === "doc" || item[phase] || (phase === "after" && item.status === "removed"))
    .map(item => {
      const index = item.position ?? item.chunk_index;
      const status = item.status ?? "unclassified";
      const label = "Chunk " + (index + 1) + " · " + status;
      if (group === "overview") {
        return '<span class="chunk ' + h(status) + '" title="' + h(label) + '" aria-label="' + h(label) + '">' + (index + 1) + '</span>';
      }
      return '<button class="chunk ' + h(status) + '" data-chunk="' + index + '" data-group="' + group +
        '" aria-label="' + h(label) + '" title="' + h(label) + '" aria-pressed="false">' + (index + 1) + '</button>';
    }).join("") + "</div>";
}
function chunkDetail(item, filename) {
  if (!item) return "";
  if (item.hash) {
    return info([["Source", filename], ["Page", item.page], ["Content identity · SHA-256", item.hash],
      ["Occurrence ID", item.chunk_id], ["Chunking configuration", item.chunk_config]]) +
      '<pre>' + h(item.text) + '</pre>';
  }
  return info([["Source", filename], ["Change", item.status], ["Embedding", item.embedding],
    ["Previous SHA-256", item.before], ["Current SHA-256", item.after],
    ["Previous page", item.before_page], ["Current page", item.after_page]]) +
    (item.before_text ? '<details><summary>Previous content</summary><pre>' + h(item.before_text) + '</pre></details>' : "") +
    (item.after_text ? '<details open><summary>Current content</summary><pre>' + h(item.after_text) + '</pre></details>' : "");
}
function indexResult(result) {
  const run = result.runs[0];
  const {full, incremental: inc} = run;
  return '<div class="grid split"><article class="card"><div class="card-heading"><h2>Full rebuild vs incremental update</h2>' +
    '<span class="tag green">Measured</span></div><dl class="metrics">' + metrics([
      ["Corpus chunks", num(inc.corpus_chunks_after), "Unique content"],
      ["Changed positions", num(inc.modified + inc.added + inc.removed), pct(run.actual_changed_fraction * 100)],
      ["Embeddings reused", num(inc.embeddings_reused), "Incoming chunks"],
      ["Embeddings computed", num(inc.embedded_chunks), "Incremental"]
    ]) + '</dl>' + bars([["Full rebuild", full.total_ms], ["Incremental update", inc.total_ms]], ms) +
    info([["Embedding work avoided", pct(run.embedding_work_avoided_percent)], ["Measured speedup", num(run.speedup, 2) + "×"],
      ["Hybrid ranking agreement", run.ranking_equivalent ? result.query_count + " / " + result.query_count + " queries" : "Rankings differ"],
      ["BM25 / vector mutations", (inc.lexical_inserts + inc.lexical_deletes) + " / " + (inc.vector_inserts + inc.vector_deletes)],
      ["Embedding calls / inputs", inc.embedding_invocations + " / " + inc.embedded_chunks]]) +
    '<p>' + h(result.method) + '</p></article><article class="card"><h2>Chunk-level changes</h2>' +
    '<p>Select a chunk to inspect its content and embedding status.</p><h3>Before</h3>' +
    chunks(inc.changes, "demo", "before") + '<h3>After</h3>' + chunks(inc.changes, "demo") +
    '<p><span class="green">■ Unchanged</span> · <span class="amber">■ Modified</span> · <span class="cyan">■ Added</span> · <span class="red">■ Removed</span></p>' +
    '<div id="chunk-demo-detail" class="chunk-detail"></div></article></div>';
}
function inferenceResult(result) {
  const { fixed, adaptive } = result.runs[0];
  const rows = [
    ["Tier", fixed.routing.tier, adaptive.routing.tier],
    ["Context budget", num(fixed.context_budget), num(adaptive.context_budget)],
    ["Prompt tokens", num(fixed.prompt_tokens), num(adaptive.prompt_tokens)],
    ["Retrieved / used", fixed.retrieved_chunks + " / " + fixed.evidence_chunks, adaptive.retrieved_chunks + " / " + adaptive.evidence_chunks],
    ["Output cap / generated", fixed.effective_output_limit + " / " + fixed.completion_tokens, adaptive.effective_output_limit + " / " + adaptive.completion_tokens],
    ["Time to first token", ms(fixed.ttft_ms), ms(adaptive.ttft_ms)],
    ["Decode tokens/s", num(fixed.decode_tokens_per_second, 1), num(adaptive.decode_tokens_per_second, 1)],
    ["End to end", ms(fixed.end_to_end_ms), ms(adaptive.end_to_end_ms)],
    ["Sampled process peak RSS", num(fixed.peak_rss_mib, 1) + " MiB", num(adaptive.peak_rss_mib, 1) + " MiB"],
    ["Exact match", fixed.exact_match ?? "No reference", adaptive.exact_match ?? "No reference"],
    ["Answer token F1", num(fixed.answer_token_f1, 3), num(adaptive.answer_token_f1, 3)],
    ["Answer", fixed.response || "No answer", adaptive.response || "No answer"],
    ["Early stop", fixed.termination_reason, adaptive.termination_reason]
  ];
  return '<article class="card"><div class="card-heading"><h2>Fixed vs adaptive inference</h2><span class="tag amber">Measured · simulated resources</span></div>' +
    '<p>' + h(result.question) + '</p>' + bars([["Fixed Green", fixed.end_to_end_ms], ["Adaptive " + adaptive.routing.tier, adaptive.end_to_end_ms]], ms) +
    table(["Metric", "Fixed Green", "Adaptive"], rows) + '<p class="muted">' + h(result.limit) + '</p></article>';
}
function timeline(result) {
  return '<article class="card"><div class="card-heading"><h2>Routing transitions</h2><span class="tag amber">Accelerated simulation</span></div><p>Hysteretic policy changed tier ' +
    num(result.hysteretic_transitions) + ' times. Threshold-only policy changed tier ' + num(result.threshold_only_transitions) +
    ' times over the same input trace.</p>' + table(["Time", "Observation", "Hysteretic", "Threshold only", "Recovery samples", "Reason"],
    result.timeline.map(row => [row.seconds + " s", row.label, row.decision.tier, row.threshold_only,
      row.decision.recovery_samples, row.decision.reasons.join(" · ")])) + '</article>';
}
function liveDevice(device) {
  if (!device) return '<p>Live telemetry unavailable.</p>';
  const {decision} = device;
  return info([["Memory available", formatRam(device.ram_available_mb) + " / " + formatRam(device.ram_total_mb)],
    ["Memory pressure", pct(device.memory_pressure * 100)], ["CPU utilization", pct(device.cpu_percent)],
    ["Battery", device.battery_percent == null ? "Unavailable" : pct(device.battery_percent)],
    ["Charging", device.battery_charging == null ? "Unavailable" : device.battery_charging ? "Yes" : "No"],
    ["Thermal state", device.thermal_state === "unknown" ? "Unavailable" : device.thermal_state],
    ["Origin", device.origin], ["Last reading", date(device.sampled_at)]]) +
    '<h3>Context tokens / retrieved chunks / output tokens</h3>' + tierGrid(device.tiers, decision.tier) +
    '<p>' + h(decision.reasons.join(" · ")) + '</p><p>Recovery ' + num(decision.recovery_samples) + ' / ' +
      num(device.recovery.samples) + ' safe samples every ' + num(device.recovery.seconds) + ' s. Margins ' +
      num(device.recovery.ram_margin_mib) + ' MiB RAM and ' + num(device.recovery.battery_margin_points) + ' battery points.</p>' +
    (device.transitions.length ? '<details><summary>Live transition history</summary>' +
      table(["Time", "From", "To", "Reason"], device.transitions.slice(-8).reverse().map(item =>
        [date(item.timestamp), item.from, item.to, item.reasons.join(" · ")])) + '</details>' : '') +
    raw("Recent resource observations", device.observations.slice(-8));
}
function benchmarkReport(experiments) {
  const indexRuns = experiments.runs.filter(run => run.track === "index");
  const inferenceRuns = experiments.runs.filter(run => run.track === "inference");
  const indexSummary = indexRuns.map(result => {
    const run = result.runs[0];
    return [date(result.timestamp), num(result.size), pct(run.actual_changed_fraction * 100), ms(run.full.total_ms),
      ms(run.incremental.total_ms), run.full.embedded_chunks + " → " + run.incremental.embedded_chunks,
      num(run.speedup, 2) + "×", run.ranking_equivalent ? "Equal" : "Differ"];
  });
  const inferenceSummary = inferenceRuns.map(result => {
    const run = result.runs[0];
    return [date(result.timestamp), result.profile, run.adaptive.routing.tier, ms(run.fixed.end_to_end_ms),
      ms(run.adaptive.end_to_end_ms), ms(run.fixed.ttft_ms) + " / " + ms(run.adaptive.ttft_ms),
      run.fixed.prompt_tokens + " → " + run.adaptive.prompt_tokens, run.fixed.completion_tokens + " → " + run.adaptive.completion_tokens];
  });
  let output = '<article class="card"><h2>Measured index maintenance</h2>';
  if (indexSummary.length) {
    const latest = indexRuns[0].runs[0];
    output += table(["Run", "Corpus", "Change", "Full latency", "Incremental latency", "Embeddings", "Speedup", "Hybrid ranks"], indexSummary) +
      '<h3>Retrieval quality on the latest labelled corpus</h3>' +
      table(["Mode", "Recall@10", "MRR@10", "nDCG@10", "Mean search latency"], Object.entries(latest.retrieval_metrics).map(([name, item]) =>
        [name, num(item.recall_at_10, 3), num(item.mrr_at_10, 3), num(item.ndcg_at_10, 3), ms(item.query_ms)])) +
      bars(indexRuns.slice(0, 8).map(item => [pct(item.runs[0].actual_changed_fraction * 100) + " changed", item.runs[0].speedup]), v => num(v, 2) + "×");
  } else {
    output += '<p>No measured indexing evidence yet.</p>';
  }
  output += '</article><article class="card"><h2>Measured inference with simulated resource inputs</h2>';
  output += inferenceSummary.length ? table(["Run", "Profile", "Adaptive tier", "Fixed", "Adaptive", "TTFT fixed / adaptive", "Prompt tokens", "Output tokens"], inferenceSummary) : '<p>No measured inference evidence yet.</p>';
  output += '<p>Each row shows the first recorded pair or comparison. Open the raw record for repetitions and methods.</p></article>';
  output += '<article class="card"><h2>Raw experiment records</h2>' +
    (experiments.runs.length ? experiments.runs.map(item => '<details data-record="' + h(item.id) + '"><summary>' +
      h(item.track + " · " + date(item.timestamp)) + '</summary><pre></pre></details>').join("") : '<p>No recorded runs.</p>') +
    (experiments.failures.length ? raw("Recorded experiment errors", experiments.failures) : '') + '</article>';
  return output;
}
