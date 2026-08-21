const $ = (id) => document.getElementById(id);
const state = {
  prompt: "", prediction: null, attention: null, ablation: null, headScan: null,
  generation: null, layerMap: null, neuron: null, neuronScan: null,
  comparison: null, causalTrace: null, analysisReport: null, modelStatus: null,
};
const HISTORY_KEY = "transformer-scope-history-v1";

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
function percent(value, digits = 2) { return `${(value * 100).toFixed(digits)}%`; }
function signed(value, digits = 4) { return `${value >= 0 ? "+" : ""}${value.toFixed(digits)}`; }
function tokenText(token) { return token === " " ? "[space]" : token.replaceAll(" ", "·"); }

function showError(message) {
  const toast = $("toast");
  toast.textContent = message;
  toast.classList.add("show");
  clearTimeout(showError.timer);
  showError.timer = setTimeout(() => toast.classList.remove("show"), 5000);
}

async function request(path, payload) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 180000);
  try {
    const response = await fetch(path, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload), signal: controller.signal,
    });
    const data = await response.json();
    if (!response.ok || !data.ok) throw new Error(data.error || `Request failed: ${response.status}`);
    return data.result;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("Analysis timed out after three minutes.");
    throw error;
  } finally { clearTimeout(timer); }
}

function setBusy(button, busy, label) {
  button.disabled = busy;
  button.classList.toggle("loading", busy);
  if (label) button.textContent = busy ? "Working…" : label;
}

function currentPrompt() { return $("prompt").value; }
function syncTarget(token) {
  ["targetToken", "scanTarget", "mapTarget", "neuronTarget", "comparisonTarget", "traceTarget", "reportTarget"]
    .forEach((id) => { $(id).value = token; });
}

function renderTokens(tokens) {
  const strip = $("tokenStrip"); clear(strip);
  tokens.forEach((token, index) => strip.appendChild(element("i", "", `${index} ${JSON.stringify(token)}`)));
}

function renderPredictionBars(container, predictions, onSelect = null) {
  clear(container);
  const maximum = Math.max(...predictions.map((item) => item.probability), 1e-9);
  predictions.forEach((prediction) => {
    const row = element("div", "bar-row");
    const track = element("div", "track");
    const fill = element("div", "fill"); fill.style.width = `${prediction.probability / maximum * 100}%`;
    track.appendChild(fill);
    row.append(element("div", "bar-label", JSON.stringify(prediction.token)), track,
      element("div", "bar-value", percent(prediction.probability)));
    if (onSelect) {
      row.classList.add("selectable-row");
      row.title = `Use ${JSON.stringify(prediction.token)} as the target token`;
      row.addEventListener("click", () => onSelect(prediction.token));
    }
    container.appendChild(row);
  });
}

function renderLayers(layers) {
  const container = $("layers"); clear(container);
  layers.forEach((layer) => {
    const prediction = layer.predictions[0];
    const row = element("div", "layer-row");
    const meter = element("div", "layer-meter");
    const fill = element("div"); fill.style.width = `${Math.min(prediction.probability * 100, 100)}%`;
    meter.appendChild(fill);
    row.append(element("span", "layer-id", `L${String(layer.layer).padStart(2, "0")}`),
      element("span", "layer-token", JSON.stringify(prediction.token)),
      element("span", "layer-prob", percent(prediction.probability, 1)), meter);
    container.appendChild(row);
  });
}

function renderMetricSeries(
  container,
  values,
  formatter,
  labeler = (item) => `L${item.layer}`,
  append = false,
) {
  if (!append) clear(container);
  const maximum = Math.max(...values.map((item) => Math.abs(item.value)), 1e-12);
  values.forEach((item) => {
    const row = element("div", "metric-series-row");
    const track = element("div", "track");
    const fill = element("div", item.value < 0 ? "series-fill negative-fill" : "series-fill");
    fill.style.width = `${Math.abs(item.value) / maximum * 100}%`; track.appendChild(fill);
    row.append(element("span", "series-label", labeler(item)), track,
      element("b", "series-value", formatter(item.value)));
    container.appendChild(row);
  });
}

async function analyze() {
  const button = $("analyzeButton"); setBusy(button, true);
  try {
    const report = await request("/api/predict", { prompt: currentPrompt(), top_k: 8, include_layers: true });
    state.prompt = currentPrompt(); state.prediction = report;
    renderTokens(report.input_tokens); renderPredictionBars($("predictions"), report.predictions, syncTarget); renderLayers(report.layers);
    $("predictionEmpty").hidden = true; $("layersEmpty").hidden = true;
    $("exportButton").disabled = false;
  } catch (error) { showError(error.message); }
  finally { setBusy(button, false); button.innerHTML = "<span>Analyze prompt</span><b>&rarr;</b>"; }
}

async function inspectHead() {
  const button = $("attentionButton"); setBusy(button, true, "Inspect head");
  try {
    const report = await request("/api/attention", { prompt: currentPrompt(), layer: Number($("attentionLayer").value), head: Number($("attentionHead").value), query_position: -1 });
    state.attention = report; $("attentionEmpty").hidden = true;
    $("attentionMetrics").textContent = `QUERY ${report.query_position} ${JSON.stringify(report.query_token)} | PEAK ${percent(report.peak_attention, 1)} | ENTROPY ${report.normalized_entropy.toFixed(3)}`;
    const values = report.sources.map((source) => ({ ...source, value: source.weight }));
    renderMetricSeries($("attentionBars"), values, (value) => percent(value, 1), (item) => `${item.position} ${JSON.stringify(item.token)}`);
  } catch (error) { showError(error.message); } finally { setBusy(button, false, "Inspect head"); }
}

async function runAblation() {
  const button = $("ablationButton"); setBusy(button, true, "Run intervention");
  try {
    const report = await request("/api/ablate", { prompt: currentPrompt(), layer: Number($("ablationLayer").value), head: Number($("ablationHead").value), mode: $("ablationMode").value, target: $("targetToken").value || null, top_k: 5 });
    state.ablation = report; $("ablationEmpty").hidden = true;
    const container = $("ablationResult"); clear(container);
    const card = element("div", "effect-card");
    card.append(element("div", "effect-head", `L${report.layer}H${report.head} | ${report.mode.toUpperCase()} | ${JSON.stringify(report.target.token)}`),
      element("div", `effect-change ${report.probability_delta < 0 ? "negative" : ""}`, `${signed(report.probability_delta * 100)} pp`),
      element("div", "effect-detail", `${percent(report.target.probability, 4)} -> ${percent(report.ablated_target.probability, 4)} | logit ${signed(report.logit_delta)}`));
    container.appendChild(card);
  } catch (error) { showError(error.message); } finally { setBusy(button, false, "Run intervention"); }
}

function causalCellColor(delta, maximum) {
  const strength = maximum > 0 ? Math.min(Math.abs(delta) / maximum, 1) : 0;
  return delta < 0
    ? `rgba(190,75,87,${0.10 + strength * 0.72})`
    : `rgba(59,130,246,${0.10 + strength * 0.72})`;
}

function selectHeadCell(cell, effect, target) {
  document.querySelectorAll(".head-cell.selected").forEach((item) => item.classList.remove("selected")); cell.classList.add("selected");
  $("attentionLayer").value = effect.layer; $("attentionHead").value = effect.head;
  $("ablationLayer").value = effect.layer; $("ablationHead").value = effect.head; $("targetToken").value = target;
  $("headmapDetail").textContent = `L${effect.layer}H${effect.head} | ${percent(effect.baseline_probability, 4)} -> ${percent(effect.intervened_probability, 4)} | EFFECT ${signed(effect.probability_delta * 100)} pp | LOGIT ${signed(effect.logit_delta)}`;
}

function renderHeadmap(report) {
  const container = $("headmap"); clear(container); container.style.gridTemplateColumns = `52px repeat(${report.head_count}, minmax(48px, 1fr))`;
  container.appendChild(element("div", "headmap-axis", "L/H"));
  for (let head = 0; head < report.head_count; head += 1) container.appendChild(element("div", "headmap-axis", `H${head}`));
  const effects = new Map(report.effects.map((effect) => [`${effect.layer}:${effect.head}`, effect]));
  for (let layer = 0; layer < report.layer_count; layer += 1) {
    container.appendChild(element("div", "headmap-axis", `L${layer}`));
    for (let head = 0; head < report.head_count; head += 1) {
      const effect = effects.get(`${layer}:${head}`); const cell = element("button", "head-cell");
      cell.style.background = causalCellColor(effect.probability_delta, report.maximum_absolute_effect);
      cell.title = `L${layer}H${head}: ${signed(effect.probability_delta * 100, 5)} pp`;
      cell.appendChild(element("span", "", signed(effect.probability_delta * 100, 2)));
      cell.addEventListener("click", () => selectHeadCell(cell, effect, report.target_token)); container.appendChild(cell);
    }
  }
}

async function runHeadScan() {
  const button = $("headScanButton"); setBusy(button, true, "Scan all heads");
  try {
    const report = await request("/api/head-scan", { prompt: currentPrompt(), target: $("scanTarget").value || null, mode: $("scanMode").value });
    state.headScan = report; $("headmapEmpty").hidden = true; renderHeadmap(report);
    const negative = report.strongest_negative; const positive = report.strongest_positive;
    $("headmapSummary").textContent = `TARGET ${JSON.stringify(report.target_token)} | SUPPRESSION L${negative.layer}H${negative.head} ${signed(negative.probability_delta * 100)} pp | AMPLIFICATION L${positive.layer}H${positive.head} ${signed(positive.probability_delta * 100)} pp`;
  } catch (error) { showError(error.message); } finally { setBusy(button, false, "Scan all heads"); }
}

function renderGenerationStep(step) {
  const detail = $("generationDetail"); clear(detail);
  detail.append(element("div", "metric-line", `STEP ${step.step} | SELECTED ${JSON.stringify(step.selected.token)} ${percent(step.selected.probability)} | CONTEXT ${step.context_token_count} TOKENS`));
  const grid = element("div", "generation-step-grid");
  const predictions = element("div", "bar-list"); renderPredictionBars(predictions, step.predictions);
  const layers = element("div", "layer-stack");
  step.layers.forEach((layer) => layers.appendChild(element("div", "mini-layer", `L${layer.layer}: ${JSON.stringify(layer.predictions[0].token)} ${percent(layer.predictions[0].probability, 1)}`)));
  grid.append(predictions, layers); detail.appendChild(grid);
}

async function runGeneration() {
  const button = $("generationButton"); setBusy(button, true, "Generate trace");
  try {
    const report = await request("/api/generate", { prompt: currentPrompt(), max_new_tokens: Number($("generationLength").value), top_k: Number($("generationTopK").value) });
    state.generation = report; $("generationEmpty").hidden = true; $("generatedText").textContent = report.full_text;
    const timeline = $("generationTimeline"); clear(timeline);
    report.steps.forEach((step) => { const chip = element("button", "generation-chip", `${step.step} ${tokenText(step.selected.token)}\n${percent(step.selected.probability, 1)}`); chip.addEventListener("click", () => renderGenerationStep(step)); timeline.appendChild(chip); });
    if (report.steps.length) renderGenerationStep(report.steps[0]);
  } catch (error) { showError(error.message); } finally { setBusy(button, false, "Generate trace"); }
}

function mapMetricValue(cell, metric) { return cell[metric] ?? 0; }
function renderLayerMap(report) {
  const container = $("layerMap"); clear(container); const metric = $("mapMetric").value;
  container.style.gridTemplateColumns = `58px repeat(${report.tokens.length}, minmax(72px, 1fr))`;
  container.appendChild(element("div", "matrix-label", "L/T"));
  report.tokens.forEach((token, index) => container.appendChild(element("div", "matrix-label", `${index} ${tokenText(token)}`)));
  const maximum = Math.max(...report.cells.map((cell) => mapMetricValue(cell, metric)), 1e-12);
  for (let layer = 0; layer < report.layer_count; layer += 1) {
    container.appendChild(element("div", "matrix-label", `L${layer}`));
    report.cells.filter((cell) => cell.layer === layer).forEach((cell) => {
      const value = mapMetricValue(cell, metric); const button = element("button", "matrix-cell", tokenText(cell.top_token));
      button.style.background = `rgba(59,130,246,${0.07 + value / maximum * 0.68})`;
      button.title = `${metric}: ${value}`;
      button.addEventListener("click", () => { $("layerMapDetail").textContent = `L${cell.layer} T${cell.position} ${JSON.stringify(cell.input_token)} | TOP ${JSON.stringify(cell.top_token)} ${percent(cell.top_probability)} | TARGET ${cell.target_probability === null ? "n/a" : `${percent(cell.target_probability, 4)} rank ${cell.target_rank}`} | ENTROPY ${cell.normalized_entropy.toFixed(3)} | NORM ${cell.activation_norm.toFixed(2)}`; });
      container.appendChild(button);
    });
  }
}

async function runLayerMap() {
  const button = $("layerMapButton"); setBusy(button, true, "Build projection");
  try { const report = await request("/api/layer-map", { prompt: currentPrompt(), target: $("mapTarget").value || null }); state.layerMap = report; $("layerMapEmpty").hidden = true; renderLayerMap(report); }
  catch (error) { showError(error.message); } finally { setBusy(button, false, "Build projection"); }
}

function renderNeuronReport(report) {
  const container = $("neuronResult"); clear(container);
  container.append(element("div", "metric-line", `L${report.layer}N${report.neuron} | ${JSON.stringify(report.target.token)} ${percent(report.target.probability, 4)} -> ${percent(report.ablated_target.probability, 4)} | ${signed(report.probability_delta * 100)} pp`));
  renderMetricSeries(container, report.activations.map((item) => ({ ...item, value: item.activation })), (value) => signed(value, 3), (item) => `${item.position} ${JSON.stringify(item.token)}`, true);
}

async function inspectNeuron() {
  const button = $("neuronButton"); setBusy(button, true, "Inspect neuron");
  try { const report = await request("/api/neuron", { prompt: currentPrompt(), layer: Number($("neuronLayer").value), neuron: Number($("neuronIndex").value), target: $("neuronTarget").value || null }); state.neuron = report; $("neuronEmpty").hidden = true; renderNeuronReport(report); }
  catch (error) { showError(error.message); } finally { setBusy(button, false, "Inspect neuron"); }
}

async function scanNeurons() {
  const button = $("neuronScanButton"); setBusy(button, true, "Scan top 16");
  try {
    const report = await request("/api/neuron-scan", { prompt: currentPrompt(), layer: Number($("neuronLayer").value), target: $("neuronTarget").value || null, candidate_count: 16 }); state.neuronScan = report; $("neuronEmpty").hidden = true;
    const container = $("neuronResult"); clear(container); container.appendChild(element("div", "metric-line", `TOP ACTIVE CANDIDATES | LAYER ${report.layer} | TARGET ${JSON.stringify(report.target_token)}`));
    renderMetricSeries(container, report.candidates.map((item) => ({ ...item, value: item.logit_delta })), (value) => signed(value, 4), (item) => `N${item.neuron} act ${signed(item.activation, 2)}`, true);
    container.querySelectorAll(".metric-series-row").forEach((row, index) => row.addEventListener("click", () => { $("neuronIndex").value = report.candidates[index].neuron; }));
  } catch (error) { showError(error.message); } finally { setBusy(button, false, "Scan top 16"); }
}

async function comparePrompt() {
  const button = $("comparisonButton"); setBusy(button, true, "Compare prompts");
  try {
    const report = await request("/api/compare", { first_prompt: currentPrompt(), second_prompt: $("comparisonPrompt").value, target: $("comparisonTarget").value || null }); state.comparison = report; $("comparisonEmpty").hidden = true;
    const container = $("comparisonResult"); clear(container); container.appendChild(element("div", "metric-line", `${JSON.stringify(report.target_token)} | ${percent(report.first_prediction.probability, 4)} vs ${percent(report.second_prediction.probability, 4)}`));
    renderMetricSeries(container, report.layers.map((item) => ({ ...item, value: item.probability_delta })), (value) => signed(value * 100, 3) + " pp", (item) => `L${item.layer} cos ${item.cosine_similarity.toFixed(4)}`, true);
  } catch (error) { showError(error.message); } finally { setBusy(button, false, "Compare prompts"); }
}

async function runCausalTrace() {
  const button = $("traceButton"); setBusy(button, true, "Trace layers");
  try {
    const report = await request("/api/causal-trace", { clean_prompt: currentPrompt(), corrupted_prompt: $("corruptedPrompt").value, target: $("traceTarget").value, token_position: Number($("tracePosition").value) }); state.causalTrace = report; $("traceEmpty").hidden = true;
    const container = $("traceResult"); clear(container); container.appendChild(element("div", "metric-line", `CLEAN ${percent(report.clean_probability, 4)} | CORRUPTED ${percent(report.corrupted_probability, 4)} | STRONGEST L${report.strongest_layer}`));
    renderMetricSeries(container, report.points.map((item) => ({ ...item, value: item.log_probability_recovery })), (value) => signed(value * 100, 1) + "%", (item) => `L${item.layer}`, true);
  } catch (error) { showError(error.message); } finally { setBusy(button, false, "Trace layers"); }
}

async function runAnalysisReport() {
  const button = $("reportButton"); setBusy(button, true, "Run full analysis");
  try {
    const report = await request("/api/analysis-report", { prompt: currentPrompt(), target: $("reportTarget").value || null, mode: $("reportMode").value }); state.analysisReport = report; $("reportEmpty").hidden = true;
    const container = $("reportResult"); clear(container); const list = element("ul", "report-findings"); report.findings.forEach((finding) => list.appendChild(element("li", "", finding))); container.appendChild(list);
    renderMetricSeries(container, report.layer_target_probabilities.map((value, layer) => ({ layer, value })), (value) => percent(value, 3), (item) => `L${item.layer}`, true);
  } catch (error) { showError(error.message); } finally { setBusy(button, false, "Run full analysis"); }
}

function sessionPayload() {
  return { schema: "transformer-scope-session-v1", saved_at: new Date().toISOString(), name: $("sessionName").value.trim() || `Session ${new Date().toLocaleTimeString()}`, model: state.modelStatus, prompt: currentPrompt(), prediction: state.prediction, attention: state.attention, ablation: state.ablation, head_scan: state.headScan, generation: state.generation, layer_map: state.layerMap, neuron: state.neuron, neuron_scan: state.neuronScan, comparison: state.comparison, causal_trace: state.causalTrace, analysis_report: state.analysisReport };
}
function readHistory() { try { return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]"); } catch { return []; } }
function writeHistory(history) { localStorage.setItem(HISTORY_KEY, JSON.stringify(history.slice(-20))); renderHistory(); }

function renderHistory() {
  const history = readHistory(); const container = $("historyTable"); clear(container); $("historyEmpty").hidden = history.length > 0;
  history.forEach((session, index) => {
    const row = element("div", "history-row"); const checkbox = element("input"); checkbox.type = "checkbox"; checkbox.dataset.index = index;
    const top = session.prediction?.predictions?.[0];
    row.append(checkbox, element("b", "", session.name), element("span", "", session.prompt), element("span", "", top ? `${JSON.stringify(top.token)} ${percent(top.probability)}` : "No prediction")); container.appendChild(row);
  });
  container.querySelectorAll("input[type=checkbox]").forEach((box) => box.addEventListener("change", compareHistory));
}

function compareHistory() {
  const selected = [...$("historyTable").querySelectorAll("input:checked")].map((box) => readHistory()[Number(box.dataset.index)]).slice(-2);
  const output = $("historyComparison"); clear(output); if (selected.length !== 2) return;
  const table = element("div", "comparison-card");
  ["name", "prompt"].forEach((key) => table.appendChild(element("div", "", `${key.toUpperCase()}: ${selected[0][key]} | ${selected[1][key]}`)));
  const first = selected[0].prediction?.predictions?.[0]; const second = selected[1].prediction?.predictions?.[0];
  if (first && second) table.appendChild(element("div", "", `TOP: ${JSON.stringify(first.token)} ${percent(first.probability)} | ${JSON.stringify(second.token)} ${percent(second.probability)}`)); output.appendChild(table);
}

function saveSession() { if (!state.prediction) return showError("Run Analyze before saving a session."); const history = readHistory(); history.push(sessionPayload()); writeHistory(history); $("sessionName").value = ""; }
function clearHistory() { localStorage.removeItem(HISTORY_KEY); renderHistory(); }

function exportSession() {
  if (!state.prediction) return; const blob = new Blob([JSON.stringify(sessionPayload(), null, 2)], { type: "application/json" }); const url = URL.createObjectURL(blob); const link = element("a"); link.href = url; link.download = `transformer-scope-session-${new Date().toISOString().replaceAll(":", "-")}.json`; document.body.appendChild(link); link.click(); link.remove(); URL.revokeObjectURL(url);
}

async function loadStatus() {
  try {
    const response = await fetch("/api/status"); const status = await response.json(); state.modelStatus = status;
    if (status.api_schema !== 3) {
      document.querySelectorAll("button").forEach((button) => { button.disabled = true; });
      throw new Error("Dashboard files are newer than the running Python server. Stop it with Ctrl+C, restart python -m transformer_scope.server, then refresh this page.");
    }
    const card = $("statusCard"); card.classList.add("ready"); card.querySelector("strong").textContent = `${status.model.toUpperCase()} · READY`;
    const memory = status.cuda_allocated_bytes ? ` | ${(status.cuda_allocated_bytes / 2 ** 30).toFixed(1)} GB VRAM` : "";
    card.querySelector("small").textContent = `${status.layers} layers | ${status.heads} heads | ${(status.parameters / 1e6).toFixed(0)}M params | ${status.device}${memory}`;
    ["attentionLayer", "ablationLayer", "neuronLayer"].forEach((id) => { $(id).max = status.layers - 1; });
    ["attentionHead", "ablationHead"].forEach((id) => { $(id).max = status.heads - 1; }); $("neuronIndex").max = status.neuron_count - 1;
  } catch (error) { showError(error.message || "Could not read model status. Is the local server running?"); }
}

$("analyzeButton").addEventListener("click", analyze); $("attentionButton").addEventListener("click", inspectHead);
$("ablationButton").addEventListener("click", runAblation); $("headScanButton").addEventListener("click", runHeadScan);
$("generationButton").addEventListener("click", runGeneration); $("layerMapButton").addEventListener("click", runLayerMap);
$("mapMetric").addEventListener("change", () => { if (state.layerMap) renderLayerMap(state.layerMap); });
$("neuronButton").addEventListener("click", inspectNeuron); $("neuronScanButton").addEventListener("click", scanNeurons);
$("comparisonButton").addEventListener("click", comparePrompt); $("traceButton").addEventListener("click", runCausalTrace);
$("reportButton").addEventListener("click", runAnalysisReport); $("saveSessionButton").addEventListener("click", saveSession);
$("clearHistoryButton").addEventListener("click", clearHistory); $("exportButton").addEventListener("click", exportSession);
$("promptPreset").addEventListener("change", (event) => {
  $("prompt").value = event.target.value;
  const presetTargets = {
    "Earth orbits the": " Sun",
    "The capital of France is": " Paris",
    "The Eiffel Tower is located in": " Paris",
    "When Mary and John went to the store, John gave a drink to": " Mary",
    "def fibonacci(n):": "\n",
    "Roses are red, violets are": " blue",
  };
  syncTarget(presetTargets[event.target.value] || "");
});
$("prompt").addEventListener("keydown", (event) => { if ((event.ctrlKey || event.metaKey) && event.key === "Enter") analyze(); });
loadStatus(); renderHistory();
