const $ = (id) => document.getElementById(id);
const state = {context: null, workflow: {}, run: {}, page: 1, view: "plan", selected: null};
let pollTimer;
let refreshing = false;
let connectionFailed = false;
const shownNotices = new Set();

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
}
function sourceData() {
  return {
    evidence: state.run.evidence || state.context?.evidence,
    plan: state.run.plan || state.context?.plan
  };
}
function regions() {
  return sourceData().evidence?.pages.flatMap((page) => page.regions) || [];
}
function decisionFor(id) {
  return sourceData().plan?.decisions.find((decision) => decision.region_id === id);
}
function accepted() {
  return state.run.status === "complete" && Boolean(state.run.export);
}
function candidateFor(id) {
  return state.run.candidates?.find((candidate) => candidate.candidate_id === id);
}
function regionState(region, historical = false) {
  const validation = state.run.validation;
  if (validation?.failed_region_ids?.includes(region.region_id)) return ["failed", "Selection failed"];
  if (validation?.review_region_ids?.includes(region.region_id)) return ["review", "Review"];
  const decision = decisionFor(region.region_id);
  if (decision?.decision === "exclude") return ["excluded", "Excluded by plan"];
  if (decision?.decision === "review") return ["review", "Review"];
  const selected = Object.values(state.run.export?.selected_candidate_ids || {});
  const supported = state.run.candidates?.some((candidate) =>
    candidate.region_id === region.region_id &&
    (selected.includes(candidate.candidate_id) ||
      (candidate.role === "line_item" && state.run.line_items?.some((row) =>
        row.candidate_id === candidate.candidate_id) && state.run.export?.validations.LINE_AMOUNT)));
  if (!historical && accepted() && supported) return ["accepted", "Used in results"];
  if (!historical && accepted() && decision?.decision === "extract") return ["not-exported", "Not used in results"];
  return ["planned", decision ? "Selected in plan" : "Observed"];
}
// Keep a keyboard user's place when a progress snapshot changes a panel.
function replacePanel(target, signature, content) {
  if (target.dataset.signature === signature) return;
  const focused = target.contains(document.activeElement) ? document.activeElement.dataset.focusKey : null;
  const scroller = target.querySelector(".region-list, .table-scroll");
  const scroll = scroller?.scrollTop;
  target.replaceChildren(...content);
  target.dataset.signature = signature;
  if (focused) {
    const replacement = [...target.querySelectorAll("[data-focus-key]")]
      .find((node) => node.dataset.focusKey === focused);
    const tab = target.closest('[role="tabpanel"]')?.getAttribute("aria-labelledby");
    (replacement || document.getElementById(tab))?.focus({preventScroll: true});
  }
  if (scroller) target.querySelector(".region-list, .table-scroll")?.scrollTo(0, scroll);
}
function sourceButton(regionId, label, className = "source-link") {
  const button = element("button", label, className);
  button.type = "button";
  button.dataset.focusKey = `source-${regionId}-${label}`;
  button.addEventListener("click", () => selectSource(regionId));
  return button;
}
function selectSource(id) {
  const region = regions().find((item) => item.region_id === id);
  if (!region) return;
  state.selected = id;
  state.page = region.page;
  renderPage();
  renderInspector();
  renderPlan();
  const box = [...$("overlays").children].find((item) => item.dataset.regionId === id);
  box?.scrollIntoView({behavior: "auto", block: "center", inline: "center"});
}
function renderPage() {
  if (!state.context) return;
  const evidencePage = sourceData().evidence?.pages.find((item) => item.page === state.page);
  const image = $("invoice-page");
  const imageKey = `${state.context.release_sha256}-${state.page}`;
  if (image.dataset.key !== imageKey) {
    image.dataset.key = imageKey;
    image.src = `/api/invoices/sample-b/pages/${state.page}/image`;
    image.alt = `Supplied invoice, page ${state.page} of ${state.context.pages.length}`;
    $("viewport").scrollTo(0, 0);
  }
  $("page-label").textContent = `Page ${state.page} of ${state.context.pages.length}`;
  $("previous").disabled = state.page === 1;
  $("next").disabled = state.page === state.context.pages.length;
  $("paper").style.width = `${$("zoom").value}%`;
  const active = state.run.status === "running" && state.run.active_pages?.includes(state.page);
  $("paper").classList.toggle("reader-active", Boolean(active));
  const visible = evidencePage?.regions || [];
  const measurable = visible.filter((region) => region.bbox && evidencePage.width && evidencePage.height);
  $("page-activity").textContent = active
    ? "OCR is running on this page. Source rectangles appear when observations are returned."
    : `${measurable.length} measured source regions on this page. ${
      visible.length > measurable.length ? "Some source geometry is unavailable. Use source details." :
        (state.run.operation || state.run.capability) === "extraction" ? "Extraction reuses the accepted reader observations." :
          "Rectangles represent observed text regions, rather than individual field boundaries."}`;
  const signature = JSON.stringify([measurable, sourceData().plan, state.run.validation,
    state.run.status, state.run.candidates, state.run.line_items, state.run.export,
    state.view, state.selected, $("show-overlays").checked]);
  const legend = $("region-legend");
  legend.querySelector(".planned").textContent = sourceData().plan ? "Selected in plan" : "Observed source";
  legend.querySelector(".planned").hidden = accepted();
  for (const style of ["accepted", "not-exported"]) {
    legend.querySelector(`.${style}`).hidden = !accepted();
  }
  const overlays = $("overlays");
  if (overlays.dataset.signature !== signature) {
    const focusedId = overlays.contains(document.activeElement) ? document.activeElement.dataset.regionId : null;
    const boxes = measurable.map((region) => {
      const [style, label] = regionState(region);
      const box = sourceButton(region.region_id, undefined, `region ${style}${region.region_id === state.selected ? " selected" : ""}`);
      box.dataset.regionId = region.region_id;
      box.setAttribute("aria-label", `${label}, page ${region.page}: ${region.text.slice(0, 100)}`);
      const [x0, y0, x1, y1] = region.bbox;
      Object.assign(box.style, {
        left: `${100 * x0 / evidencePage.width}%`, top: `${100 * y0 / evidencePage.height}%`,
        width: `${100 * (x1 - x0) / evidencePage.width}%`,
        height: `${100 * (y1 - y0) / evidencePage.height}%`
      });
      box.append(element("span", label, "box-label"));
      return box;
    });
    overlays.replaceChildren(...boxes);
    overlays.dataset.signature = signature;
    if (focusedId) boxes.find((box) => box.dataset.regionId === focusedId)?.focus({preventScroll: true});
  }
  overlays.hidden = !$("show-overlays").checked;
}
function renderPlan() {
  const {plan, evidence} = sourceData();
  const nodes = [element("h2", "Reading plan")];
  if (!plan) {
    nodes.push(element("p", "Run the planning agent to observe the source, propose readers and evaluate its decisions.", "empty"));
  } else {
    nodes.push(element("p", plan.status === "validated"
      ? accepted() ? "Python accepted this reading plan. The decisions below preserve the original plan. Invoice rectangles now show extraction outcomes."
        : "Python accepted this reading plan. Invoice fields still require extraction and validation."
      : plan.status === "review_required" || ["blocked", "interrupted"].includes(state.run.status)
        ? "Planning stopped before acceptance. Inspect the retained decisions and evaluation feedback."
        : "This proposal is being evaluated. Its decisions have not been accepted."));
    const stats = element("div", undefined, "stats");
    for (const [choice, label] of [["extract", "Selected in plan"], ["exclude", "Excluded by plan"], ["review", "To review"]]) {
      const stat = element("div");
      stat.append(element("strong", plan.decisions.filter((item) => item.decision === choice).length),
        element("span", label));
      stats.append(stat);
    }
    nodes.push(stats, element("h3", "Readers by page"));
    for (const strategy of plan.strategies) {
      const row = element("div", undefined, "reader-row");
      row.append(element("strong", `Page ${strategy.page} · ${strategy.method === "native" ? "PDF text" : strategy.method === "ocr" ? "OCR" : strategy.method === "hybrid" ? "PDF text + OCR" : "Review"}`),
        element("p", strategy.reason));
      nodes.push(row);
    }
  }
  if (evidence) {
    nodes.push(element("h3", "Inspect source decisions"));
    const list = element("div", undefined, "region-list");
    for (const region of regions()) {
      const [style, label] = regionState(region, true);
      const button = sourceButton(region.region_id, undefined, `region-choice${state.selected === region.region_id ? " selected" : ""}`);
      button.append(element("span", label, `badge ${style}`),
        element("span", `Page ${region.page} · ${region.text.slice(0, 100)}`));
      list.append(button);
    }
    nodes.push(list);
  }
  const findings = state.run.findings || plan?.findings || [];
  for (const finding of findings) nodes.push(element("p", finding.message, "feedback"));
  replacePanel($("plan-content"), JSON.stringify([plan, evidence, findings, state.selected, accepted()]), nodes);
}
function renderInspector() {
  const region = regions().find((item) => item.region_id === state.selected);
  if (!region) {
    $("source-title").textContent = "Select a source region";
    $("source-details").replaceChildren(element("p", "Select a rectangle or View source and reason beside a result to understand its outcome and supporting evidence."));
    return;
  }
  $("source-title").textContent = `Page ${region.page} · ${region.method === "ocr" ? "OCR observation" : "PDF text observation"}`;
  const decision = decisionFor(region.region_id);
  const page = sourceData().evidence.pages.find((item) => item.page === region.page);
  const [style, label] = regionState(region);
  const nodes = [
    element("h3", "Outcome"),
    element("p", label, `badge ${style}`),
    element("h3", "Why")
  ];
  if (style === "accepted") {
    const fields = {invoice_number: "invoice number", purchase_order: "purchase order", subtotal: "subtotal", tax: "tax", total: "invoice total", supplier_name: "supplier name", supplier_address: "supplier address", supplier_email: "supplier email", issued_date: "issue date", due_date: "due date"};
    for (const [role, id] of Object.entries(state.run.export.selected_candidate_ids)) {
      const candidate = candidateFor(id);
      if (candidate?.region_id === region.region_id) {
        nodes.push(element("p", `This region supplied the selected ${fields[role] || role}: ${candidate.value}.`, "source-meta"));
      }
    }
    if (state.run.line_items?.some((row) => row.region_id === region.region_id) && state.run.export.validations.LINE_AMOUNT) {
      nodes.push(element("p", "This region supplied a line item included in the results. The line amount and invoice reconciliation checks passed.", "source-meta"));
    }
    nodes.push(element("p", "Source and applicable acceptance checks passed.", "source-meta"));
  } else if (style === "not-exported") {
    const reader = sourceData().plan.strategies.find((item) => item.page === region.page)?.method;
    const candidates = state.run.candidates?.filter((item) => item.region_id === region.region_id) || [];
    const explanation = reader && reader !== "hybrid" && reader !== region.method
      ? `This observation came from ${region.method === "native" ? "PDF text" : "OCR"}. The accepted plan uses ${reader === "native" ? "PDF text" : "OCR"} for this page.`
      : candidates.length ? "Values were found here, but none were selected for the validated results."
        : "No value for a supported invoice field was recognized in this region.";
    nodes.push(element("p", explanation, "source-meta"));
  } else {
    nodes.push(element("p", style === "excluded" ? decision.reason
      : style === "failed" ? "The selected information failed its source-role or printed-field coverage check. Inspect the recorded feedback below."
        : style === "review" ? "This region requires review. Its information has not been accepted for the results."
          : decision ? "The plan selected this region for examination. It has not supplied an accepted result yet."
            : "The reader observed this text. No reading decision has been proposed yet.", "source-meta"));
  }
  nodes.push(element("h3", "Source text"), element("blockquote", region.text, "source-quote"),
    element("p", region.bbox && page.width && page.height
      ? "The rectangle uses measured coordinates in the displayed PDF page."
      : "Source geometry unavailable. The page reference and observed text remain available.", "source-meta"),
    element("h3", "Original planning decision"),
    element("p", decision
      ? `${decision.decision === "extract" ? "Selected in plan" : decision.decision === "exclude" ? "Excluded by plan" : "Review"}: ${decision.reason}`
      : "No reading decision has been proposed yet.", "source-meta"));
  const findings = state.run.findings || sourceData().plan?.findings || [];
  for (const finding of findings.filter((item) => item.evidence_ids?.includes(region.region_id))) {
    nodes.push(element("p", finding.message, "feedback"));
  }
  if (state.run.validation?.failed_region_ids?.includes(region.region_id)) {
    nodes.push(element("p", "This selection failed its source-role or printed-field coverage check. The marker does not assert that the printed value is wrong.", "feedback"));
  }
  if (state.run.validation?.review_region_ids?.includes(region.region_id)) {
    nodes.push(element("p", "Conflicting printed values require review before export.", "feedback"));
  }
  replacePanel($("source-details"), JSON.stringify(nodes.map((node) => node.textContent)), nodes);
}
function renderResults() {
  const run = state.run;
  const nodes = [element("h2", accepted() ? "Validated invoice" : "Invoice results")];
  if ((run.operation || run.capability) === "planning") {
    nodes.push(element("p", "Planning stops at the accepted reading plan. Extraction selects fields, validates the invoice and creates its export. Follow the workflow guidance above to continue.", "empty"));
  } else if (!run.candidates?.length) {
    nodes.push(element("p", "Run extraction to discover source-bound candidates. Fields appear before acceptance so you can follow selection and validation.", "empty"));
  } else {
    nodes.push(element("p", accepted()
      ? "Source binding, field coverage and supported financial checks passed. These checks do not certify every word in the invoice."
      : `${run.candidates.length} source-bound candidates observed. Selected fields remain provisional until all acceptance checks pass.`));
    const fields = element("div", undefined, "field-grid");
    for (const [role, title] of [["invoice_number", "Invoice number"], ["purchase_order", "Purchase order"], ["subtotal", "Subtotal"], ["tax", "Tax"], ["total", "Invoice total"], ["supplier_name", "Supplier name"], ["supplier_address", "Supplier address"], ["supplier_email", "Supplier email"], ["issued_date", "Issue date"], ["due_date", "Due date"]]) {
      const id = run.export?.selected_candidate_ids[role] || run.selection?.[`${role}_id`];
      const chosen = candidateFor(id);
      const candidate = chosen || (!id && run.candidates.find((item) => item.role === role));
      const card = element("div", undefined, "field-card");
      card.append(element("span", title, "field-name"), element("strong", candidate?.value || (id ? "Unresolved selection" : "Not observed"), "field-value"));
      if (candidate) {
        const region = regions().find((item) => item.region_id === candidate.region_id);
        const link = sourceButton(candidate.region_id, `View source and reason${region ? ` · page ${region.page}` : ""}`);
        // A corrected selection keeps focus on the same field, even if its source changes.
        link.dataset.focusKey = `field-source-${role}`;
        card.append(element("span", accepted() ? "Accepted" : chosen?.role !== role && chosen ? "Rejected · field role mismatch" : ["blocked", "interrupted", "failed"].includes(run.status) && chosen ? "Selected · acceptance stopped" : chosen ? "Selected · awaiting acceptance" : "Observed · awaiting selection", "field-name"),
          link);
      } else if (id) card.append(element("span", "Selection did not resolve to an issued source.", "feedback"));
      fields.append(card);
    }
    nodes.push(fields);
    if (run.line_items?.length) {
      nodes.push(element("h3", "Supported line items"),
        element("p", accepted() ? "Source rows passed the supported line-amount and reconciliation checks." : "Observed source rows. Financial checks are still required.", "source-meta"));
      const scroll = element("div", undefined, "table-scroll");
      const table = element("table");
      table.append(element("caption", "Printed line items and their source references"));
      const head = element("thead");
      const heading = element("tr");
      for (const label of ["Description", "Quantity", "Unit price", "Amount", "Source"]) heading.append(element("th", label));
      head.append(heading);
      const body = element("tbody");
      for (const row of run.line_items) {
        const tr = element("tr");
        for (const key of ["description", "quantity", "unit_price", "amount"]) tr.append(element("td", row[key], key === "description" ? "" : "num"));
        const td = element("td");
        const region = regions().find((item) => item.region_id === row.region_id);
        td.append(sourceButton(row.region_id, `View source and reason${region ? ` · page ${region.page}` : ""}`, "row-source"));
        tr.append(td);
        body.append(tr);
      }
      table.append(head, body);
      scroll.append(table);
      nodes.push(scroll);
    }
    nodes.push(element("h3", "Acceptance checks"));
    const checks = run.export?.validations || run.validation?.checks || {};
    const labels = {SOURCE_BINDING: "Source identity and evidence", SEMANTIC_CONTEXT: "Source context", FIELD_ROLE: "Selected field roles", COVERAGE: "Printed field coverage", SUPPORTED_POLICY: "Supported reader policy", LINE_AMOUNT: "Line arithmetic and totals", INVOICE_TOTAL: "Invoice reconciliation"};
    const list = element("ul", undefined, "checks");
    for (const [key, passed] of Object.entries(checks)) list.append(element("li", `${passed ? "Passed" : "Failed"} · ${labels[key] || key.toLowerCase().replaceAll("_", " ")}`));
    if (!Object.keys(checks).length) list.append(element("li", "Acceptance checks have not passed."));
    nodes.push(list);
    if (run.validation?.feedback) nodes.push(element("p", run.validation.feedback.replace(/^[A-Z_]+:\s*/, ""), "feedback"));
  }
  if ((run.operation || run.capability) === "planning") {
    replacePanel($("result"), JSON.stringify([run.capability, run.status]), nodes);
    return;
  }
  const exportPanel = element("div", undefined, accepted() ? "export-panel" : "export-pending");
  exportPanel.append(element("strong", accepted() ? "Invoice export ready" : "Export awaiting acceptance"));
  if (accepted()) {
    const link = element("a", "Download invoice export");
    link.href = `/api/runs/${run.run_id}/export`;
    exportPanel.append(element("p", "The downloadable artifact contains the accepted values and source references."), link);
  } else exportPanel.append(element("p", "Review, failed and interrupted runs do not produce a downloadable result."));
  nodes.push(exportPanel);
  replacePanel($("result"), JSON.stringify([run.capability, run.candidates, run.selection, run.validation, run.line_items, run.export, run.status, run.run_id]), nodes);
}
function renderProgressBar(run, planning, groups, reached, events) {
  const bar = $("run-progress");
  bar.hidden = !run.run_id || run.status === "idle";
  if (bar.hidden) return;
  // Stages come from recorded events. Attempts advance the bar inside the current stage.
  const last = [...events].reverse().find((event) => event.attempt && event.total);
  const inner = last ? Math.min(last.attempt / last.total, 1) * 0.9 : 0.5;
  const percent = run.status === "complete" ? 100
    : Math.min(95, Math.round(100 * (Math.max(reached, 0) + inner) / groups.length));
  const stage = groups[Math.max(reached, 0)][0];
  const attempt = run.status === "running" && last ? ` · Attempt ${last.attempt} of ${last.total}` : "";
  const stopped = ["blocked", "interrupted", "failed"].includes(run.status);
  $("progress-label").textContent = `${planning ? "Planning agent" : "Extraction agent"}: ${run.status === "complete" ? "complete" : stopped ? "stopped" : stage}${attempt}`;
  $("progress-value").textContent = `${percent}%`;
  $("progress-fill").style.width = `${percent}%`;
  $("progress-track").setAttribute("aria-valuenow", String(percent));
  bar.className = `run-progress ${run.status === "running" ? "running" : run.status === "complete" ? "complete" : stopped ? "stopped" : ""}`;
}
function showNextStep(run, message) {
  // Ask once per completed run, so a refresh after verification stays quiet.
  if (run.status !== "complete" || !run.run_id || !message.includes("Return to the workshop notebook")) return;
  const key = `idp-next-step:${run.run_id}`;
  try {
    if (localStorage.getItem(key)) return;
    localStorage.setItem(key, "shown");
  } catch {
    if (shownNotices.has(key)) return;
  }
  shownNotices.add(key);
  const [title, ...rest] = message.split(". ");
  $("next-step-title").textContent = title.replace(/\.$/, "");
  $("next-step-text").textContent = rest.join(". ");
  if (!$("next-step").open) $("next-step").showModal();
}
function renderProgress() {
  const run = state.run;
  const planning = (run.operation || run.capability) === "planning";
  const groups = planning
    ? [["Observe source", ["Workspace", "Tool", "Reader"]], ["Propose and evaluate", ["Planning", "Proposal", "Evaluation", "Validation", "Refinement", "Semantic evaluation"]], ["Accept reading plan", ["Acceptance", "Checkpoint"]]]
    : [["Load accepted plan", ["Checkpoint"]], ["Discover candidates", ["Candidates"]], ["Select fields", ["Selection", "Selected fields", "Correction"]], ["Validate invoice", ["Validation", "Review"]], ["Create export", ["Export"]]];
  const events = run.events || [];
  let reached = -1;
  for (const event of events) {
    const index = groups.findIndex((group) => group[1].includes(event.stage));
    if (index >= 0) reached = index;
  }
  const steps = groups.map(([label], index) => {
    const node = element("li", label, run.status === "complete" || index < reached ? "done" : index === reached ? "current" : "");
    if (index === reached && run.status === "running") node.setAttribute("aria-current", "step");
    return node;
  });
  replacePanel($("steps"), JSON.stringify([planning, reached, run.status]), steps);
  renderProgressBar(run, planning, groups, reached, events);
  const items = events.map((event) => {
    const item = element("li");
    const time = element("time", new Date(event.recorded_at).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"}));
    time.dateTime = event.recorded_at;
    item.append(time, element("span", `${event.detail}${event.attempt ? ` Attempt ${event.attempt} of ${event.total || event.attempt}.` : ""}`));
    return item;
  });
  replacePanel($("events"), JSON.stringify(events), items);
  $("event-count").textContent = `(${events.length})`;
}
function render() {
  const run = state.run;
  const planning = (run.operation || run.capability) === "planning";
  const capability = state.workflow.capability;
  $("capability").textContent = capability === "planning" ? "Planning release · Lab 1" : "Planning and extraction · Lab 2";
  $("goal").textContent = "Accept a source-bound reading plan, then extract and validate the printed invoice fields.";
  const available = state.workflow.available_actions || [];
  for (const [id, action] of [["run-planning", "planning"], ["run-extraction", "extraction"], ["restart", "restart"]]) {
    $(id).disabled = !state.context || !available.includes(action);
  }
  $("action-guidance").textContent = run.status === "running"
    ? "An agent is running. Follow its progress before choosing another action."
    : run.status === "complete" && !planning
      ? "Invoice accepted. Restart the invoice workflow when you want to process it again. Previous artifacts are retained."
      : state.workflow.message;
  const stopped = ["blocked", "interrupted", "failed"].includes(run.status);
  const review = run.validation?.route === "review" || run.plan?.status === "review_required" || run.status === "interrupted";
  $("status").className = `status-banner${stopped ? review ? " review" : " stopped" : run.status === "complete" ? " success" : ""}`;
  $("status").textContent = run.status === "complete"
    ? planning ? state.workflow.message : "Invoice accepted. Results and export are ready. Return to the workshop notebook to verify the extraction."
    : run.status === "interrupted" ? "Processing was interrupted. Available evidence is retained. Start another invocation when ready."
      : stopped ? run.message || "Processing stopped before acceptance. Inspect the retained decisions and checks."
        : run.status === "running" ? run.events?.at(-1)?.detail || "The live workflow is starting."
          : state.workflow.message;
  renderProgress();
  renderPage();
  renderPlan();
  renderResults();
  renderInspector();
  showNextStep(run, $("status").textContent);
}
function setView(view, focus = false) {
  state.view = view;
  for (const name of ["plan", "results"]) {
    const selected = name === view;
    $(`tab-${name}`).setAttribute("aria-selected", String(selected));
    $(`tab-${name}`).tabIndex = selected ? 0 : -1;
    $(`${name}-panel`).hidden = !selected;
  }
  if (focus) $(`tab-${view}`).focus();
  renderPage();
  renderInspector();
}
async function refresh() {
  if (refreshing) return;
  refreshing = true;
  clearTimeout(pollTimer);
  try {
    const response = await fetch("/api/workflow", {cache: "no-store"});
    if (!response.ok) throw new Error("Application status is unavailable. Retry when the connection is restored.");
    const workflow = await response.json();
    const run = workflow.run || {status: "idle", operation: "planning", capability: workflow.capability};
    if (!state.context || state.context.release_sha256 !== workflow.release_sha256) {
      const preview = await fetch("/api/document", {cache: "no-store"});
      if (!preview.ok) throw new Error("The supplied source could not be verified. Processing cannot start.");
      state.context = await preview.json();
      state.context.plan = null;
      state.context.evidence = null;
      state.page = 1;
      state.selected = null;
    }
    if (workflow.cycle_id !== state.workflow.cycle_id) {
      state.selected = null;
      state.page = 1;
      setView("plan");
    }
    if (run.run_id !== state.run.run_id) state.selected = null;
    state.workflow = workflow;
    state.run = run;
    connectionFailed = false;
    render();
    if (run.status === "running") pollTimer = setTimeout(refresh, 2000);
  } catch (error) {
    connectionFailed = true;
    $("status").textContent = error.message;
    $("status").className = "status-banner stopped";
    for (const id of ["run-planning", "run-extraction", "restart"]) $(id).disabled = true;
    pollTimer = setTimeout(refresh, 5000);
  } finally {
    refreshing = false;
  }
}
for (const [id, action] of [["run-planning", "planning"], ["run-extraction", "extraction"], ["restart", "restart"]]) {
  $(id).addEventListener("click", async () => {
    if (!state.context || refreshing || connectionFailed) return;
    for (const control of ["run-planning", "run-extraction", "restart"]) $(control).disabled = true;
    clearTimeout(pollTimer);
    try {
      const response = await fetch("/api/run", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({action, cycle_id: state.workflow.cycle_id})
      });
      if (!response.ok) {
        const feedback = await response.json();
        await refresh();
        $("status").textContent = feedback.action_required
          ? `Action required: ${feedback.message}`
          : "The invoice operation could not start. Inspect the application connection and checkpoint.";
        $("status").className = `status-banner ${feedback.action_required ? "review" : "stopped"}`;
        return;
      }
      await refresh();
    } catch (error) {
      connectionFailed = true;
      $("status").textContent = "Connection interrupted. Reconnecting without starting another operation.";
      $("status").className = "status-banner stopped";
      pollTimer = setTimeout(refresh, 2000);
    }
  });
}
for (const name of ["plan", "results"]) {
  $(`tab-${name}`).addEventListener("click", () => setView(name));
  $(`tab-${name}`).addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    setView(event.key === "Home" ? "plan" : event.key === "End" ? "results" : name === "plan" ? "results" : "plan", true);
  });
}
for (const [id, direction] of [["previous", -1], ["next", 1]]) {
  $(id).addEventListener("click", () => {
    state.page += direction;
    renderPage();
  });
}
$("zoom").addEventListener("change", renderPage);
$("show-overlays").addEventListener("change", renderPage);
$("invoice-page").addEventListener("error", () => {
  $("page-activity").textContent = "Page image unavailable. Open the original PDF or retry the connection.";
});
refresh();
