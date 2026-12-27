const pdfInput = document.querySelector("#pdfInput");
const fileLabel = document.querySelector("#fileLabel");
const dropZone = document.querySelector("#dropZone");
const uploadButton = document.querySelector("#uploadButton");
const uploadResult = document.querySelector("#uploadResult");
const searchForm = document.querySelector("#searchForm");
const question = document.querySelector("#question");
const results = document.querySelector("#results");
const emptyState = document.querySelector("#emptyState");
const resultList = document.querySelector("#resultList");
const resultCount = document.querySelector("#resultCount");
const activeMethod = document.querySelector("#activeMethod");
const ontologyStrip = document.querySelector("#ontologyStrip");
const resultTemplate = document.querySelector("#resultTemplate");
const agentButton = document.querySelector("#agentButton");
const agentAnswer = document.querySelector("#agentAnswer");
const agentStatus = document.querySelector("#agentStatus");
const agentConfidence = document.querySelector("#agentConfidence");
const agentAnswerText = document.querySelector("#agentAnswerText");
const agentConcepts = document.querySelector("#agentConcepts");
const evidenceGateCard = document.querySelector("#evidenceGateCard");
const evidenceGateStatus = document.querySelector("#evidenceGateStatus");
const evidenceGateReason = document.querySelector("#evidenceGateReason");
const ontologyGateCard = document.querySelector("#ontologyGateCard");
const ontologyGateStatus = document.querySelector("#ontologyGateStatus");
const ontologyGateReason = document.querySelector("#ontologyGateReason");
const ontologyGateFeatures = document.querySelector("#ontologyGateFeatures");
const citationCount = document.querySelector("#citationCount");
const citationList = document.querySelector("#citationList");
const agentTrace = document.querySelector("#agentTrace");
const activeDocument = document.querySelector("#activeDocument");
const activeDocumentName = document.querySelector("#activeDocumentName");
const activeDocumentMeta = document.querySelector("#activeDocumentMeta");
const scopeLabel = document.querySelector("#scopeLabel");
const modeToggle = document.querySelector("#modeToggle");
const historyToggle = document.querySelector("#historyToggle");
const historyCount = document.querySelector("#historyCount");
const historyDrawer = document.querySelector("#historyDrawer");
const historyClose = document.querySelector("#historyClose");
const historyClear = document.querySelector("#historyClear");
const historyList = document.querySelector("#historyList");
const drawerBackdrop = document.querySelector("#drawerBackdrop");
const feedbackBar = document.querySelector("#feedbackBar");
const agentProgress = document.querySelector("#agentProgress");
const progressBar = document.querySelector("#progressBar");
const progressSteps = document.querySelector("#progressSteps");
const toast = document.querySelector("#toast");
const questionReview = document.querySelector("#questionReview");
const questionReviewReason = document.querySelector("#questionReviewReason");
const questionSuggestion = document.querySelector("#questionSuggestion");
const acceptQuestionSuggestion = document.querySelector("#acceptQuestionSuggestion");
const editQuestion = document.querySelector("#editQuestion");
const answerDetails = document.querySelector("#answerDetails");
const answerDetailsList = document.querySelector("#answerDetailsList");

let selectedFile = null;
let currentDocumentId = null;
let currentResponse = null;
let currentHistoryId = null;
let debugMode = window.localStorage.getItem("ontorag-debug-mode") === "true";

// Always start the demo with the project's recommended retrieval method.
document.querySelector('input[name="method"][value="hybrid_selective_ontology"]').checked = true;
applyMode();
loadActiveDocument();

function setFile(file) {
  if (!file) return;
  if (file.type !== "application/pdf" && !file.name.toLowerCase().endsWith(".pdf")) {
    showToast("Vui lòng chọn đúng tệp PDF.", true);
    return;
  }
  selectedFile = file;
  fileLabel.textContent = file.name;
  uploadButton.disabled = false;
}

pdfInput.addEventListener("change", () => setFile(pdfInput.files[0]));

["dragenter", "dragover"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("dragging");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragging");
  });
});

dropZone.addEventListener("drop", (event) => setFile(event.dataTransfer.files[0]));

uploadButton.addEventListener("click", async () => {
  if (!selectedFile) return;
  setLoading(uploadButton, true, "Đang lập chỉ mục");
  try {
    const response = await fetch("/documents", {
      method: "POST",
      headers: {
        "Content-Type": "application/pdf",
        "X-Filename": encodeURIComponent(selectedFile.name),
      },
      body: selectedFile,
    });
    const data = await parseResponse(response);
    currentDocumentId = data.document_id;
    clearAnswerState();
    setActiveDocument(data);
    uploadResult.innerHTML = `
      <strong>Đã lập chỉ mục thành công</strong>
      ${escapeHtml(data.filename)} · ${data.pages} trang · ${data.chunks} chunk<br />
      ${data.concept_links} liên kết concept được tạo.
    `;
    uploadResult.classList.remove("hidden");
    await loadHistory();
    showToast("Tài liệu đã sẵn sàng để tìm kiếm.");
  } catch (error) {
    showToast(error.message, true);
  } finally {
    setLoading(uploadButton, false, "Tạo chỉ mục tài liệu");
  }
});

searchForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const submitButton = searchForm.querySelector("button[type='submit']");
  const method = new FormData(searchForm).get("method");
  const query = question.value.trim();
  if (query.length < 2) return;

  setLoading(submitButton, true, "Đang truy hồi");
  try {
    const params = new URLSearchParams({ q: query, limit: "5", method });
    if (currentDocumentId) params.set("document_id", currentDocumentId);
    const response = await fetch(`/search?${params}`);
    const data = await parseResponse(response);
    renderResults(data);
  } catch (error) {
    showToast(error.message, true);
  } finally {
    setLoading(submitButton, false, "Tìm bằng chứng");
  }
});

agentButton.addEventListener("click", async () => {
  let query = question.value.trim();
  if (query.length < 2) {
    question.focus();
    showToast("Hãy nhập câu hỏi có ít nhất 2 ký tự.", true);
    return;
  }
  if (!currentDocumentId) {
    showToast("Hãy tạo chỉ mục cho một tệp PDF trước.", true);
    return;
  }

  questionReview.classList.add("hidden");
  setLoading(agentButton, true, "Đang kiểm tra câu hỏi");
  try {
    query = await reviewQuestionBeforeAsk(query);
    if (!query) return;
    showAgentLoading(query);
    setLoading(agentButton, true, "Agent đang kiểm tra");
    const payload = { question: query, limit: 5 };
    if (currentDocumentId) payload.document_id = currentDocumentId;
    const response = await fetch("/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (response.status === 404) {
      // A stale local server can still serve cached/new static files. Keep the
      // application usable and explain the compatibility fallback in debug mode.
      const fallback = await fetch("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      renderAgentAnswer(await parseResponse(fallback));
      showToast("Server cũ không hỗ trợ tiến trình trực tiếp; đã dùng chế độ tương thích.");
    } else {
      if (!response.ok) await parseResponse(response);
      await consumeAskStream(response);
      await loadHistory();
    }
  } catch (error) {
    renderAgentError(error.message);
    showToast(error.message, true);
  } finally {
    setLoading(agentButton, false, "Hỏi Answer Agent");
  }
});

async function reviewQuestionBeforeAsk(query) {
  const response = await fetch("/questions/review", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: query }),
  });
  if (response.status === 404) return query;
  const review = await parseResponse(response);
  if (!review.needs_confirmation) return query;
  return waitForQuestionConfirmation(review);
}

function waitForQuestionConfirmation(review) {
  questionReviewReason.textContent = review.reason;
  const suggestion = review.suggested_question;
  questionSuggestion.textContent = suggestion || "Hãy bổ sung phần còn thiếu rồi gửi lại câu hỏi.";
  questionSuggestion.classList.toggle("generic", !suggestion);
  acceptQuestionSuggestion.classList.toggle("hidden", !suggestion);
  questionReview.classList.remove("hidden");
  questionReview.scrollIntoView({ behavior: "smooth", block: "nearest" });

  return new Promise((resolve) => {
    acceptQuestionSuggestion.onclick = () => {
      question.value = suggestion;
      questionReview.classList.add("hidden");
      resolve(suggestion);
    };
    editQuestion.onclick = () => {
      questionReview.classList.add("hidden");
      question.focus();
      resolve(null);
    };
  });
}

question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    if (!agentButton.disabled) agentButton.click();
  }
});

modeToggle.addEventListener("click", () => {
  debugMode = !debugMode;
  window.localStorage.setItem("ontorag-debug-mode", String(debugMode));
  applyMode();
});

historyToggle.addEventListener("click", openHistory);
historyClose.addEventListener("click", closeHistory);
historyClear.addEventListener("click", clearHistory);
drawerBackdrop.addEventListener("click", closeHistory);

feedbackBar.addEventListener("click", async (event) => {
  const button = event.target.closest("button[data-rating]");
  if (!button || !currentHistoryId) return;
  feedbackBar.querySelectorAll("button").forEach((item) => item.classList.remove("selected"));
  button.classList.add("selected");
  try {
    const response = await fetch(`/history/${encodeURIComponent(currentHistoryId)}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rating: button.dataset.rating }),
    });
    await parseResponse(response);
    showToast("Đã lưu đánh giá của bạn.");
  } catch (error) {
    showToast(error.message, true);
  }
});

function showAgentLoading(query) {
  currentResponse = null;
  currentHistoryId = null;
  results.classList.add("hidden");
  agentAnswer.classList.remove("hidden", "refused");
  agentAnswer.classList.add("loading");
  emptyState.classList.add("hidden");
  feedbackBar.classList.add("hidden");
  agentStatus.textContent = "Đang xử lý câu hỏi mới";
  agentConfidence.textContent = "Đang làm việc";
  agentAnswerText.textContent = `“${query}”`;
  agentConcepts.replaceChildren();
  evidenceGateStatus.textContent = "Đang chờ";
  evidenceGateReason.textContent = "Kết quả của câu trước đã được xóa.";
  ontologyGateStatus.textContent = "Đang chờ";
  ontologyGateReason.textContent = "Đang chuẩn bị truy hồi tài liệu.";
  ontologyGateFeatures.replaceChildren();
  citationCount.textContent = "Đang xử lý";
  citationList.innerHTML = `<p class="no-citation">Nguồn kiểm chứng sẽ xuất hiện sau khi câu trả lời được xác minh.</p>`;
  agentTrace.replaceChildren();
  agentProgress.classList.remove("hidden");
  progressBar.style.width = "12%";
  progressSteps.innerHTML = `
    <li class="active">Tiếp nhận câu hỏi</li>
    <li>Truy hồi và xếp hạng bằng chứng</li>
    <li>Kiểm tra evidence và Ontology</li>
    <li>Sinh và xác minh câu trả lời</li>
  `;
  agentAnswer.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function consumeAskStream(response) {
  if (!response.body) throw new Error("Trình duyệt không hỗ trợ tiến trình trực tiếp.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";
    for (const line of lines) {
      if (!line.trim()) continue;
      const event = JSON.parse(line);
      if (event.type === "progress") updateProgress(event);
      if (event.type === "result") renderAgentAnswer(event.response);
      if (event.type === "error") throw new Error(event.detail);
    }
    if (done) break;
  }
}

function updateProgress(event) {
  progressBar.style.width = `${Math.min(100, Math.max(0, event.percent || 0))}%`;
  const stageIndex = {
    receive_question: 0,
    retrieval: 1,
    evidence_gate: 2,
    answer_generation: 3,
    claim_verification: 3,
  }[event.stage] ?? 0;
  [...progressSteps.children].forEach((item, index) => {
    item.classList.toggle("completed", index < stageIndex);
    item.classList.toggle("active", index === stageIndex);
  });
  const current = progressSteps.children[stageIndex];
  if (current && event.detail) current.title = event.detail;
}

function renderAgentError(message) {
  agentAnswer.classList.remove("loading");
  agentAnswer.classList.add("refused");
  agentProgress.classList.add("hidden");
  agentStatus.textContent = "Không thể xử lý câu hỏi";
  agentConfidence.textContent = "Lỗi hệ thống";
  agentAnswerText.textContent = message;
  citationCount.textContent = "0 nguồn";
  citationList.innerHTML = `<p class="no-citation">Hãy thử lại; nội dung câu hỏi vẫn được giữ nguyên.</p>`;
}

function renderAgentAnswer(data) {
  agentAnswer.classList.remove("hidden");
  emptyState.classList.add("hidden");
  agentAnswer.classList.remove("loading");
  agentProgress.classList.add("hidden");
  currentResponse = data;
  currentHistoryId = data.history_id || null;
  const answered = data.status === "answered";
  agentAnswer.classList.toggle("refused", !answered);
  agentStatus.textContent = answered ? "Đã trả lời có kiểm soát" : "Đã từ chối trả lời";
  agentConfidence.dataset.confidence = data.confidence;
  updateConfidenceLabel();
  agentAnswerText.textContent = data.answer;
  renderAnswerDetails(data);

  agentConcepts.replaceChildren();
  (data.query_concepts || []).forEach((concept) => {
    const tag = document.createElement("span");
    tag.textContent = concept;
    agentConcepts.append(tag);
  });
  if (data.expanded_query) {
    const expanded = document.createElement("small");
    expanded.textContent = `Truy vấn mở rộng: ${data.expanded_query}`;
    agentConcepts.append(expanded);
  }

  const evidenceStep = (data.trace || []).find((step) => step.name === "evidence_gate");
  const evidenceDeferred = evidenceStep?.status === "deferred";
  const evidenceAccepted = evidenceStep?.status === "accepted";
  setDecisionCard(
    evidenceGateCard,
    evidenceGateStatus,
    evidenceAccepted
      ? "Chấp nhận"
      : evidenceDeferred
        ? "Chuyển kiểm tra sâu"
        : "Từ chối",
    evidenceDeferred ? null : evidenceAccepted,
  );
  evidenceGateReason.textContent = evidenceStep?.detail || "Không có quyết định evidence gate.";

  const topEvidence = data.evidence?.[0];
  renderOntologyGate(topEvidence);
  renderCitations(data.citations || [], data.evidence || []);
  renderAgentTrace(data.trace || []);
  feedbackBar.classList.remove("hidden");
  feedbackBar.querySelectorAll("button").forEach((item) => item.classList.remove("selected"));
  agentAnswer.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderAnswerDetails(data) {
  answerDetailsList.replaceChildren();
  answerDetails.classList.add("hidden");
  answerDetails.open = false;
  if (data.status !== "answered") return;

  const citations = data.citations || [];
  const items = [];
  for (const evidence of data.evidence || []) {
    let text = String(evidence.text || "").trim();
    for (const citation of citations) {
      if (citation.chunk_id === evidence.chunk_id && citation.quote) {
        text = text.replace(citation.quote, " ");
      }
    }
    text = text.replace(/\s+/g, " ").trim();
    if (text.length < 60) continue;
    const key = text.toLocaleLowerCase();
    if (items.some((item) => item.key === key)) continue;
    items.push({ key, text: text.slice(0, 700), page: evidence.page, filename: evidence.filename });
    if (items.length === 2) break;
  }
  if (!items.length) return;

  items.forEach((item) => {
    const article = document.createElement("article");
    article.innerHTML = `<small>${escapeHtml(item.filename)} · trang ${item.page}</small><p>${escapeHtml(item.text)}</p>`;
    answerDetailsList.append(article);
  });
  answerDetails.classList.remove("hidden");
}

function confidenceLabel(value) {
  const score = Number(value || 0);
  if (score >= 0.8) return "Bằng chứng mạnh";
  if (score >= 0.5) return "Bằng chứng vừa";
  return "Chưa đủ bằng chứng";
}

function updateConfidenceLabel() {
  const value = Number(agentConfidence.dataset.confidence || 0);
  agentConfidence.textContent = debugMode
    ? `Độ mạnh bằng chứng ${formatPercent(value)}`
    : confidenceLabel(value);
}

function renderOntologyGate(evidence) {
  ontologyGateFeatures.replaceChildren();
  if (!evidence || evidence.ontology_gate_applied === null || evidence.ontology_gate_applied === undefined) {
    setDecisionCard(ontologyGateCard, ontologyGateStatus, "Không áp dụng", null);
    ontologyGateReason.textContent = evidence?.ontology_explanation || "Phương pháp truy hồi không sử dụng Selective Ontology gate.";
    return;
  }

  const applied = evidence.ontology_gate_applied;
  setDecisionCard(ontologyGateCard, ontologyGateStatus, applied ? "Đã bật" : "Không bật", applied);
  ontologyGateReason.textContent = evidence.ontology_explanation || (
    applied
      ? "Tín hiệu Ontology đạt điều kiện để tham gia re-ranking."
      : "Tín hiệu Ontology không đạt điều kiện; thứ hạng giữ theo retrieval nền."
  );
  Object.entries(evidence.ontology_gate_features || {}).forEach(([name, value]) => {
    const item = document.createElement("span");
    item.innerHTML = `${escapeHtml(featureLabel(name))}<b>${formatScore(value)}</b>`;
    ontologyGateFeatures.append(item);
  });
}

function setDecisionCard(card, statusElement, label, accepted) {
  card.classList.remove("accepted", "rejected", "neutral");
  card.classList.add(accepted === null ? "neutral" : accepted ? "accepted" : "rejected");
  statusElement.textContent = label;
}

function renderCitations(citations, evidence) {
  citationList.replaceChildren();
  citationCount.textContent = `${citations.length} citation`;
  if (!citations.length) {
    citationList.innerHTML = `<p class="no-citation">Không có citation vì Agent không tìm được claim đủ bằng chứng để trả lời.</p>`;
    return;
  }

  citations.forEach((citation, index) => {
    const source = evidence.find((item) => item.chunk_id === citation.chunk_id);
    const card = document.createElement("article");
    card.className = "citation-card";
    const pdfLink = source
      ? `<a href="/documents/${encodeURIComponent(source.document_id)}/pdf#page=${citation.page}" target="_blank" rel="noreferrer">Mở PDF · trang ${citation.page} ↗</a>`
      : `<span>Trang ${citation.page}</span>`;
    card.innerHTML = `
      <div class="citation-heading">
        <strong>[${index + 1}] ${escapeHtml(citation.filename)}</strong>
        ${pdfLink}
      </div>
      <blockquote>${escapeHtml(citation.quote)}</blockquote>
      <small>Chunk: ${escapeHtml(citation.chunk_id)}</small>
    `;
    if (source?.evidence_path?.length) {
      const path = document.createElement("div");
      path.className = "citation-path";
      path.innerHTML = renderEvidencePath(source.evidence_path);
      card.append(path);
    }
    citationList.append(card);
  });
}

function rdfLocalName(value) {
  const text = String(value ?? "");
  if (!/^https?:\/\//i.test(text)) return text;
  return text.includes("#") ? text.slice(text.lastIndexOf("#") + 1) : text.slice(text.lastIndexOf("/") + 1);
}

function rdfEntityLabel(value) {
  const name = rdfLocalName(value);
  const chunk = /:p(\d+):c(\d+)$/.exec(name);
  if (chunk && name.startsWith("result-chunk-")) return `Kết quả · Trang ${chunk[1]}, đoạn ${chunk[2]}`;
  if (chunk && name.startsWith("chunk-")) return `Bằng chứng · Trang ${chunk[1]}, đoạn ${chunk[2]}`;
  const entity = /^paper-entity-document-.+?-(Method|Model|Dataset|Metric|Value|Task)-(.+)$/.exec(name);
  const labels = {
    MeanReciprocalRank: "MRR (Mean Reciprocal Rank)",
    NormalizedDiscountedCumulativeGain: "nDCG",
    RetrievalAugmentedGeneration: "RAG",
    KeywordSearch: "Keyword Search",
    SemanticSearch: "Semantic Search",
    HybridSearch: "Hybrid Search",
    InformationRetrieval: "Information Retrieval",
    mrr: "MRR",
    ndcg: "nDCG",
    precision: "Precision",
    recall: "Recall",
  };
  if (entity) {
    const types = { Method: "Phương pháp", Model: "Mô hình", Dataset: "Tập dữ liệu", Metric: "Chỉ số", Value: "Giá trị", Task: "Tác vụ" };
    return `${types[entity[1]]}: ${labels[entity[2]] || entity[2].replaceAll("-", " ")}`;
  }
  return labels[name] || name.replace(/([a-z0-9])([A-Z])/g, "$1 $2").replaceAll("_", " ");
}

function rdfRelationLabel(value) {
  const name = rdfLocalName(value);
  return ({
    resultUsesMethod: "Sử dụng phương pháp",
    resultUsesModel: "Sử dụng mô hình",
    resultUsesDataset: "Sử dụng tập dữ liệu",
    measuredBy: "Được đo bằng",
    metricValue: "Có giá trị",
    hasEvidence: "Có bằng chứng",
    isEvidenceFor: "Là bằng chứng cho",
    hasResult: "Có kết quả",
    resultOf: "Kết quả của",
    mentionsConcept: "Đề cập khái niệm",
    narrower: "Có khái niệm con",
    broader: "Có khái niệm cha",
    related: "Liên quan đến",
    relatedTo: "Liên quan đến",
    hasSection: "Có mục",
    hasChunk: "Có đoạn",
  })[name] || name;
}

function renderEvidencePath(edges) {
  const rows = edges.map((edge) => `
    <tr>
      <td>${escapeHtml(rdfEntityLabel(edge.subject))}</td>
      <td><span class="path-relation">${escapeHtml(rdfRelationLabel(edge.predicate))}</span></td>
      <td>${escapeHtml(rdfEntityLabel(edge.object))}</td>
    </tr>`).join("");
  const raw = edges.map((edge) => `<li><code>${escapeHtml(edge.subject)} → ${escapeHtml(edge.predicate)} → ${escapeHtml(edge.object)}</code></li>`).join("");
  return `
    <div class="path-heading"><strong>Evidence path đã xác minh</strong><span>${edges.length} quan hệ</span></div>
    <div class="path-table-scroll">
      <table class="path-table">
        <thead><tr><th>Chủ thể</th><th>Quan hệ</th><th>Đối tượng</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    <details class="path-raw"><summary>Xem URI RDF gốc</summary><ol>${raw}</ol></details>`;
}

function renderAgentTrace(trace) {
  agentTrace.replaceChildren();
  trace.forEach((step) => {
    const item = document.createElement("li");
    item.className = step.status;
    item.innerHTML = `<b>${escapeHtml(stepLabel(step.name))}</b><span>${escapeHtml(step.detail)}</span>`;
    agentTrace.append(item);
  });
}

function renderResults(data) {
  resultList.replaceChildren();
  emptyState.classList.add("hidden");
  results.classList.remove("hidden");
  resultCount.textContent = data.results.length;
  activeMethod.textContent = methodLabel(data.method);

  const first = data.results[0];
  if (first?.query_concepts?.length) {
    const concepts = first.query_concepts.map(escapeHtml).join(", ");
    const expanded = first.expanded_query ? ` · Truy vấn mở rộng: ${escapeHtml(first.expanded_query)}` : "";
    ontologyStrip.innerHTML = `<b>Ontology nhận diện:</b> ${concepts}${expanded}`;
    ontologyStrip.classList.remove("hidden");
  } else {
    ontologyStrip.classList.add("hidden");
  }

  if (!data.results.length) {
    resultList.innerHTML = `<div class="empty-state"><h3>Chưa tìm thấy bằng chứng</h3><p>Hãy thử cách diễn đạt khác hoặc tải thêm tài liệu phù hợp.</p></div>`;
    return;
  }

  data.results.forEach((item, index) => {
    const card = resultTemplate.content.cloneNode(true);
    card.querySelector(".rank").textContent = index + 1;
    card.querySelector(".source").textContent = item.filename;
    card.querySelector(".page").textContent = `Trang ${item.page}`;
    card.querySelector(".score").textContent = `Điểm ${formatScore(item.score)}`;
    card.querySelector(".evidence").textContent = item.text;

    const conceptBox = card.querySelector(".concepts");
    (item.chunk_concepts || []).slice(0, 6).forEach((concept) => {
      const tag = document.createElement("span");
      tag.textContent = concept;
      conceptBox.append(tag);
    });

    card.querySelector(".score-grid").innerHTML = [
      ["BM25", item.bm25_score],
      ["Semantic", item.semantic_score],
      ["Ontology", item.ontology_score],
      ["Ontology confidence", item.ontology_confidence],
      ["Lambda hiệu dụng", item.effective_ontology_weight],
    ].map(([label, value]) => `<span>${label}<b>${formatScore(value)}</b></span>`).join("");

    const explanation = card.querySelector(".explanation");
    explanation.textContent = item.ontology_explanation || "Phương pháp này không sử dụng tín hiệu Ontology cho kết quả trên.";
    const pathBox = card.querySelector(".evidence-path");
    const path = item.evidence_path || [];
    if (path.length) {
      pathBox.innerHTML = renderEvidencePath(path);
    } else {
      pathBox.textContent = "Kết quả này không có evidence path từ Result Graph.";
    }
    resultList.append(card);
  });
}

async function loadActiveDocument() {
  try {
    const response = await fetch("/documents/active");
    if (response.status === 404) {
      clearActiveDocument();
      return;
    }
    const data = await parseResponse(response);
    currentDocumentId = data.document_id;
    setActiveDocument(data);
    await loadHistory();
  } catch (error) {
    clearActiveDocument();
    showToast(error.message, true);
  }
}

function setActiveDocument(data) {
  currentDocumentId = data.document_id;
  activeDocumentName.textContent = data.filename;
  activeDocumentMeta.textContent = `${data.pages} trang · ${data.chunks} đoạn · Sẵn sàng`;
  activeDocument.classList.remove("hidden");
  scopeLabel.textContent = `Đang hỏi trong: ${data.filename}`;
  agentButton.disabled = false;
}

function clearActiveDocument() {
  currentDocumentId = null;
  activeDocument.classList.add("hidden");
  scopeLabel.textContent = "Hãy tạo chỉ mục cho một tệp PDF trước.";
  agentButton.disabled = true;
  historyCount.textContent = "0";
  historyClear.disabled = true;
  historyList.innerHTML = "<p>Chưa có tài liệu đang hoạt động.</p>";
}

function clearAnswerState() {
  currentResponse = null;
  currentHistoryId = null;
  agentAnswer.classList.add("hidden");
  agentAnswer.classList.remove("loading", "refused");
  results.classList.add("hidden");
  emptyState.classList.remove("hidden");
  feedbackBar.classList.add("hidden");
  question.value = "";
  questionReview.classList.add("hidden");
  answerDetails.classList.add("hidden");
}

async function loadHistory() {
  historyClear.disabled = true;
  const documentId = currentDocumentId;
  if (!documentId) {
    historyCount.textContent = "0";
    historyList.innerHTML = "<p>Chưa có tài liệu đang hoạt động.</p>";
    return;
  }
  try {
    const response = await fetch(`/history?document_id=${encodeURIComponent(documentId)}&limit=30`);
    const data = await parseResponse(response);
    if (currentDocumentId !== documentId) return;
    historyCount.textContent = data.count;
    historyClear.disabled = !data.count;
    renderHistory(data.records || []);
  } catch (error) {
    historyList.innerHTML = `<p>${escapeHtml(error.message)}</p>`;
  }
}

async function clearHistory() {
  const documentId = currentDocumentId;
  if (!documentId || historyClear.disabled) return;
  if (agentButton.classList.contains("loading")) {
    showToast("Hãy chờ câu hỏi đang xử lý hoàn tất.", true);
    return;
  }
  if (!window.confirm("Xóa toàn bộ câu hỏi và đánh giá của tài liệu đang sử dụng?")) return;
  historyClear.disabled = true;
  try {
    const response = await fetch(`/history?document_id=${encodeURIComponent(documentId)}`, { method: "DELETE" });
    await parseResponse(response);
    if (currentDocumentId === documentId) {
      clearAnswerState();
      await loadHistory();
      closeHistory();
    }
    showToast("Đã xóa lịch sử tài liệu.");
  } catch (error) {
    showToast(error.message, true);
    await loadHistory();
  }
}

function renderHistory(records) {
  historyList.replaceChildren();
  if (!records.length) {
    historyList.innerHTML = "<p>Chưa có câu hỏi nào cho tài liệu này.</p>";
    return;
  }
  records.forEach((record) => {
    const item = document.createElement("button");
    const response = record.response;
    const answered = response?.status === "answered";
    item.type = "button";
    item.className = "history-item";
    item.innerHTML = `
      <span class="history-state ${answered ? "answered" : "refused"}">${answered ? "✓" : "–"}</span>
      <span><b>${escapeHtml(record.request.question)}</b><small>${answered ? "Đã trả lời" : "Không đủ bằng chứng"} · ${formatDuration(record.elapsed_ms)}</small></span>
    `;
    item.addEventListener("click", () => {
      question.value = record.request.question;
      renderAgentAnswer({ ...response, history_id: record.id });
      closeHistory();
    });
    historyList.append(item);
  });
}

function openHistory() {
  historyDrawer.classList.add("open");
  drawerBackdrop.classList.add("open");
  historyDrawer.setAttribute("aria-hidden", "false");
  loadHistory();
}

function closeHistory() {
  historyDrawer.classList.remove("open");
  drawerBackdrop.classList.remove("open");
  historyDrawer.setAttribute("aria-hidden", "true");
}

function applyMode() {
  document.body.classList.toggle("debug-mode", debugMode);
  modeToggle.setAttribute("aria-pressed", String(debugMode));
  modeToggle.querySelector("span").textContent = debugMode
    ? "Chế độ debug"
    : "Chế độ người dùng";
  if (agentConfidence.dataset.confidence !== undefined) updateConfidenceLabel();
}

function formatDuration(milliseconds) {
  const seconds = Math.max(0, Number(milliseconds || 0) / 1000);
  return seconds < 1 ? "<1 giây" : `${Math.round(seconds)} giây`;
}

async function parseResponse(response) {
  const data = await response.json();
  if (!response.ok) {
    const detail = data.detail;
    throw new Error(
      typeof detail === "string"
        ? detail
        : detail?.message || "Không thể xử lý yêu cầu."
    );
  }
  return data;
}

function setLoading(button, loading, text) {
  button.disabled = loading;
  button.classList.toggle("loading", loading);
  button.querySelector("span").textContent = text;
}

function formatScore(value) {
  if (value === null || value === undefined) return "—";
  return Number(value).toFixed(3);
}

function formatPercent(value) {
  return `${Math.round(Number(value || 0) * 100)}%`;
}

function featureLabel(name) {
  return {
    link_confidence: "Link confidence",
    relation_support: "Relation support",
    query_coverage: "Query coverage",
    ontology_score: "Ontology score",
  }[name] || name.replaceAll("_", " ");
}

function stepLabel(name) {
  return {
    receive_question: "1. Tiếp nhận câu hỏi",
    ontology_retrieval: "2. Truy hồi có Ontology",
    taxonomy_evidence: "2b. Gom evidence theo phân cấp",
    evidence_gate: "3. Kiểm tra bằng chứng",
    answer_generation: "4. Sinh câu trả lời",
    claim_repair: "5. Thu hẹp claim theo citation",
    claim_filter: "5. Loại claim thiếu bằng chứng",
    answer_support_check: "5. Kiểm tra hỗ trợ",
    claim_support_check: "5. Kiểm tra từng claim",
    answer_relevance: "6. Kiểm tra đúng trọng tâm câu hỏi",
    evidence_relevance: "6b. Kiểm tra citation đúng câu hỏi",
    citation_validation: "6. Xác thực citation",
  }[name] || name.replaceAll("_", " ");
}

function methodLabel(method) {
  return {
    bm25: "BM25",
    semantic: "Semantic",
    hybrid: "Hybrid · RRF",
    hybrid_ontology: "Hybrid + Ontology",
    hybrid_ontology_rerank: "Hybrid + Ontology cố định",
    hybrid_selective_ontology: "Hybrid + Selective Ontology",
    result_graph: "Result Graph",
    hybrid_result_graph: "Hybrid + Result Graph",
  }[method] || method;
}

function showToast(message, isError = false) {
  toast.textContent = message;
  toast.classList.toggle("error", isError);
  toast.classList.remove("hidden");
  window.clearTimeout(showToast.timeout);
  showToast.timeout = window.setTimeout(() => toast.classList.add("hidden"), 4200);
}

function escapeHtml(value) {
  const element = document.createElement("span");
  element.textContent = value ?? "";
  return element.innerHTML;
}
