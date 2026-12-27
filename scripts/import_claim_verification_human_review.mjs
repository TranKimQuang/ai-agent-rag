import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const repoRoot = path.resolve(import.meta.dirname, "..");
const evaluationDir = path.join(
  repoRoot,
  "evaluation",
  "qasper_claim_verification_independent_v2",
);
const defaultWorkbook = path.join(
  repoRoot,
  "outputs",
  "qasper_claim_verification_v2",
  "claim_verification_human_review_20_final.xlsx",
);
const workbookPath = path.resolve(process.argv[2] ?? defaultWorkbook);

const manifest = JSON.parse(
  await fs.readFile(path.join(evaluationDir, "manifest.json"), "utf8"),
);
const runtime = JSON.parse(
  await fs.readFile(path.join(evaluationDir, "runtime_pipeline_comparison.json"), "utf8"),
);
const runtimeById = new Map(runtime.cases.map((item) => [item.question_id, item]));

const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(workbookPath));
const sheet = workbook.worksheets.getItem("Chấm 20 câu");
if (sheet.isNullObject) throw new Error("Missing worksheet: Chấm 20 câu");
const matrix = sheet.getRange("A1:I21").values;
const headers = matrix[0].map((value) => String(value ?? "").trim());
const expectedHeaders = [
  "STT",
  "Câu hỏi",
  "Đáp án tham chiếu",
  "Hệ thống trả lời",
  "Citation nói gì?",
  "Câu trả lời đúng?",
  "Citation hỗ trợ?",
  "Nên trả lời hay từ chối?",
  "Ghi chú",
];
if (JSON.stringify(headers) !== JSON.stringify(expectedHeaders)) {
  throw new Error(`Unexpected worksheet headers: ${JSON.stringify(headers)}`);
}

const normalize = (value) => String(value ?? "").trim();
const allowed = {
  correctness: new Set(["Đúng", "Thiếu", "Sai", "Không chắc"]),
  citation: new Set(["Có", "Một phần", "Không", "Không chắc"]),
  decision: new Set(["Nên trả lời", "Nên từ chối", "Không chắc"]),
};
const errorCategoryByIndex = new Map([
  [1, "boolean_polarity_error"],
  [2, "boolean_polarity_error"],
  [5, "underspecified_answer"],
  [9, "wrong_entity_or_span"],
  [10, "underspecified_answer"],
  [11, "missing_evidence_reasonable_refusal"],
  [12, "wrong_count"],
  [13, "missing_evidence_reasonable_refusal"],
  [14, "underspecified_answer"],
  [15, "qasper_label_evidence_conflict"],
  [16, "ambiguous_baseline"],
  [17, "underspecified_answer"],
  [18, "qasper_label_evidence_conflict"],
  [19, "ambiguous_definition"],
  [20, "qasper_label_evidence_conflict"],
]);

const rows = matrix.slice(1).map((row, offset) => {
  const index = offset + 1;
  const selected = manifest.selected_cases[offset];
  if (!selected || Number(row[0]) !== index) {
    throw new Error(`Row order mismatch at worksheet row ${offset + 2}`);
  }
  const correctness = normalize(row[5]);
  const citationSupport = normalize(row[6]);
  const recommendedDecision = normalize(row[7]);
  if (!allowed.correctness.has(correctness)) {
    throw new Error(`Invalid correctness label at row ${offset + 2}: ${correctness}`);
  }
  if (!allowed.citation.has(citationSupport)) {
    throw new Error(`Invalid citation label at row ${offset + 2}: ${citationSupport}`);
  }
  if (!allowed.decision.has(recommendedDecision)) {
    throw new Error(`Invalid decision label at row ${offset + 2}: ${recommendedDecision}`);
  }
  const systemRefused = normalize(row[3]) === "Từ chối trả lời";
  const actualDecision = systemRefused ? "Từ chối" : "Trả lời";
  const decisionAppropriate =
    (actualDecision === "Trả lời" && recommendedDecision === "Nên trả lời") ||
    (actualDecision === "Từ chối" && recommendedDecision === "Nên từ chối");
  const runtimeCase = runtimeById.get(selected.question_id) ?? {};
  return {
    stt: index,
    question_id: selected.question_id,
    paper_id: selected.paper_id,
    expected_kind: selected.expected_kind,
    answer_type: selected.answer_type,
    question_vi: normalize(row[1]),
    reference_answer_vi: normalize(row[2]),
    system_answer_vi: normalize(row[3]),
    citation_summary_vi: normalize(row[4]),
    human_answer_correctness: correctness,
    human_citation_support: citationSupport,
    human_recommended_decision: recommendedDecision,
    system_actual_decision: actualDecision,
    decision_appropriate: decisionAppropriate,
    notes: normalize(row[8]),
    error_category: errorCategoryByIndex.get(index) ?? "correct_supported",
    automatic_answer_f1: runtimeCase.automatic_answer_f1_before_verification ?? null,
    automatic_evidence_f1: runtimeCase.automatic_evidence_f1_before_verification ?? null,
    whole_verifier_accepted: runtimeCase.whole_accepted ?? null,
    claim_verifier_accepted: runtimeCase.claim_accepted ?? null,
  };
});

const count = (key, value, subset = rows) => subset.filter((row) => row[key] === value).length;
const ratio = (numerator, denominator) => (denominator ? numerator / denominator : null);
const summarizeSubset = (subset) => {
  const total = subset.length;
  const correct = count("human_answer_correctness", "Đúng", subset);
  const incomplete = count("human_answer_correctness", "Thiếu", subset);
  const wrong = count("human_answer_correctness", "Sai", subset);
  const uncertain = count("human_answer_correctness", "Không chắc", subset);
  const citationDirect = count("human_citation_support", "Có", subset);
  const citationPartial = count("human_citation_support", "Một phần", subset);
  const citationNone = count("human_citation_support", "Không", subset);
  const citationUncertain = count("human_citation_support", "Không chắc", subset);
  const decisionAppropriate = subset.filter((row) => row.decision_appropriate).length;
  return {
    total,
    answer_correctness: {
      correct,
      incomplete,
      wrong,
      uncertain,
      strict_rate: ratio(correct, total),
      correct_or_incomplete_rate: ratio(correct + incomplete, total),
    },
    citation_support: {
      direct: citationDirect,
      partial: citationPartial,
      none: citationNone,
      uncertain: citationUncertain,
      direct_rate: ratio(citationDirect, total),
      direct_or_partial_rate: ratio(citationDirect + citationPartial, total),
    },
    decision_appropriateness: {
      appropriate: decisionAppropriate,
      inappropriate: total - decisionAppropriate,
      rate: ratio(decisionAppropriate, total),
    },
  };
};

const errorCategoryCounts = Object.fromEntries(
  [...new Set(rows.map((row) => row.error_category))]
    .sort()
    .map((category) => [category, count("error_category", category)]),
);
const summary = {
  protocol: manifest.protocol,
  review_source: path.basename(workbookPath),
  review_complete: true,
  reviewed_rows: rows.length,
  overall: summarizeSubset(rows),
  answerable: summarizeSubset(rows.filter((row) => row.expected_kind === "answerable")),
  qasper_unanswerable: summarizeSubset(
    rows.filter((row) => row.expected_kind === "unanswerable"),
  ),
  error_categories: errorCategoryCounts,
  interpretation: {
    correctness_and_citation_are_separate: true,
    qasper_unanswerable_labels_may_conflict_with_document_evidence: true,
    do_not_tune_on_this_locked_set: true,
  },
};

const csvHeaders = Object.keys(rows[0]);
const escapeCsv = (value) => {
  if (value === null || value === undefined) return "";
  return `"${String(value).replaceAll('"', '""')}"`;
};
const csv = [
  csvHeaders.map(escapeCsv).join(","),
  ...rows.map((row) => csvHeaders.map((header) => escapeCsv(row[header])).join(",")),
].join("\n");

await fs.writeFile(path.join(evaluationDir, "human_review_final.csv"), `\uFEFF${csv}\n`, "utf8");
await fs.writeFile(
  path.join(evaluationDir, "human_review_final.json"),
  `${JSON.stringify({ summary, rows }, null, 2)}\n`,
  "utf8",
);

const pct = (value) => `${(value * 100).toFixed(1)}%`;
const markdown = `# Kết quả chấm thủ công trên tập QASPER độc lập

## Phạm vi

- 20 câu thuộc 20 paper, được khóa trước khi chạy mô hình.
- Ba tiêu chí được chấm riêng: đúng nội dung, citation hỗ trợ và quyết định trả lời/từ chối.
- Không dùng tập này để điều chỉnh ngưỡng hoặc chọn lại câu hỏi.

## Kết quả chính

| Chỉ số | Số câu | Tỷ lệ |
|---|---:|---:|
| Câu trả lời đúng | ${summary.overall.answer_correctness.correct}/${summary.overall.total} | ${pct(summary.overall.answer_correctness.strict_rate)} |
| Đúng hoặc thiếu một phần | ${summary.overall.answer_correctness.correct + summary.overall.answer_correctness.incomplete}/${summary.overall.total} | ${pct(summary.overall.answer_correctness.correct_or_incomplete_rate)} |
| Citation hỗ trợ trực tiếp | ${summary.overall.citation_support.direct}/${summary.overall.total} | ${pct(summary.overall.citation_support.direct_rate)} |
| Citation hỗ trợ trực tiếp hoặc một phần | ${summary.overall.citation_support.direct + summary.overall.citation_support.partial}/${summary.overall.total} | ${pct(summary.overall.citation_support.direct_or_partial_rate)} |
| Quyết định trả lời/từ chối phù hợp | ${summary.overall.decision_appropriateness.appropriate}/${summary.overall.total} | ${pct(summary.overall.decision_appropriateness.rate)} |

## Theo loại câu

| Nhóm | Đúng nội dung | Citation trực tiếp | Quyết định phù hợp |
|---|---:|---:|---:|
| Answerable (${summary.answerable.total}) | ${pct(summary.answerable.answer_correctness.strict_rate)} | ${pct(summary.answerable.citation_support.direct_rate)} | ${pct(summary.answerable.decision_appropriateness.rate)} |
| QASPER unanswerable (${summary.qasper_unanswerable.total}) | ${pct(summary.qasper_unanswerable.answer_correctness.strict_rate)} | ${pct(summary.qasper_unanswerable.citation_support.direct_rate)} | ${pct(summary.qasper_unanswerable.decision_appropriateness.rate)} |

## Nhóm lỗi đại diện

- Sai cực tính boolean: câu 1 và 2.
- Trích sai thực thể hoặc đếm sai: câu 9 và 12.
- Câu trả lời quá chung hoặc thiếu nội dung: câu 5, 10, 14 và 17.
- Retrieval không đưa đủ số liệu nhưng hệ thống từ chối hợp lý: câu 11 và 13.
- Nhãn QASPER unanswerable xung đột với evidence thực tế: câu 15, 18 và 20.
- Câu hỏi/định nghĩa còn mơ hồ: câu 16 và 19.

## Kết luận

Kết quả cho thấy nút thắt không chỉ nằm ở verifier. Lỗi còn đến từ retrieval thiếu evidence, trích sai thực thể hoặc số lượng và câu trả lời quá chung. Claim-level verifier giúp kiểm tra citation theo từng claim, nhưng không tự bảo đảm câu trả lời đúng trọng tâm. Vì vậy báo cáo cần trình bày riêng ba tiêu chí trên và không tuyên bố verifier đã giải quyết toàn bộ chất lượng Answer Agent.
`;
await fs.writeFile(path.join(evaluationDir, "HUMAN_REVIEW_SUMMARY.md"), markdown, "utf8");

console.log(JSON.stringify(summary, null, 2));
