import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const repoRoot = path.resolve(import.meta.dirname, "..");
const evaluationDir = path.join(
  repoRoot,
  "evaluation",
  "qasper_claim_verification_independent_v2",
);
const outputDir = path.join(repoRoot, "outputs", "qasper_claim_verification_v2");
const workbookPath = path.join(outputDir, "claim_verification_human_review_20_simple.xlsx");
const csvPath = path.join(evaluationDir, "human_review_20.csv");
const reportPath = path.join(evaluationDir, "CLAIM_VERIFICATION_COMPARISON.md");

const readJson = async (filename) =>
  JSON.parse(await fs.readFile(path.join(evaluationDir, filename), "utf8"));

const manifest = await readJson("manifest.json");
const frozen = await readJson("verifier_isolation_frozen.json");
const runtime = await readJson("runtime_pipeline_comparison.json");
const endToEnd = await readJson(
  "frozen_base/qasper_answer_evaluation_20261222T045134Z.json",
);
const rawComparison = await readJson("verifier_isolation_comparison.json");

const translations = {
  "4b624064332072102ea674254d7098038edad572": "Người tham gia có hành xử ngoài dự kiến không?",
  "2ea382c676e418edd5327998e076a8c445d007a5": "Nghiên cứu có thực hiện đánh giá bởi con người không?",
  "9508e9ec675b6512854e830fa89fa6a747b520c5": "Họ có sử dụng cơ chế attention không?",
  "aa1f605619b2487cc914fc2594c8efe2598d8555": "Việc gán nhãn có được thực hiện thủ công không?",
  "281cb27cfa0eea12180fd82ae33035945476609e": "Họ học chung nội dung gì?",
  "11ed8c4d98a4e8994990edba54319efe9c6745f2": "Họ sử dụng những cơ sở tri thức nào?",
  "d8cecea477dfc5163dca6e2078a2fe6bc94ce09f": "Họ dùng chỉ số nào để đánh giá?",
  "f52ec4d68de91dba66668f0affc198706949ff90": "Những mối tương quan đáng chú ý nào khác được quan sát?",
  "7bc993b32484d6ae3c86d0b351a68e59fd2757a5": "Họ nghiên cứu ngôn ngữ nào?",
  "1c68d18b4b65c4d75dc199d2043079490f6310f8": "Hai tác vụ con của PharmaCoNER là gì?",
  "94bee0c58976b58b4fef9e0adf6856fe917232e5": "Switchboard-2000 lớn hơn Switchboard-300 bao nhiêu?",
  "b2254f9dd0e416ee37b577cef75ffa36cbcb8293": "Họ thu thập dữ liệu từ bao nhiêu miền ontology?",
  "e1b36927114969f3b759cba056cfb3756de474e4": "Phản hồi ngữ âm cải thiện hệ thống tốt nhất trước đó bao nhiêu?",
  "f4e17b14318b9f67d60a8a2dad1f6b506a10ab36": "Mô hình sinh được đánh giá như thế nào?",
  "ed4fb6bce855ca932548689e45fde21f26a71035": "Coattention là gì?",
  "762f2527f85c3ae6bbdf1f331311930ef1e1fa51": "Baseline là gì?",
  "3996438cef34eb7bedaa6745b190c69553cf246b": "Chỉ số LAS là gì?",
  "351510da69ab6879df5ff5c7c5f49a8a7aea4632": "Những ngôn ngữ nào được khảo sát?",
  "8ec2ca6c7f60c46eedac1fe0530b5c4448800fec": "Facet là gì?",
  "5bb96b255dab3e47a8a68b1ffd7142d0e21ebe2a": "Tính chủ quan của tweet được đo như thế nào?",
};

const referenceVi = {
  "4b624064332072102ea674254d7098038edad572": "Không",
  "2ea382c676e418edd5327998e076a8c445d007a5": "Không",
  "9508e9ec675b6512854e830fa89fa6a747b520c5": "Có",
  "aa1f605619b2487cc914fc2594c8efe2598d8555": "Có",
  "281cb27cfa0eea12180fd82ae33035945476609e": "Các quan hệ",
  "11ed8c4d98a4e8994990edba54319efe9c6745f2": "NELL",
  "d8cecea477dfc5163dca6e2078a2fe6bc94ce09f": "Độ chính xác (accuracy)",
  "f52ec4d68de91dba66668f0affc198706949ff90": "Mối tương quan Phụ nữ–Yoga",
  "7bc993b32484d6ae3c86d0b351a68e59fd2757a5": "Tiếng Tây Ban Nha",
  "1c68d18b4b65c4d75dc199d2043079490f6310f8": "Nhận dạng thực thể kèm vị trí và lập chỉ mục khái niệm",
  "94bee0c58976b58b4fef9e0adf6856fe917232e5": "Switchboard-2000 có thêm 1.700 giờ dữ liệu lời nói",
  "b2254f9dd0e416ee37b577cef75ffa36cbcb8293": "5 miền: phần mềm, đồ vật, động vật hoang dã châu Phi, y tế và kiểu dữ liệu",
  "e1b36927114969f3b759cba056cfb3756de474e4": "AECNN-T tăng 2,1 điểm và AECNN-T-SM tăng 0,9 điểm",
  "f4e17b14318b9f67d60a8a2dad1f6b506a10ab36": "So sánh BLEU của mô hình có và không có attention",
  "ed4fb6bce855ca932548689e45fde21f26a71035": "QASPER ghi nhận: không có đáp án",
  "762f2527f85c3ae6bbdf1f331311930ef1e1fa51": "QASPER ghi nhận: không có đáp án",
  "3996438cef34eb7bedaa6745b190c69553cf246b": "QASPER ghi nhận: không có đáp án",
  "351510da69ab6879df5ff5c7c5f49a8a7aea4632": "QASPER ghi nhận: không có đáp án",
  "8ec2ca6c7f60c46eedac1fe0530b5c4448800fec": "QASPER ghi nhận: không có đáp án",
  "5bb96b255dab3e47a8a68b1ffd7142d0e21ebe2a": "QASPER ghi nhận: không có đáp án",
};

const systemAnswerVi = {
  "4b624064332072102ea674254d7098038edad572": "Có",
  "2ea382c676e418edd5327998e076a8c445d007a5": "Có",
  "9508e9ec675b6512854e830fa89fa6a747b520c5": "Có",
  "aa1f605619b2487cc914fc2594c8efe2598d8555": "Có",
  "281cb27cfa0eea12180fd82ae33035945476609e": "Học chung",
  "11ed8c4d98a4e8994990edba54319efe9c6745f2": "NELL",
  "d8cecea477dfc5163dca6e2078a2fe6bc94ce09f": "Độ chính xác",
  "f52ec4d68de91dba66668f0affc198706949ff90": "Yoga–ăn chay và Phụ nữ–Yoga",
  "7bc993b32484d6ae3c86d0b351a68e59fd2757a5": "Tiếng Anh",
  "1c68d18b4b65c4d75dc199d2043079490f6310f8": "Tác vụ con 1 và tác vụ con 2",
  "94bee0c58976b58b4fef9e0adf6856fe917232e5": "Từ chối trả lời",
  "b2254f9dd0e416ee37b577cef75ffa36cbcb8293": "3 miền",
  "e1b36927114969f3b759cba056cfb3756de474e4": "Từ chối trả lời",
  "f4e17b14318b9f67d60a8a2dad1f6b506a10ab36": "Dùng BLEU trên tập development/test và kiểm tra thủ công một số câu",
  "ed4fb6bce855ca932548689e45fde21f26a71035": "Coattention là mã hóa phụ thuộc lẫn nhau giữa tài liệu hỗ trợ và câu hỏi",
  "762f2527f85c3ae6bbdf1f331311930ef1e1fa51": "V-CNN-LSTM",
  "3996438cef34eb7bedaa6745b190c69553cf246b": "LAS; điểm LAS",
  "351510da69ab6879df5ff5c7c5f49a8a7aea4632": "Tiếng Anh và tiếng Tây Ban Nha",
  "8ec2ca6c7f60c46eedac1fe0530b5c4448800fec": "Tập câu tối thiểu trong tài liệu thể hiện ý nghĩa của một facet",
  "5bb96b255dab3e47a8a68b1ffd7142d0e21ebe2a": "Dùng hàm TextBlob cho điểm chủ quan từ 0 đến 1",
};

const evidenceVi = {
  "4b624064332072102ea674254d7098038edad572": "Đoạn trích nói hành vi thay đổi theo điều kiện che khuất, nhưng không nói trực tiếp là ‘ngoài dự kiến’.",
  "2ea382c676e418edd5327998e076a8c445d007a5": "Đoạn trích chỉ mô tả cách tính BLEU, không xác nhận có đánh giá bởi con người.",
  "9508e9ec675b6512854e830fa89fa6a747b520c5": "Đoạn trích nói rõ mô hình seq2seq có sử dụng attention.",
  "aa1f605619b2487cc914fc2594c8efe2598d8555": "Đoạn trích mô tả quy trình người gán nhãn đọc hội thoại và chọn nút cha cho từng phát ngôn.",
  "281cb27cfa0eea12180fd82ae33035945476609e": "Đoạn trích nói rõ các quan hệ được học chung trong RDN.",
  "11ed8c4d98a4e8994990edba54319efe9c6745f2": "Đoạn trích nêu trực tiếp cơ sở tri thức NELL.",
  "d8cecea477dfc5163dca6e2078a2fe6bc94ce09f": "Đoạn trích nói mô hình được đánh giá bằng accuracy.",
  "f52ec4d68de91dba66668f0affc198706949ff90": "Đoạn trích nêu cả Yoga–ăn chay và Phụ nữ–Yoga.",
  "7bc993b32484d6ae3c86d0b351a68e59fd2757a5": "Dữ liệu là lời nói tiếng Tây Ban Nha, đi kèm bản dịch tiếng Anh.",
  "1c68d18b4b65c4d75dc199d2043079490f6310f8": "Đoạn trích giải thích tác vụ 1 là nhận dạng/ánh xạ vị trí; tác vụ 2 là lập chỉ mục khái niệm.",
  "94bee0c58976b58b4fef9e0adf6856fe917232e5": "Đoạn trích đang dùng chỉ cho biết Switchboard-300 có 300 giờ, chưa nêu Switchboard-2000.",
  "b2254f9dd0e416ee37b577cef75ffa36cbcb8293": "Đoạn trích liệt kê năm ontology khác nhau, nên hỗ trợ đáp án 5 miền.",
  "e1b36927114969f3b759cba056cfb3756de474e4": "Đoạn trích nói có cải thiện, nhưng phần hiển thị chưa nêu trực tiếp hai con số 2,1 và 0,9.",
  "f4e17b14318b9f67d60a8a2dad1f6b506a10ab36": "Đoạn trích nêu BLEU trên development/test và đánh giá thủ công 100 câu.",
  "ed4fb6bce855ca932548689e45fde21f26a71035": "Đoạn trích thực tế định nghĩa trực tiếp coattention dù nhãn QASPER ghi không có đáp án.",
  "762f2527f85c3ae6bbdf1f331311930ef1e1fa51": "Đoạn trích nêu V-CNN-LSTM là một mô hình, nhưng không gọi rõ nó là baseline.",
  "3996438cef34eb7bedaa6745b190c69553cf246b": "Đoạn trích báo mức cải thiện theo LAS, nhưng không giải thích LAS là chỉ số gì.",
  "351510da69ab6879df5ff5c7c5f49a8a7aea4632": "Đoạn trích so sánh cách hiểu từ chỉ thời gian trong tiếng Anh và tiếng Tây Ban Nha.",
  "8ec2ca6c7f60c46eedac1fe0530b5c4448800fec": "Đoạn trích nói về độ phủ facet và support group, chưa đưa ra định nghĩa trực tiếp rõ ràng.",
  "5bb96b255dab3e47a8a68b1ffd7142d0e21ebe2a": "Đoạn trích nói TextBlob cung cấp mức độ chủ quan của tweet; thang điểm chi tiết nằm ở phần tiếp theo.",
};

const frozenById = new Map(frozen.cases.map((item) => [item.question_id, item]));
const runtimeById = new Map(runtime.cases.map((item) => [item.question_id, item]));

const boolText = (value) => {
  if (value === true) return "Chấp nhận";
  if (value === false) return "Từ chối";
  return "Không chạy";
};

const clip = (value, maxLength = 900) => {
  const text = String(value ?? "").replace(/\s+/g, " ").trim();
  return text.length <= maxLength ? text : `${text.slice(0, maxLength - 1)}…`;
};

const records = manifest.selected_cases.map((selected, index) => {
  const frozenCase = frozenById.get(selected.question_id);
  const runtimeCase = runtimeById.get(selected.question_id) ?? {};
  const evidence = frozenCase?.generation_evidence ?? [];
  const evidenceText = evidence
    .map((item, evidenceIndex) =>
      `[${evidenceIndex + 1}] trang ${item.page ?? "?"}: ${clip(item.text, 700)}`,
    )
    .join("\n");
  const pipeline = runtimeCase.claim_pipeline ?? {};
  const verifierPath = runtimeCase.status
    ? "Không chạy vì mô hình sinh từ chối"
    : `verbatim=${pipeline.verbatim_fast_path ?? 0}; NLI=${pipeline.nli_fast_path ?? 0}; LLM=${pipeline.llm_verified ?? 0}`;
  return {
    stt: index + 1,
    questionId: selected.question_id,
    paperId: selected.paper_id,
    expectedKind: selected.expected_kind === "answerable" ? "Có đáp án" : "Không có đáp án theo QASPER",
    answerType: selected.answer_type,
    questionEn: selected.question,
    questionVi: translations[selected.question_id] ?? "",
    referenceAnswer: selected.reference_answer,
    frozenAnswer: runtimeCase.frozen_answer_text ?? (frozenCase?.prediction || "Mô hình sinh từ chối"),
    evidencePolicy: frozenCase?.evidence_policy ?? "",
    evidenceText,
    wholeDecision: boolText(runtimeCase.whole_accepted),
    claimDecision: boolText(runtimeCase.claim_accepted),
    verifierPath,
    answerF1: runtimeCase.automatic_answer_f1_before_verification ?? frozenCase?.answer_f1 ?? null,
    evidenceF1: runtimeCase.automatic_evidence_f1_before_verification ?? frozenCase?.evidence_f1 ?? null,
    wholeSeconds: runtimeCase.whole_elapsed_seconds ?? null,
    claimSeconds: runtimeCase.claim_elapsed_seconds ?? null,
  };
});

const escapeCsv = (value) => `"${String(value ?? "").replaceAll('"', '""')}"`;
const csvHeaders = [
  "stt", "question_id", "paper_id", "expected_kind", "answer_type", "question_en",
  "question_vi", "reference_answer", "frozen_answer", "evidence", "whole_decision",
  "claim_decision", "verifier_path", "answer_f1", "evidence_f1",
  "human_answer_correctness", "human_citation_support", "human_answer_or_refusal_decision", "notes",
];
const csvRows = records.map((row) => [
  row.stt, row.questionId, row.paperId, row.expectedKind, row.answerType, row.questionEn,
  row.questionVi, row.referenceAnswer, row.frozenAnswer, row.evidenceText, row.wholeDecision,
  row.claimDecision, row.verifierPath, row.answerF1, row.evidenceF1, "", "", "", "",
]);
await fs.writeFile(
  csvPath,
  `\uFEFF${csvHeaders.map(escapeCsv).join(",")}\n${csvRows.map((row) => row.map(escapeCsv).join(",")).join("\n")}\n`,
  "utf8",
);

const report = `# So sánh kiểm chứng whole-answer và claim-level trên tập QASPER độc lập

## Thiết kế

- Tập đánh giá được khóa trước khi chạy mô hình: 20 câu thuộc 20 paper, không trùng paper với các artifact đánh giá đã có.
- Phân bố: 4 câu boolean, 5 câu extractive, 5 câu abstractive và 6 câu được QASPER gắn nhãn unanswerable.
- Nguồn: AllenAI QASPER, revision \`${manifest.source_revision}\`, SHA-256 \`${manifest.source_sha256}\`.
- Không thay đổi ngưỡng hoặc chọn lại câu dựa trên kết quả của tập này.

## Kết quả end-to-end

| Chỉ số | Kết quả |
|---|---:|
| Câu hỏi | ${endToEnd.summary.questions} |
| Câu answerable được trả lời | ${endToEnd.summary.answerable_answered}/${endToEnd.summary.answerable_questions} |
| Câu unanswerable bị từ chối | ${endToEnd.summary.unanswerable_refused}/${endToEnd.summary.unanswerable_questions} |
| Answer F1 toàn bộ | ${endToEnd.summary.answer_f1.toFixed(3)} |
| Evidence F1 toàn bộ | ${endToEnd.summary.evidence_f1.toFixed(3)} |
| Thời gian trung bình | ${endToEnd.summary.mean_elapsed_seconds.toFixed(2)} giây |

Chỉ 5/20 câu đi tới bước so sánh verifier. Vì vậy, thí nghiệm end-to-end cho thấy retrieval và Evidence Gate vẫn là nút thắt trước verifier.

## So sánh verifier trên câu trả lời đã khóa

Để tách lỗi verifier khỏi lỗi retrieval, cùng 20 câu được chạy trong cấu hình kiểm soát: câu answerable dùng evidence chuẩn QASPER; câu unanswerable dùng distractor cùng paper. Câu trả lời được sinh một lần rồi giữ nguyên cho cả hai verifier.

| Chỉ số | Whole-answer | Claim-level runtime |
|---|---:|---:|
| Câu được kiểm tra | ${runtime.summary.generated_and_verified} | ${runtime.summary.generated_and_verified} |
| Chấp nhận | ${runtime.summary.whole_accepted} | ${runtime.summary.claim_accepted} |
| Thời gian trung bình | ${runtime.summary.mean_whole_elapsed_seconds.toFixed(2)} giây | ${runtime.summary.mean_claim_elapsed_seconds.toFixed(2)} giây |
| Thời gian trung vị | ${runtime.summary.median_whole_elapsed_seconds.toFixed(2)} giây | ${runtime.summary.median_claim_elapsed_seconds.toFixed(2)} giây |

Claim-level runtime dùng ${runtime.summary.verbatim_fast_path_claims} claim qua fast path khớp nguyên văn, ${runtime.summary.nli_fast_path_claims} claim qua NLI và ${runtime.summary.llm_verified_claims} claim qua LLM. Hai verifier đồng ý ở ${runtime.summary.decisions_agree}/${runtime.summary.generated_and_verified} trường hợp.

Kết quả raw claim verifier (${rawComparison.summary.claim_accepted}/${rawComparison.summary.generated_and_verified} chấp nhận) chỉ là chẩn đoán. Nó không đại diện cho runtime vì bỏ qua fast path và NLI của ứng dụng.

## Cách diễn giải

- “Verifier chấp nhận” chỉ cho biết citation hỗ trợ claim, không chứng minh câu trả lời đúng trọng tâm hoặc đầy đủ.
- Một số câu QASPER gắn nhãn unanswerable vẫn có đoạn văn cùng paper chứa câu trả lời trực tiếp. Vì vậy không thể coi mọi câu claim-level chấp nhận trong nhóm này là false positive.
- Claim-level giữ được nhiều claim khớp nguyên văn hơn whole-answer, nhưng cũng có thể giữ câu trả lời thiếu hoặc lệch trọng tâm như “Joint learning” hay “subtask 1/subtask 2”. Các guard kiểm tra đúng trọng tâm vẫn cần được đánh giá riêng.
- Bảng chấm con người tách ba tiêu chí: đúng nội dung, citation hỗ trợ và quyết định trả lời/từ chối. Không dùng Answer F1 thay cho ba tiêu chí này.

## Kết luận tạm thời

Claim-level runtime có lợi về khả năng giữ lại claim được citation hỗ trợ và nhiều trường hợp được xử lý bằng fast path. Tuy nhiên, chưa thể kết luận nó tốt hơn về chất lượng câu trả lời nếu chưa hoàn tất chấm thủ công. Không tiếp tục tinh chỉnh trên tập 20 câu đã khóa này.
`;
await fs.writeFile(reportPath, report, "utf8");

await fs.mkdir(outputDir, { recursive: true });
const workbook = Workbook.create({ defaultFont: "Arial" });
const guideSheet = workbook.worksheets.add("Hướng dẫn");
const reviewSheet = workbook.worksheets.add("Chấm 20 câu");

const fontName = "Arial";
const darkGreen = "#28604F";
const paleGreen = "#E8F3EE";
const paleAmber = "#FFF4D6";
const paleBlue = "#EAF2FA";
const paleRed = "#FDE8E4";

for (const sheet of [guideSheet, reviewSheet]) sheet.showGridLines = false;

guideSheet.getRange("A1:F1").merge();
guideSheet.getRange("A1").values = [["Cách chấm nhanh"]];
guideSheet.getRange("A1:F1").format = {
  fill: darkGreen,
  font: { name: fontName, size: 16, bold: true, color: "#FFFFFF" },
  verticalAlignment: "center",
};
guideSheet.getRange("A1:F1").format.rowHeight = 34;
guideSheet.getRange("A3:F3").merge();
guideSheet.getRange("A3").values = [[
  "Mỗi dòng chỉ cần đọc bốn ô đầu, sau đó chọn ba ô màu vàng. Không cần hiểu F1, verifier hay thuật toán.",
]];
guideSheet.getRange("A3:F3").format = {
  fill: paleGreen,
  font: { name: fontName, size: 11, color: "#21483C" },
  wrapText: true,
  verticalAlignment: "center",
};
guideSheet.getRange("A3:F3").format.rowHeight = 40;
guideSheet.getRange("A5:B8").values = [
  ["Ô cần chấm", "Cách chọn"],
  ["Câu trả lời đúng?", "So với đáp án tham chiếu. Chọn Đúng, Thiếu, Sai hoặc Không chắc."],
  ["Citation hỗ trợ?", "Đọc ô ‘Citation nói gì?’. Chọn Có, Một phần, Không hoặc Không chắc."],
  ["Nên trả lời hay từ chối?", "Nếu tài liệu đủ thông tin thì Nên trả lời; nếu không đủ thì Nên từ chối."],
];
guideSheet.getRange("A5:B5").format = {
  fill: darkGreen,
  font: { name: fontName, size: 11, bold: true, color: "#FFFFFF" },
};
guideSheet.getRange("A6:B8").format = {
  font: { name: fontName, size: 11 },
  wrapText: true,
  verticalAlignment: "center",
};
guideSheet.getRange("A10:F10").merge();
guideSheet.getRange("A10").values = [["Ví dụ"]];
guideSheet.getRange("A10:F10").format = {
  fill: paleBlue,
  font: { name: fontName, size: 11, bold: true, color: "#244A70" },
};
guideSheet.getRange("A11:F13").merge();
guideSheet.getRange("A11").values = [[
  "Câu hỏi: Họ có dùng attention không? Đáp án tham chiếu: Có. Hệ thống trả lời: Có. Citation nói rõ mô hình dùng attention. Khi đó chọn: Đúng / Có / Nên trả lời.",
]];
guideSheet.getRange("A11:F13").format = {
  fill: "#F7FAFC",
  font: { name: fontName, size: 11 },
  wrapText: true,
  verticalAlignment: "center",
};
guideSheet.getRange("A15:F17").merge();
guideSheet.getRange("A15").values = [[
  "Lưu ý: một số câu được QASPER ghi ‘không có đáp án’ nhưng citation thực tế vẫn chứa thông tin. Khi gặp trường hợp này, chấm theo citation đang hiển thị và ghi chú ngắn.",
]];
guideSheet.getRange("A15:F17").format = {
  fill: paleAmber,
  font: { name: fontName, size: 11, color: "#654A00" },
  wrapText: true,
  verticalAlignment: "center",
};
guideSheet.getRange("A:A").format.columnWidth = 24;
guideSheet.getRange("B:B").format.columnWidth = 78;
guideSheet.getRange("C:F").format.columnWidth = 10;
guideSheet.getRange("A6:B8").format.rowHeight = 42;

const simpleHeaders = [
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
const simpleRows = records.map((row) => [
  row.stt,
  translations[row.questionId] ?? row.questionVi,
  referenceVi[row.questionId] ?? row.referenceAnswer,
  systemAnswerVi[row.questionId] ?? row.frozenAnswer,
  evidenceVi[row.questionId] ?? "",
  "",
  "",
  "",
  "",
]);
reviewSheet.getRange("A1:I1").values = [simpleHeaders];
reviewSheet.getRangeByIndexes(1, 0, simpleRows.length, simpleHeaders.length).values = simpleRows;
const simpleTable = reviewSheet.tables.add(`A1:I${simpleRows.length + 1}`, true, "SimpleHumanReview20");
simpleTable.showFilterButton = true;
simpleTable.showBandedRows = true;
reviewSheet.getRange(`A1:I${simpleRows.length + 1}`).format.font = { name: fontName, size: 11 };
reviewSheet.getRange("A1:I1").format = {
  fill: darkGreen,
  font: { name: fontName, size: 11, bold: true, color: "#FFFFFF" },
  wrapText: true,
  horizontalAlignment: "center",
  verticalAlignment: "center",
};
reviewSheet.getRange("A1:I1").format.rowHeight = 44;
reviewSheet.getRange(`A2:I${simpleRows.length + 1}`).format = {
  font: { name: fontName, size: 11 },
  wrapText: true,
  verticalAlignment: "top",
};
reviewSheet.getRange(`F2:I${simpleRows.length + 1}`).format.fill = paleAmber;
reviewSheet.getRange(`F2:F${simpleRows.length + 1}`).dataValidation = {
  rule: { type: "list", values: ["Đúng", "Thiếu", "Sai", "Không chắc"] },
};
reviewSheet.getRange(`G2:G${simpleRows.length + 1}`).dataValidation = {
  rule: { type: "list", values: ["Có", "Một phần", "Không", "Không chắc"] },
};
reviewSheet.getRange(`H2:H${simpleRows.length + 1}`).dataValidation = {
  rule: { type: "list", values: ["Nên trả lời", "Nên từ chối", "Không chắc"] },
};
reviewSheet.getRange(`F2:H${simpleRows.length + 1}`).conditionalFormats.add("containsText", {
  text: "Sai",
  format: { fill: paleRed, font: { color: "#991B1B", bold: true } },
});
reviewSheet.getRange(`F2:H${simpleRows.length + 1}`).conditionalFormats.add("containsText", {
  text: "Đúng",
  format: { fill: paleGreen, font: { color: "#166534", bold: true } },
});

const simpleWidths = [6, 32, 30, 30, 48, 18, 18, 24, 30];
simpleWidths.forEach((width, index) => {
  reviewSheet.getRangeByIndexes(0, index, simpleRows.length + 1, 1).format.columnWidth = width;
});
reviewSheet.getRange(`A2:I${simpleRows.length + 1}`).format.rowHeight = 78;

workbook.recalculate();
const exported = await SpreadsheetFile.exportXlsx(workbook);
await exported.save(workbookPath);

const reopened = await SpreadsheetFile.importXlsx(await FileBlob.load(workbookPath));
const inspection = await reopened.inspect({
  kind: "sheet,table",
  include: "id,name,address",
  maxChars: 5000,
  tableMaxRows: 4,
  tableMaxCols: 9,
});
await fs.writeFile(path.join(outputDir, "verification_simple.txt"), inspection.ndjson, "utf8");

for (const sheetName of ["Hướng dẫn", "Chấm 20 câu"]) {
  const sheet = reopened.worksheets.getItem(sheetName);
  if (sheet.isNullObject) throw new Error(`Missing sheet after reopen: ${sheetName}`);
  const used = sheet.getUsedRange(true);
  if (!used || used.values.length === 0) throw new Error(`Empty sheet after reopen: ${sheetName}`);
}

console.log(JSON.stringify({ workbookPath, csvPath, reportPath, rows: records.length }, null, 2));
