# Phân tích hậu nghiệm hai trường hợp Selective Ontology trên final test

> Phân tích này chỉ phát lại hai câu đã được gate kích hoạt bằng đúng cấu hình
> khóa. Không thay đổi tham số, không chọn cấu hình và không ghi đè kết quả final.

- Dataset SHA-256: `6e58cc34d43d86b14c0ada01190b35991ea3d54ceaf51b1693aad9d4048ddffc`
- Replay khớp artifact final: **True**

## Trường hợp 1: How does the word segmentation method work?

- Question ID: `47796c7f0a7de76ccb97ccbd43dc851bb8a613d5`
- Paper: `2001.01589`
- Confidence: `0.955000`
- Gate applied: `True`
- Gold rank Hybrid → Selective: `4` → `3`
- Replay khớp danh sách Top-5 đã lưu: `True`

### Concept liên kết từ câu hỏi

- `WordSegmentation` (word segmentation), score=1.000000, source=alias

### Feature của ontology gate

- `link_confidence`: `1.000000`
- `ambiguity_margin`: `1.000000`
- `source_reliability`: `1.000000`
- `specificity`: `1.000000`
- `relation_strength`: `1.000000`
- `result_context`: `0.550000`

### Top-5 sau Selective Ontology

1. `qasper:2001.01589:s0:p2` — score=1.049735; ontology=1.0; chunk concepts: NeuralMachineTranslation, WordSegmentation
   - Giải thích: Selective gate applied (confidence=0.955, threshold=0.850, lambda=0.050). Exact concept: WordSegmentation Question requests Method; passage contains NeuralMachineTranslation. Context reliability: query=1.00, passage=1.00, specificity=1.00.
2. `qasper:2001.01589:s0:p8` — score=1.042051; ontology=1.0; chunk concepts: NeuralMachineTranslation, WordSegmentation
   - Giải thích: Selective gate applied (confidence=0.955, threshold=0.850, lambda=0.050). Exact concept: WordSegmentation Question requests Method; passage contains NeuralMachineTranslation. Paper-scoped Result context matched: NeuralMachineTranslation, paper-entity-document-2001.01589-Method-bpe, paper-entity-document-2001.01589-Metric-bleu, paper-entity-document-2001.01589-Model-nmt. Context reliability: query=1.00, passage=1.00, specificity=1.00.
3. `qasper:2001.01589:s1:p0` — score=1.035609; ontology=1.0; chunk concepts: NeuralMachineTranslation, WordSegmentation
   - Giải thích: Selective gate applied (confidence=0.955, threshold=0.850, lambda=0.050). Exact concept: WordSegmentation Question requests Method; passage contains NeuralMachineTranslation. Context reliability: query=1.00, passage=1.00, specificity=1.00.
4. `qasper:2001.01589:s17:p0` — score=1.017677; ontology=1.0; chunk concepts: MorphologicalTokenization, NeuralMachineTranslation, WordSegmentation
   - Giải thích: Selective gate applied (confidence=0.955, threshold=0.850, lambda=0.050). Exact concept: WordSegmentation Question requests Method; passage contains NeuralMachineTranslation. Context reliability: query=1.00, passage=1.00, specificity=1.00.
5. `qasper:2001.01589:s16:p1` — score=1.007804; ontology=1.0; chunk concepts: HiddenMarkovModel, WordSegmentation
   - Giải thích: Selective gate applied (confidence=0.955, threshold=0.850, lambda=0.050). Exact concept: WordSegmentation Question requests Method; passage contains HiddenMarkovModel. Context reliability: query=1.00, passage=1.00, specificity=1.00.

## Trường hợp 2: What are the differences with previous applications of neural networks for this task?

- Question ID: `acc8d9918d19c212ec256181e51292f2957b37d7`
- Paper: `1710.01507`
- Confidence: `0.900000`
- Gate applied: `True`
- Gold rank Hybrid → Selective: `None` → `None`
- Replay khớp danh sách Top-5 đã lưu: `True`

### Concept liên kết từ câu hỏi

- `NeuralNetwork` (neural network), score=1.000000, source=alias

### Feature của ontology gate

- `link_confidence`: `1.000000`
- `ambiguity_margin`: `1.000000`
- `source_reliability`: `1.000000`
- `specificity`: `1.000000`
- `relation_strength`: `1.000000`
- `result_context`: `0.000000`

### Top-5 sau Selective Ontology

1. `qasper:1710.01507:s3:p0` — score=1.040000; ontology=0.8; chunk concepts: LongShortTermMemory, NeuralNetwork, RecurrentNeuralNetwork
   - Giải thích: Selective gate applied (confidence=0.900, threshold=0.850, lambda=0.050). Exact concept: NeuralNetwork Question requests Task; no matching passage type. Context reliability: query=1.00, passage=1.00, specificity=1.00.
2. `qasper:1710.01507:s2:p9` — score=1.024258; ontology=0.8; chunk concepts: ConvolutionalNeuralNetwork, NeuralNetwork
   - Giải thích: Selective gate applied (confidence=0.900, threshold=0.850, lambda=0.050). Exact concept: NeuralNetwork Question requests Task; no matching passage type. Context reliability: query=1.00, passage=1.00, specificity=1.00.
3. `qasper:1710.01507:s1:p1` — score=0.989742; ontology=1.0; chunk concepts: DistributionalSemantics, NeuralNetwork, SentimentAnalysis
   - Giải thích: Selective gate applied (confidence=0.900, threshold=0.850, lambda=0.050). Exact concept: NeuralNetwork Question requests Task; passage contains SentimentAnalysis. Context reliability: query=1.00, passage=1.00, specificity=1.00.
4. `qasper:1710.01507:s0:p3` — score=0.984688; ontology=0.8; chunk concepts: LongShortTermMemory, NeuralNetwork
   - Giải thích: Selective gate applied (confidence=0.900, threshold=0.850, lambda=0.050). Exact concept: NeuralNetwork Question requests Task; no matching passage type. Context reliability: query=1.00, passage=1.00, specificity=1.00.
5. `qasper:1710.01507:s5:p0` — score=0.951280; ontology=0.8; chunk concepts: NeuralNetwork
   - Giải thích: Selective gate applied (confidence=0.900, threshold=0.850, lambda=0.050). Exact concept: NeuralNetwork Question requests Task; no matching passage type. Context reliability: query=1.00, passage=1.00, specificity=1.00.
