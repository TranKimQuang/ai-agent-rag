# AI-assisted review of Result Graph extraction

## Scope and status

- Reviewed all 15 pilot contexts on 2026-12-03.
- This is **AI-assisted self-adjudication**, not independent human gold.
- A tuple is counted only when the current paper explicitly supplies a method/model, dataset, metric, numeric value, and exact local evidence.
- Results attributed only to cited papers (`BIBREF...`) are excluded.
- Hyperparameters, dataset sizes, and chart coordinates without a complete tuple are excluded.

## Score against the frozen v2.1 predictions

| Level | Precision | Recall | F1 | TP | Predicted | Reference |
|---|---:|---:|---:|---:|---:|---:|
| Exact tuple | 1.000 | 0.111 | 0.200 | 2 | 2 | 18 |
| Slot micro | 1.000 | 0.108 | 0.195 | 8 | 8 | 74 |

## Interpretation

The validator is conservative rather than noisy: both retained tuples are correct under this review, but 16 of 18 reference tuples are missed. The main bottleneck is therefore recall. Many valid statements bind fields across two or more sentences, while the current extraction/validation path tends to reject anything whose evidence quote does not explicitly contain every label.

## Uncertainty requiring human confirmation

Context `2003.10816:s18:p0` contains the phrase `accuracy of 84.2% F$_1$ score`. This wording is internally inconsistent. The review temporarily interprets 84.2% as F1, while 53.4% and 61.2% are kept as accuracy because the next sentence explicitly uses that term. A domain reviewer should confirm this interpretation before the file is presented as human gold.

## Recommended next change

Improve evidence-span construction so a result may cite a short contiguous multi-sentence span that binds the method/model, dataset, metric, and value. Keep the cited-prior-work filter and numeric-value checks unchanged. Then rerun the same frozen 15-context pilot before expanding the dataset.
