# P8-null A: budget gain against annotated object density (registered before the run)

Status: written on 2026-12-22, before any density-split AP was computed. Already seen: the full confirm-set budget gain and the per-class correlation of gain with boxes per image (Spearman, reported in the paper). So this is a follow-up test, not an independent discovery.

Data: the stored confirm-set pools, per class NMS IoU 0.7, YOLO-World S v2 and OWLv2 B/16, evaluator of experiments/p8a/evaluate.py.

Split: images of the confirm set with at most the median number of annotated boxes (sparse) and above it (dense). LVIS is federated, so the box count is a proxy for object count.

Measure: AP at budget 1,000 minus AP at budget 300, per class, averaged over the classes that have ground truth in both halves (same class set for both). 200 image bootstrap resamples within each half, seed 0 (sparse) and 1 (dense). 95% normal intervals centred on the point. The two halves hold different images, so the standard error of the difference is the root sum of squares.

Rule, per detector: the prediction "the gain is smaller with fewer objects per image" holds if dense minus sparse is above 0 and its interval excludes 0. An interval including 0 is inconclusive. An interval below 0 contradicts it. Both halves' gains are reported whatever the result.

Check before reading: the full-set gain printed by the script must equal the stored one.

Known confound: AP depends on the number of positives per class, which differs between halves even for a fixed class set.
