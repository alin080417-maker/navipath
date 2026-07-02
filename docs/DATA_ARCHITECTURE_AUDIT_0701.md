# 0701 slide/data/architecture audit

Compared against `0701_version1.pdf` (11 slides) on 2026-07-02.

## Current implemented architecture

The active path is:

1. Precomputed frozen CONCH patch features (`QPMILBackbone.encode_patches`).
2. A two-layer `MicroRouterV0` scores every patch from its feature plus four fixed-size text/prototype summary features.
3. `SequentialBudgetedObserver` selects patches in rounds. Its adjusted score is `base_score - lambda * redundancy`; default experiments use K=64 and step size 16.
4. The frozen QPMIL diagnostic backbone aggregates the selected features and predicts the class.
5. `NavigationSkillBank` stores one router state per task; the current `ContextGate` uses an oracle task id. Task-free routing is not implemented.

This matches slide 3 at the component level. Two qualifications should be stated explicitly: the input is precomputed patch features rather than raw WSI encoding during these runs, and the gate is oracle rather than task-free.

## Data comparison

| Slide | Claim | Repository source | Audit |
|---|---|---|---|
| 4 | Four TCGA tasks, reverse order, 3 folds, K=64 | experiment JSON metadata and runner defaults | Consistent. Patch-count range is descriptive and is not stored in result JSON. |
| 5 | Router is a two-layer MLP with about 132K parameters | `MicroRouterV0`: Linear(516,256) + Linear(256,1) | Consistent: 132,609 trainable parameters. |
| 6 | Lung router @64 = 0.922; all patches = 0.892 | `outputs/RESULTS_SUMMARY.md` | Consistent. Random @64 is 0.882 in the repo summary but 0.881 on the slide (rounding/source mismatch). |
| 7 | NSM/naive/zero-shot task accuracies | `outputs/RESULTS_seqobs_20260628.md` | Per-task means and SDs are consistent. The slide's mACC SDs (0.031/0.228/0.073) do not match the 3-fold mACC SDs in the source (0.017/0.035/0.038). |
| 8 | Lambda sweep mACC: 0.874, 0.872, 0.845, 0.469 | `outputs/routeA_sweep/lambda_*/seqobs_reverse_f1_task*.json` | Recomputed and consistent after averaging the four tasks. Label this as fold-1 mACC, not a single-task accuracy. |
| 9 | Ours 0.886 +/- 0.024; backbone 0.917 +/- 0.022; forgetting 0 vs 0.041 | `outputs/{navipath_full,qpmil}_*.json` | Not reproducible as one uniform aggregation. Reverse-only summaries are 0.886 +/- 0.030 and 0.917 +/- 0.026; both orders across six runs are 0.883 +/- 0.027 and 0.921 +/- 0.020. Backbone forgetting 0.041 is reverse-only. |
| 11 | ESCA NSM @64 = 0.933; naive = 0.333; random = 0.800 | old-task budget/per-task router results | Valid for the one-shot per-task recovery evaluation, but differs from slide 7 NSM sequential result (0.911). The slide should name the protocol to prevent an apparent contradiction. |

## Cleanup boundary

Removed code and documents belonged to the abandoned NaviPath-MoE macro/micro expert architecture or were explicitly archived copies. Result files needed to trace slide claims were retained even when their filenames contain older experiment names.
