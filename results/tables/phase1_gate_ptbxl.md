# Phase 1 gate (PTB-XL, macro AUROC [95% CI, patient-grouped bootstrap B=200]) — 2026-12-03

| encoder | clean 12-lead | naive lead I (12-lead probe reused) | matched lead I (lead-I probe) |
|---|---|---|---|
| handcrafted | 0.833 [0.820-0.842] | 0.614 [0.599-0.633] | 0.703 [0.688-0.719] |
| random_conv (seed 1234) | 0.856 [0.846-0.865] | 0.668 [0.655-0.682] | 0.811 [0.800-0.823] |
| xresnet1d50 (seed 1234) | 0.927 [0.919-0.933] | 0.422 [0.408-0.436] | 0.754 [0.741-0.768] |
| hubert_small (repo) | 0.863 [0.854-0.872] | 0.557 [0.543-0.571] | 0.795 [0.784-0.806] |
| hubert_small_zero | 0.863 [0.854-0.872] | 0.605 [0.589-0.620] | 0.793 [0.781-0.804] |
| hubert_small_leadpool | 0.863 [0.854-0.872] | 0.546 [0.531-0.561] | 0.797 [0.785-0.810] |
| ecgfounder_12lead | 0.912 [0.903-0.919] | 0.762 [0.746-0.773] | 0.829 [0.817-0.840] |
| ecgfounder_1lead | – | – | 0.831 [0.819-0.841] |
| st_mem (native lead I) | 0.889 [0.882-0.896] | 0.502 [0.488-0.518] | 0.702 [0.689-0.716] |

Decision: the v1 headline ("HuBERT-ECG collapses to chance under single-lead") does NOT survive a
lead-matched probe (0.795). The collapse was a property of reusing a 12-lead classifier, which
affects every model (0.42-0.76). New framing: clean 12-lead ranking does not predict single-lead
ranking (clean #1 supervised CNN -> #4; ST-MEM #3 -> last; random conv #5 -> #2); the deployment
pathway matters more than the model; only ECGFounder, which has a dedicated single-lead model,
keeps its standing. Final numbers come from src/evaluate.py (B=1000, seed-averaged families).
