# FinUnlearn

Sharded machine unlearning miscalibrates credit models, and a cheap, privacy-safe fix.

When a financial institution must delete a customer under a right-to-be-forgotten request, it often adopts a sharded training architecture (SISA) so a deletion only retrains one shard rather than the whole model. This repository shows that the sharded architecture is miscalibrated by construction: the miscalibration is present before any deletion, grows with the number of shards, and the deletion operation itself adds almost nothing. Calibration is a regulatory requirement for probability-of-default estimates (Basel IRB, IFRS-9), so this matters. A post-hoc recalibration fitted only on surviving data restores calibration to full-retrain quality, cannot weaken the unlearning (it reads no deleted record), and holds under a worst-case membership-inference attack.

The paper is in `paper/` (`main.tex`).

## Contributions

1. A measurement: on well-calibrated credit models the sharded ensemble's ECE is two to three times the single-model value, and a formal Spiegelhalter test rejects the sharded model while accepting a single model.
2. A decomposition that separates sharding from deletion: sharding adds +0.032 ECE (Taiwan) and +0.0066 (GMSC); the deletion step adds +0.002 and +0.0001.
3. A mechanism: averaging shard probabilities is underconfident and worsens with shard count, confirmed by a shard-count sweep and a controlled simulation, consistent with ensemble-calibration theory.
4. A fix and a guarantee: a monotone recalibration on survivors is indistinguishable from recalibrating a full retrain, and a data-processing argument plus a 64-shadow LiRA audit show it does not re-leak deleted records.
5. A calibrator comparison over six maps: isotonic and Venn-Abers are strongest, and Venn-Abers is about twice as accurate when the surviving calibration set is small.
6. Cost and impact: the sharded design is faster only for one or two deletions, and the calibration break distorts the regulated probability values (pricing, provisioning, capital), not accept-reject decisions.

## Datasets

All public, loaded over HTTPS and cached locally. No credentials required.

| Name | Source | Rows | Protected attribute |
|------|--------|------|---------------------|
| taiwan | UCI 350 (default of credit card clients) | 30,000 | sex |
| gmsc | OpenML 45577 (Give Me Some Credit) | 150,000 | none |
| german | OpenML 31 (credit-g) | 1,000 | none |
| australian | OpenML 29 (credit-approval) | 690 | none |
| fraud | OpenML 1597 (ULB credit-card fraud) | 284,807 | none |

## Methods

- Base model: gradient-boosted trees (`HistGradientBoostingClassifier`), with a small MLP to check the fix is not tree-specific.
- Unlearning: SISA sharded retraining (exact, with fixed shard seeds); finetune-forget and gradient-ascent for the neural check.
- Fix: a monotone recalibration on held-out survivor data. Maps compared: isotonic, Platt, temperature, beta, spline, Venn-Abers; subgroups via multicalibration (HKRR).
- Calibration metrics: ECE, adaptive ECE, the Spiegelhalter calibration test, Brier, and a decision-flip rate.
- Forgetting check: LiRA with 64 shadow models, reported as AUC and true-positive rate at 1% and 0.1% false-positive rate.
- Statistics: 5 to 10 seeds, bootstrap 95% intervals, Holm correction across the comparison family.

## Results summary

Calibration (ECE, lower is better), 10 seeds:

| Dataset | full retrain | sharded unlearn | sharded + recalibration |
|---------|--------------|-----------------|-------------------------|
| taiwan  | 0.021 | 0.053 | 0.016 |
| gmsc    | 0.005 | 0.011 | 0.005 |

The sharded increase over a full retrain is significant (taiwan Holm p < 0.001, gmsc p = 0.003); after recalibration ECE is statistically indistinguishable from a full retrain (Holm p = 0.32 and 1.0). Brier does not move significantly, so the damage is specific to calibration, and AUC is unchanged.

Privacy (LiRA): the undefended Taiwan model leaks deleted rows at 6.7% TPR at 0.1% FPR; after unlearning, with or without the fix, the attack is at chance.

Cost: sharded unlearning beats a full retrain only at one or two deletions (1.4x to 4.6x); by three to ten deletions a full retrain is faster.

Subgroups: the global fix lowers worst-group ECE below the full retrain; multicalibration does not improve on it.

Not claimed: a fairness effect. On extreme fraud imbalance the sharded ensemble improves ranking, so the single-model baseline is itself miscalibrated and the break does not appear there; this is stated, not hidden.

## Reproduce

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python experiments/run_control.py        # decompose sharding vs deletion
python experiments/run_mechanism.py      # shard-count sweep + figure
python experiments/run_rigor.py          # 10 seeds, Holm, figures
python experiments/run_recal_compare.py  # calibrator bakeoff
python experiments/run_lira.py           # LiRA privacy audit (AUC + TPR)
python experiments/run_robust.py         # formal test, adaptive ECE, flips
python experiments/run_timing.py         # cost vs number of deletions
```

Other experiments: `run_advanced_calib`, `run_calibsize`, `run_dose`, `run_adversarial`, `run_stream`, `run_multicalib`, `run_neural`, `run_benchmark`, `sim_mechanism`. Results are written to `results/`, figures to `results/figures/`.

## Layout

```
finunlearn/      data, metrics, models, unlearn (SISA), neural, recalibrate, lira, forget, experiment
experiments/     one script per analysis (see Reproduce)
paper/           main.tex and the theory, impact and related-work notes
results/         CSV outputs and figures
```

## Data provenance and license

Datasets are fetched from the UCI Machine Learning Repository and OpenML. UCI datasets are under CC BY 4.0 and require attribution. Code in this repository is released under the MIT License.
