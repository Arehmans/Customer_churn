# v5 extra experiments — summary (part 1 of 3, transcribed from run on lab PC)

Hardware: AMD64 Family 23 Model 113 (AMD), 24 logical CPUs, 127.9 GB RAM, NVIDIA GeForce RTX 2080 Ti (CUDA 12.6), Windows 10 19045, Python 3.13.7. Exps 2-7: GPU shared with unrelated process (~60-70% util, up to 10.8 GB). Exp 1 after restart alone (19% util / 939 MiB other at start).
Versions: numpy 2.5.5, pandas 3.1.1, polars 2.2.0, sklearn 1.9.1, lightgbm 4.7.0, xgboost 3.4.1, catboost 1.2.10, torch 2.14.1+cu126, tabpfn 10.3.0, scipy 1.18.1
Protocol: Feb cohort, 60/15/10/15 dev/calib/selection/conformal split seed 20170331 (10% dev for early stopping); cutoffs 2017-01-31/2017-02-28; main release only; seeds 11-55; bootstrap 4242. Rebuilt snapshots byte-identical to study_full. LightGBM re-score reproduces cache exactly on Feb and stale Mar; fresh Mar 2 of 970,960 differ (members_v3 dedup), AP change 2e-7.

## Exp 7 fixture tests
pytest tests/ 27 pass 0 fail 78.65 s; run_all.py fixture variant A 25/25; variant B 24/24. No notebook; fixture mode = run_all.py --config configs/fixture.yaml.

## Exp 5 TOST CAC-Chow (n=970,960, 2000 bootstrap, seed 4242, 90% CI)
margin 0.005: 36 settings, 26 eq bootstrap, 27 eq t-test, max |CI90 bound| 0.0206
margin 0.0025: 18 / 18
margin 0.01: 33 / 33
Non-eq at 0.005: 10 (CAC cheaper 4, Chow cheaper 6), concentrated at c_FN in {10,20}. max |diff to E8a| 9.4e-17.

## Exp 1 efficiency (seed 11 refit; latency = full March 970,960 batch, median of 5; CPU 24 thr; FT on GPU)
learner | params | trees | leaves | nodes | best_it | fit_s | fit_peakRSS | fit_RSSinc | fit_GPU | score_peakRSS | score_RSSinc | score_GPU | device | ms/1000 | AP refit | AP cache
logreg | 166 | | | | | 34.383 | 3.890 | 1.827 | | 4.492 | 2.424 | | CPU | 2.388 | 0.560 | 0.560
lightgbm | | 237 | 13035 | 25833 | 237 | 7.790 | 2.536 | 0.452 | | 2.117 | 0.007 | | CPU | 1.505 | 0.596 | 0.596
xgboost | | 470 | 34528 | 68586 | 469 | 22.470 | 2.611 | 0.506 | | 2.143 | 0.004 | | CPU | 1.235 | 0.601 | 0.601
catboost | | 1232 | 78848 | 156464 | 1231 | 237.764 | 3.541 | 1.416 | | 3.138 | 0.555 | | CPU | 1.450 | 0.602 | 0.602
ft_transformer | 210913 | | | | 6 | 183.904 | 3.237 | 1.025 | 1.708 | 3.408 | 0.744 | 1.706 | GPU 2080Ti | 14.647 | 0.586 | 0.586
(RSS before step already holds ~1.5 GB feature matrices; psutil 50 ms sampling)

FT FLOPs/subscriber: 64 tokens; analytic 28,329,024; torch flop_counter 28,311,744 (matmul/linear only, 2 FLOPs/MAC).

Decision layer (XGB seed-avg; median of 5; fit rows 397,172; apply 970,960):
Chow cFN10 cabs0.5: fit 0.0326 s, apply 0.0143 s, 0.0148 ms/1000
CAC  cFN10 cabs0.5: fit 1.1409 s, apply 0.0223 s, 0.0230 ms/1000
Chow cFN20 cabs1:   fit 0.0327, apply 0.0141, 0.0145
CAC  cFN20 cabs1:   fit 1.1453, apply 0.0146, 0.0151
(CAC fit: Platt + Mondrian quantiles 17 alphas + 17x17 grid + 199 thresholds)

Snapshot 2017-02-28: transactions (35 feats, 2.36M customers) 17.74 s, peak RSS 5.50 GB, +2.81 GB; user_logs (23 feats, 180 d) 34.66 s, peak 5.15 GB, +~0. Excludes one-off CSV->Parquet bucketing.
