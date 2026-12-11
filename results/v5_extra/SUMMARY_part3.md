# Part 3 Exp 3 Online Retail II
Source UCI DOI 10.24432/C5CG6D CC BY 4.0; 1,067,371 rows 2009-12-01..2011-12-09; overlap 2010-12-01..09 deduplicated; 809,561 rows with Customer ID (5,942 customers; 18,446 cancellation rows).
Cohort at month-end t: >=1 purchase in (t-180d, t]. Churn: no purchase in (t, t+90d]. 33 features <= t (RFM 30/90/180/365, counts, revenue, basket, products, gap, active months, cancellations, tenure, days since first/last, country).
Protocol same (60/15/10/15 seed 20170331, 12 trials LR 6, seeds 11-55, Platt, same rules/12 costs, 200 boot). FT-T not run.
Lag 1: 14 transitions 2010-06-30 -> 2011-08-31, retrospective (like KKBox). Lag 3: 12 transitions, deployable (labels mature before target cutoff).
Cohort sizes 2,659-3,479; churn 0.381-0.623.
Per cutoff (n, churn): 2010-06-30 2759 .4929; 07-31 2824 .4309; 08-31 2831 .3808; 09-30 2910 .4220; 10-31 3209 .5076; 11-30 3479 .6206; 12-31 3415 .6234; 2011-01-31 3359 .6038; 02-28 3349 .5772; 03-31 3304 .5605; 04-30 3049 .5208; 05-31 2659 .4994; 06-30 2724 .4827; 07-31 2771 .4417; 08-31 2772 .3929

LAG1 AP means: Cat .7537, XGB .7464, LGB .7433, LR .7351 (target AP range .59-.85)
Lag1 freshness (mean, sd, n, #CI<0, mean restricted to history-at-source):
catboost -.0194 .0147 14 9 -.0016
lightgbm -.0177 .0102 14 10 -.0069
logreg -.0175 .0124 14 9 -.0142
xgboost -.0125 .0121 14 8 -.0045
Lag1 rules (mean cost, times lowest /672):
CAC .3641 196; Chow .3523 365; class-cond conf .8023 1; cost-opt thr .4468 108; marginal conf .7215 1; review-all .5833 21; two-threshold .3639 199
Lag1 CAC vs rule (mean CAC-rule, CAC sig cheaper, sig dearer, /672, TOST eq vs Chow at 0.005):
Chow .0118 65 201 [TOST eq 51]; class-cond -.4382 652 1; cost-opt -.0828 398 11; marginal -.3574 631 3; review-all -.2193 528 41; two-threshold .000194 78 86
Lag1 mean cost by (cfn,cabs): CAC | Chow | ccconf | costopt | margconf | reviewall | twothr
2,.25 .2300 .2281 .2706 .3704 .2603 .2500 .2307
2,.5 .3558 .3467 .4005 .3704 .3815 .5000 .3534
2,1 .3704 .3691 .6603 .3704 .6239 1 .3704
5,.25 .2411 .2368 .4189 .4359 .3842 .2500 .2431
5,.5 .3854 .3807 .5488 .4359 .5054 .5000 .3847
5,1 .4359 .4377 .8087 .4359 .7479 1 .4359
10,.25 .2546 .2379 .6662 .4736 .5909 .2500 .2549
10,.5 .4014 .3913 .7961 .4736 .7121 .5000 .4033
10,1 .4736 .4741 1.0559 .4736 .9545 1 .4736
20,.25 .2823 .2385 1.1607 .5075 1.0042 .2500 .2821
20,.5 .4311 .3935 1.2906 .5075 1.1254 .5000 .4270
20,1 .5075 .4929 1.5504 .5075 1.3678 1 .5075

LAG3 AP means: LR .7444, Cat .7439, LGB .7395, XGB .7382
Lag3 freshness:
catboost -.0629 .0224 12 11 -.0417
lightgbm -.0557 .0218 12 12 -.0408
logreg -.0565 .0198 12 12 -.0521
xgboost -.0625 .0167 12 12 -.0393
Lag3 rules (/576): CAC .3918 188; Chow .3692 261; ccconf 1.0137 2; costopt .4708 120; margconf .9590 3; reviewall .5833 40; twothr .3951 181
Lag3 CAC vs: Chow .0226 110 193 [TOST eq 42]; ccconf -.6219 564 4; costopt -.0790 318 29; margconf -.5672 534 8; reviewall -.1915 409 67; twothr -.0033 117 81
Lag3 mean cost by setting: CAC | Chow | ccconf | costopt | margconf | reviewall | twothr
2,.25 .2416 .2459 .3130 .3964 .3142 .2500 .2486
2,.5 .3920 .3846 .4399 .3964 .4340 .5000 .3889
2,1 .3967 .4078 .6936 .3964 .6734 1 .3964
5,.25 .2535 .2458 .5330 .4624 .5150 .2500 .2595
5,.5 .4151 .4070 .6598 .4624 .6347 .5000 .4178
5,1 .4624 .4700 .9135 .4624 .8741 1 .4624
10,.25 .2764 .2462 .8995 .4902 .8496 .2500 .2838
10,.5 .4323 .4050 1.0264 .4902 .9693 .5000 .4379
10,1 .4902 .4855 1.2801 .4902 1.2087 1 .4902
20,.25 .3246 .2462 1.6327 .5340 1.5189 .2500 .3356
20,.5 .4828 .4057 1.7595 .5340 1.6386 .5000 .4866
20,1 .5340 .4812 2.0133 .5340 1.8780 1 .5340

Caveats: TabPFN token via library's own browser login; full-cohort scoring stopped after 2h -> sampled design. Efficiency one run one machine; exp1 rerun after restart. Only LightGBM boosters saved; others refit. ORII small cohorts (250-420 rows calib/selection) -> wide intervals; churn 38-62%. Bootstrap = within-cohort sampling only.
