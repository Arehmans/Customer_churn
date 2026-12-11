# Part 2
## Exp 6 restricted freshness (seed-avg frozen study models; LR one seed; 200 paired bootstrap seed 4242)
Unrestricted XGB dAP -0.0929 reproduced.
Sets (n, churners, rate):
unrestricted all 970,960 87,330 .0899 | returning 881,701 51,773 .0587 | unseen 89,259 35,557 .3984 | established 912,976 77,897 .0853 | new 57,984 9,433 .1627
both-history all 937,817 80,655 .0860 | returning 880,485 51,446 .0584 | unseen 57,332 29,209 .5095 | established 912,976 77,897 .0853 | new 24,841 2,758 .1110
strict90 all 904,699 56,962 .0630 | returning 873,452 46,807 .0536 | unseen 31,247 10,155 .3250 | established 879,858 54,204 .0616 | new 24,841 2,758 .1110
dAP by learner (LR, LGBM, XGB, CB, FTT):
unr all -.1509 -.0886 -.0929 -.0928 -.1218
unr returning -.1391 -.1424 -.1485 -.1513 -.1412
unr unseen -.1779 .0045 -.00045 -.0028 -.1060
unr established -.1383 -.0774 -.0812 -.0823 -.1156
unr new -.2631 -.2630 -.2655 -.2573 -.2537
both all -.1383 -.0774 -.0809 -.0822 -.1135
both returning -.1382 -.1399 -.1462 -.1494 -.1386
both unseen -.1833 .0215 .0187 .0170 -.1166
both established -.1383 -.0774 -.0812 -.0823 -.1156
both new -.0550 -.0924 -.0908 -.0853 -.0615
strict all -.1495 -.1329 -.1384 -.1397 -.1419
strict returning -.1608 -.1626 -.1685 -.1716 -.1633
strict unseen -.1322 -.0011 -.0094 -.0101 -.0808
strict established -.1516 -.1353 -.1412 -.1428 -.1462
strict new -.0550 -.0924 -.0908 -.0853 -.0615
XGB AP fresh / stale / dAP [CI]:
unr all .6009 .5080 -.0929 [-.0953,-.0906]
unr returning .4231 .2746 -.1485 [-.1519,-.1456]
unr unseen .7599 .7595 -.00045 [-.0049,.0032]
unr established .5936 .5124 -.0812 [-.0837,-.0787]
unr new .6400 .3745 -.2655 [-.2762,-.2560]
both all .5930 .5121 -.0809 [-.0838,-.0785]
both returning .4179 .2717 -.1462 [-.1502,-.1427]
both unseen .7905 .8092 +.0187 [.0142,.0230]
both new .5657 .4750 -.0908 [-.1049,-.0756]
strict all .4327 .2942 -.1384 [-.1416,-.1349]
strict returning .3657 .1971 -.1685 [-.1722,-.1650]
strict unseen .6437 .6342 -.0094 [-.0178,-.0013]
strict established .4244 .2832 -.1412 [-.1445,-.1382]

## Exp 4 sensitivity (seed 11, OAT)
Largest March-AP drops: CatBoost lr x2 -0.0052; FTT d=64 -0.0054; CatBoost lr x0.5/depth4/l2 x0.1 ~ -0.003; XGB min_child_weight x10 -0.0030; LightGBM all within +-0.0018. Feb holdout AP moves <= 0.0028.
Trial refits (12 trials; LR 6) - learner: selected trial, March AP selected / best / worst / median, rank of selected by March AP, Spearman(-logloss vs MarchAP), Spearman(FebAP vs MarchAP), max logloss refit diff
catboost 10: .5962 .6011 .5961 .5984 rank 10/12, .3147, .6783, .0013
ft_transformer 11: .5860 .5866 .5725 .5828 rank 3/12, .7133, .6364, .0058
lightgbm 4: .5952 .5990 .5905 .5965 rank 10/12, .4685, .5524, .0020
logreg 5: .5596 .5607 .5596 .5602 rank 6/6, -.3714, -.3714, .000997
xgboost 5: .6006 .6010 .5885 .5957 rank 2/12, .9091, .8811, .0018
Note: trial refits for selected configs differ slightly from main study (catboost .5962 vs study .602 seed-avg etc. - refit single seed 20170331).

## Exp 2 TabPFN-3.5 (tabpfn 10.3.0, GPU) 5 x 10k stratified Feb-dev subsamples; LightGBM same rows (9k/1k ES); Platt on 20k calib sample.
Deviation: scored on fixed 100k March sample (seed 4242) + 20k Feb holdout sample; ~60-120 rows/s shared GPU. Stale not scored.
mean+-sd over 5 (AP, AUC, logloss, brier):
LGBM10k Feb20k all .5407+-.0050 .8823+-.0031 .1529+-.0013 .0407+-.0003
LGBM10k Mar full all .5446+-.0045 .8430+-.0067 .2151+-.0018 .0578+-.0004
LGBM10k Mar100k all .5454+-.0037 .8463+-.0067 .2110+-.0017 .0569+-.0005
LGBM10k Mar100k returning .3732+-.0076 .7734+-.0117 .1790+-.0021 .0442+-.0002
LGBM10k Mar100k unseen .7217+-.0086 .8419+-.0049 .5319+-.0121 .1844+-.0051
TabPFN Feb20k all .5707+-.0053 .8963+-.0022 .1461+-.0009 .0391+-.0002
TabPFN Mar100k all .5734+-.0078 .8502+-.0050 .2031+-.0019 .0548+-.0005
TabPFN Mar100k returning .3932+-.0052 .7756+-.0084 .1738+-.0014 .0431+-.0002
TabPFN Mar100k unseen .7573+-.0133 .8621+-.0045 .4966+-.0089 .1719+-.0040
Paired on 100k March (seed-avg ensembles): TabPFN .5858 vs XGB full .6023: -.0165 [-.0194,-.0134]; LGBM10k .5741: -.0282 [-.0318,-.0248]; TabPFN - LGBM10k +.0117 [.0089,.0147]
Timing: fit 1.8-9.3 s; predict 1,176-2,288 s per 140k rows; 61-119 rows/s.
Note T12 exact: catboost sel .596222 best .601059 worst .596068 med .598391; ftt .585953 .586572 .572458 .582849; lgbm .595206 .599042 .59046 .596535; lr .559646 .56075 .559646 .560198; xgb .600608 .600953 .588465 .595683
