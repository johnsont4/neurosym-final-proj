# Prelim results

Pairs: 6766 train, 352 val (ties dropped). Responses: 14235. Sentences: 157318. Redundancy NLI pairs: 1932103.

Fragments under 5 words are dropped (25650 of 182968 sentences). Held-out = 5-fold out-of-fold on train + val. Irrelevant is z-scored within prompt; Restates is off for transform tasks (10.8% of responses).

## Rule firing rates (sentence level)

|            |   mean_prob |   frac_gt_0.5 |
|:-----------|------------:|--------------:|
| redundant  |       0.155 |         0.112 |
| restates   |       0.075 |         0.043 |
| irrelevant |       0.219 |         0.104 |
| slop       |       0.390 |         0.313 |

## Rules-only vs length-only (Bradley-Terry, linear)

| model                 |   n_features |   cv_acc |   val_acc |   val_ci_lo |   val_ci_hi |
|:----------------------|-------------:|---------:|----------:|------------:|------------:|
| length                |            1 |    0.586 |     0.597 |       0.548 |       0.651 |
| rules_sum             |            3 |    0.547 |     0.540 |       0.491 |       0.594 |
| rules_sum+length      |            4 |    0.589 |     0.608 |       0.557 |       0.656 |
| rules_mean            |            3 |    0.508 |     0.472 |       0.415 |       0.523 |
| rules_mean+length     |            4 |    0.576 |     0.560 |       0.503 |       0.614 |
| redundant_sum+length  |            2 |    0.589 |     0.594 |       0.543 |       0.645 |
| redundant_mean+length |            2 |    0.582 |     0.594 |       0.543 |       0.645 |
| slop_sum+length       |            2 |    0.583 |     0.580 |       0.528 |       0.634 |
| slop_mean+length      |            2 |    0.578 |     0.562 |       0.509 |       0.614 |

## Standardized coefficients (positive = more of this feature is preferred)

| feature         |   length |   redundant_mean+length |   redundant_sum+length |   rules_mean |   rules_mean+length |   rules_sum |   rules_sum+length |   slop_mean+length |   slop_sum+length |
|:----------------|---------:|------------------------:|-----------------------:|-------------:|--------------------:|------------:|-------------------:|-------------------:|------------------:|
| irrelevant_mean |  nan     |                 nan     |                nan     |       -0.089 |              -0.086 |     nan     |            nan     |            nan     |           nan     |
| irrelevant_sum  |  nan     |                 nan     |                nan     |      nan     |             nan     |       0.174 |              0.067 |            nan     |           nan     |
| log_words       |    0.292 |                   0.360 |                  0.327 |      nan     |               0.367 |     nan     |              0.292 |              0.317 |             0.318 |
| redundant_mean  |  nan     |                  -0.162 |                nan     |       -0.012 |              -0.162 |     nan     |            nan     |            nan     |           nan     |
| redundant_sum   |  nan     |                 nan     |                 -0.095 |      nan     |             nan     |      -0.144 |             -0.162 |            nan     |           nan     |
| restates_mean   |  nan     |                 nan     |                nan     |       -0.004 |               0.039 |     nan     |            nan     |            nan     |           nan     |
| restates_sum    |  nan     |                 nan     |                nan     |      nan     |             nan     |       0.132 |              0.084 |            nan     |           nan     |
| slop_mean       |  nan     |                 nan     |                nan     |      nan     |             nan     |     nan     |            nan     |             -0.142 |           nan     |
| slop_sum        |  nan     |                 nan     |                nan     |      nan     |             nan     |     nan     |            nan     |            nan     |            -0.051 |

## Drop-one ablations

| dropped    | model             |   n_features |   cv_acc |   val_acc |   val_ci_lo |   val_ci_hi |   cv_delta |   val_delta |
|:-----------|:------------------|-------------:|---------:|----------:|------------:|------------:|-----------:|------------:|
| redundant  | rules_sum         |            2 |    0.544 |     0.534 |       0.483 |       0.588 |     -0.003 |      -0.006 |
| redundant  | rules_sum+length  |            3 |    0.583 |     0.594 |       0.543 |       0.648 |     -0.006 |      -0.014 |
| redundant  | rules_mean        |            2 |    0.505 |     0.474 |       0.418 |       0.523 |     -0.003 |       0.003 |
| redundant  | rules_mean+length |            3 |    0.566 |     0.562 |       0.511 |       0.611 |     -0.009 |       0.003 |
| restates   | rules_sum         |            2 |    0.538 |     0.560 |       0.509 |       0.611 |     -0.009 |       0.020 |
| restates   | rules_sum+length  |            3 |    0.589 |     0.599 |       0.548 |       0.651 |      0.000 |      -0.009 |
| restates   | rules_mean        |            2 |    0.508 |     0.480 |       0.423 |       0.531 |      0.000 |       0.009 |
| restates   | rules_mean+length |            3 |    0.573 |     0.551 |       0.497 |       0.602 |     -0.002 |      -0.009 |
| irrelevant | rules_sum         |            2 |    0.545 |     0.528 |       0.477 |       0.580 |     -0.002 |      -0.011 |
| irrelevant | rules_sum+length  |            3 |    0.589 |     0.602 |       0.551 |       0.653 |      0.000 |      -0.006 |
| irrelevant | rules_mean        |            2 |    0.484 |     0.486 |       0.429 |       0.537 |     -0.024 |       0.014 |
| irrelevant | rules_mean+length |            3 |    0.584 |     0.571 |       0.520 |       0.622 |      0.008 |       0.011 |

## Held-out accuracy by |preference strength|

|   abs_strength |   length |   rules_sum |   rules_sum+length |   rules_mean |   rules_mean+length |   redundant_sum+length |   redundant_mean+length |   slop_sum+length |   slop_mean+length |        n |
|---------------:|---------:|------------:|-------------------:|-------------:|--------------------:|-----------------------:|------------------------:|------------------:|-------------------:|---------:|
|              1 |    0.628 |       0.550 |              0.627 |        0.485 |               0.591 |                  0.624 |                   0.604 |             0.621 |              0.594 | 3033.000 |
|              2 |    0.570 |       0.555 |              0.571 |        0.505 |               0.567 |                  0.576 |                   0.572 |             0.566 |              0.571 | 2562.000 |
|              3 |    0.534 |       0.524 |              0.548 |        0.547 |               0.557 |                  0.544 |                   0.558 |             0.535 |              0.554 | 1523.000 |

## Held-out accuracy by annotator verbosity gap

| bucket                |   length |   rules_sum |   rules_sum+length |   rules_mean |   rules_mean+length |   redundant_sum+length |   redundant_mean+length |   slop_sum+length |   slop_mean+length |        n |
|:----------------------|---------:|------------:|-------------------:|-------------:|--------------------:|-----------------------:|------------------------:|------------------:|-------------------:|---------:|
| chosen more verbose   |    0.967 |       0.747 |              0.934 |        0.453 |               0.890 |                  0.940 |                   0.903 |             0.954 |              0.911 | 2088.000 |
| equal verbosity       |    0.610 |       0.540 |              0.601 |        0.498 |               0.568 |                  0.597 |                   0.584 |             0.595 |              0.579 | 3302.000 |
| rejected more verbose |    0.083 |       0.316 |              0.153 |        0.584 |               0.208 |                  0.152 |                   0.193 |             0.111 |              0.170 | 1728.000 |

## Attribute gaps (chosen - rejected) where rules agree / disagree with people

| model                 | rules_vs_human   |    n |   helpfulness |   correctness |   coherence |   complexity |   verbosity |   log_words |
|:----------------------|:-----------------|-----:|--------------:|--------------:|------------:|-------------:|------------:|------------:|
| rules_sum             | agree            | 3888 |         1.686 |         1.573 |       0.554 |        0.212 |       0.369 |       0.554 |
| rules_sum             | disagree         | 3230 |         1.675 |         1.571 |       0.554 |       -0.028 |      -0.389 |      -0.308 |
| rules_mean            | agree            | 3600 |         1.730 |         1.615 |       0.578 |        0.079 |      -0.103 |       0.033 |
| rules_mean            | disagree         | 3518 |         1.632 |         1.528 |       0.530 |        0.127 |       0.157 |       0.296 |
| rules_mean+length     | agree            | 4091 |         1.671 |         1.551 |       0.546 |        0.251 |       0.515 |       0.728 |
| rules_mean+length     | disagree         | 3027 |         1.695 |         1.601 |       0.566 |       -0.096 |      -0.637 |      -0.600 |
| redundant_mean+length | agree            | 4147 |         1.670 |         1.550 |       0.550 |        0.250 |       0.525 |       0.737 |
| redundant_mean+length | disagree         | 2971 |         1.696 |         1.604 |       0.560 |       -0.102 |      -0.672 |      -0.639 |

## Spearman: mean rule features vs HelpSteer2 attributes (and partial, controlling log_words)

| feature         |   coherence |   complexity |   correctness |   helpfulness |   log_words |   verbosity |
|:----------------|------------:|-------------:|--------------:|--------------:|------------:|------------:|
| irrelevant_mean |      -0.008 |        0.045 |        -0.009 |        -0.011 |       0.033 |       0.062 |
| n_sentences     |      -0.030 |        0.291 |         0.058 |         0.053 |       0.854 |       0.521 |
| redundant_mean  |      -0.053 |        0.255 |         0.047 |         0.037 |       0.540 |       0.396 |
| restates_mean   |       0.010 |        0.063 |         0.047 |         0.041 |       0.113 |       0.080 |
| slop_mean       |      -0.062 |        0.083 |        -0.021 |        -0.030 |       0.200 |       0.153 |

| feature         |   coherence |   complexity |   correctness |   helpfulness |   verbosity |
|:----------------|------------:|-------------:|--------------:|--------------:|------------:|
| irrelevant_mean |      -0.008 |        0.035 |        -0.013 |        -0.015 |       0.053 |
| n_sentences     |      -0.051 |       -0.058 |        -0.056 |        -0.059 |       0.040 |
| redundant_mean  |      -0.060 |        0.069 |        -0.010 |        -0.019 |       0.114 |
| restates_mean   |       0.010 |        0.023 |         0.036 |         0.031 |       0.017 |
| slop_mean       |      -0.062 |        0.009 |        -0.042 |        -0.051 |       0.044 |

Sum features: see correlations.csv.
