# Oracle and EDA

## Oracle models (linear BT)

| model                                        |   n_features |   cv_acc |   val_acc |   val_ci_lo |   val_ci_hi |   heldout_acc |   delta_vs_length |   ci_lo |   ci_hi |
|:---------------------------------------------|-------------:|---------:|----------:|------------:|------------:|--------------:|------------------:|--------:|--------:|
| length                                       |        1.000 |    0.586 |     0.597 |       0.548 |       0.651 |         0.587 |             0.000 |   0.000 |   0.000 |
| rules_mean+length                            |        4.000 |    0.576 |     0.560 |       0.503 |       0.614 |         0.575 |            -0.012 |  -0.023 |  -0.001 |
| rules_sum+length                             |        4.000 |    0.589 |     0.608 |       0.557 |       0.656 |         0.590 |             0.003 |  -0.006 |   0.012 |
| oracle_verbosity                             |        1.000 |    0.540 |     0.588 |       0.537 |       0.642 |         0.542 |            -0.045 |  -0.056 |  -0.033 |
| oracle_verbosity+length                      |        2.000 |    0.605 |     0.577 |       0.520 |       0.628 |         0.604 |             0.017 |   0.005 |   0.029 |
| oracle_coherence                             |        1.000 |    0.727 |     0.736 |       0.685 |       0.781 |         0.727 |             0.141 |   0.125 |   0.156 |
| oracle_coherence+length                      |        2.000 |    0.762 |     0.778 |       0.739 |       0.821 |         0.763 |             0.176 |   0.167 |   0.186 |
| oracle_verbosity+coherence                   |        2.000 |    0.736 |     0.787 |       0.744 |       0.830 |         0.739 |             0.152 |   0.139 |   0.165 |
| oracle_verbosity+coherence+length            |        3.000 |    0.768 |     0.773 |       0.727 |       0.815 |         0.768 |             0.181 |   0.169 |   0.194 |
| oracle_helpfulness                           |        1.000 |    0.906 |     0.895 |       0.861 |       0.926 |         0.906 |             0.319 |   0.306 |   0.333 |
| oracle_helpfulness+length                    |        2.000 |    0.920 |     0.915 |       0.884 |       0.940 |         0.920 |             0.333 |   0.322 |   0.345 |
| oracle_correctness                           |        1.000 |    0.886 |     0.878 |       0.844 |       0.909 |         0.886 |             0.299 |   0.285 |   0.313 |
| oracle_correctness+length                    |        2.000 |    0.899 |     0.898 |       0.864 |       0.926 |         0.899 |             0.312 |   0.301 |   0.324 |
| oracle_all5                                  |        5.000 |    0.919 |     0.926 |       0.898 |       0.952 |         0.919 |             0.332 |   0.320 |   0.345 |
| oracle_all5+length                           |        6.000 |    0.929 |     0.923 |       0.895 |       0.949 |         0.928 |             0.342 |   0.329 |   0.354 |
| oracle_verbosity+coherence+rules_mean+length |        6.000 |    0.763 |     0.773 |       0.727 |       0.815 |         0.764 |             0.177 |   0.164 |   0.190 |

## Oracle coefficients (standardized)

| model                                        |   coherence |   complexity |   correctness |   helpfulness |   irrelevant_mean |   irrelevant_sum |   log_words |   redundant_mean |   redundant_sum |   restates_mean |   restates_sum |   verbosity |
|:---------------------------------------------|------------:|-------------:|--------------:|--------------:|------------------:|-----------------:|------------:|-----------------:|----------------:|----------------:|---------------:|------------:|
| length                                       |     nan     |      nan     |       nan     |       nan     |           nan     |          nan     |       0.292 |          nan     |         nan     |         nan     |        nan     |     nan     |
| oracle_all5                                  |       1.111 |        0.205 |         1.793 |         3.636 |           nan     |          nan     |     nan     |          nan     |         nan     |         nan     |        nan     |       0.054 |
| oracle_all5+length                           |       1.134 |        0.094 |         1.747 |         3.674 |           nan     |          nan     |       0.870 |          nan     |         nan     |         nan     |        nan     |      -0.479 |
| oracle_coherence                             |       2.387 |      nan     |       nan     |       nan     |           nan     |          nan     |     nan     |          nan     |         nan     |         nan     |        nan     |     nan     |
| oracle_coherence+length                      |       2.432 |      nan     |       nan     |       nan     |           nan     |          nan     |       0.414 |          nan     |         nan     |         nan     |        nan     |     nan     |
| oracle_correctness                           |     nan     |      nan     |         5.104 |       nan     |           nan     |          nan     |     nan     |          nan     |         nan     |         nan     |        nan     |     nan     |
| oracle_correctness+length                    |     nan     |      nan     |         5.094 |       nan     |           nan     |          nan     |       0.405 |          nan     |         nan     |         nan     |        nan     |     nan     |
| oracle_helpfulness                           |     nan     |      nan     |       nan     |         5.531 |           nan     |          nan     |     nan     |          nan     |         nan     |         nan     |        nan     |     nan     |
| oracle_helpfulness+length                    |     nan     |      nan     |       nan     |         5.516 |           nan     |          nan     |       0.401 |          nan     |         nan     |         nan     |        nan     |     nan     |
| oracle_verbosity                             |     nan     |      nan     |       nan     |       nan     |           nan     |          nan     |     nan     |          nan     |         nan     |         nan     |        nan     |       0.039 |
| oracle_verbosity+coherence                   |       2.404 |      nan     |       nan     |       nan     |           nan     |          nan     |     nan     |          nan     |         nan     |         nan     |        nan     |       0.154 |
| oracle_verbosity+coherence+length            |       2.430 |      nan     |       nan     |       nan     |           nan     |          nan     |       0.803 |          nan     |         nan     |         nan     |        nan     |      -0.461 |
| oracle_verbosity+coherence+rules_mean+length |       2.426 |      nan     |       nan     |       nan     |            -0.065 |          nan     |       0.807 |           -0.010 |         nan     |           0.006 |        nan     |      -0.457 |
| oracle_verbosity+length                      |     nan     |      nan     |       nan     |       nan     |           nan     |          nan     |       0.768 |          nan     |         nan     |         nan     |        nan     |      -0.568 |
| rules_mean+length                            |     nan     |      nan     |       nan     |       nan     |            -0.086 |          nan     |       0.367 |           -0.162 |         nan     |           0.039 |        nan     |     nan     |
| rules_sum+length                             |     nan     |      nan     |       nan     |       nan     |           nan     |            0.067 |       0.292 |          nan     |          -0.162 |         nan     |          0.084 |     nan     |

## eda_score_dist

|            |   q0.1 |   q0.25 |   q0.5 |   q0.75 |   q0.9 |   mean |   frac_lt_0.05 |   frac_gt_0.5 |   frac_gt_0.9 |
|:-----------|-------:|--------:|-------:|--------:|-------:|-------:|---------------:|--------------:|--------------:|
| redundant  |  0.001 |   0.004 |  0.031 |   0.164 |  0.561 |  0.155 |          0.570 |         0.112 |         0.051 |
| restates   |  0.000 |   0.001 |  0.007 |   0.050 |  0.210 |  0.075 |          0.749 |         0.043 |         0.015 |
| irrelevant |  0.010 |   0.042 |  0.176 |   0.340 |  0.507 |  0.219 |          0.275 |         0.104 |         0.003 |
| slop       |  0.053 |   0.155 |  0.339 |   0.572 |  0.846 |  0.390 |          0.096 |         0.313 |         0.081 |

## eda_hist

|       |   redundant |   restates |   irrelevant |   slop |
|------:|------------:|-----------:|-------------:|-------:|
| 0.000 |       0.570 |      0.749 |        0.275 |  0.096 |
| 0.050 |       0.106 |      0.079 |        0.106 |  0.079 |
| 0.100 |       0.062 |      0.041 |        0.079 |  0.069 |
| 0.150 |       0.042 |      0.027 |        0.078 |  0.066 |
| 0.200 |       0.030 |      0.019 |        0.083 |  0.069 |
| 0.250 |       0.023 |      0.013 |        0.075 |  0.069 |
| 0.300 |       0.018 |      0.010 |        0.067 |  0.067 |
| 0.350 |       0.014 |      0.008 |        0.055 |  0.063 |
| 0.400 |       0.012 |      0.007 |        0.044 |  0.058 |
| 0.450 |       0.011 |      0.005 |        0.035 |  0.051 |
| 0.500 |       0.009 |      0.004 |        0.028 |  0.046 |
| 0.550 |       0.009 |      0.004 |        0.022 |  0.039 |
| 0.600 |       0.007 |      0.004 |        0.016 |  0.035 |
| 0.650 |       0.007 |      0.003 |        0.012 |  0.028 |
| 0.700 |       0.007 |      0.003 |        0.009 |  0.025 |
| 0.750 |       0.007 |      0.003 |        0.007 |  0.022 |
| 0.800 |       0.007 |      0.004 |        0.005 |  0.020 |
| 0.850 |       0.007 |      0.004 |        0.003 |  0.018 |
| 0.900 |       0.010 |      0.006 |        0.002 |  0.021 |
| 0.950 |       0.041 |      0.009 |        0.001 |  0.060 |

## eda_cofire

|            |   spearman_redundant |   spearman_restates |   spearman_irrelevant |   p_fire_given_redundant |   p_fire_given_restates |   p_fire_given_irrelevant |
|:-----------|---------------------:|--------------------:|----------------------:|-------------------------:|------------------------:|--------------------------:|
| redundant  |                1.000 |               0.198 |                 0.122 |                    1.000 |                   0.081 |                     0.084 |
| restates   |                0.198 |               1.000 |                -0.075 |                    0.210 |                   1.000 |                     0.037 |
| irrelevant |                0.122 |              -0.075 |                 1.000 |                    0.089 |                   0.015 |                     1.000 |

## eda_position

| pos_bin   |   redundant |   restates |   irrelevant |   slop |         n |
|:----------|------------:|-----------:|-------------:|-------:|----------:|
| first     |       0.000 |      0.206 |        0.074 |  0.272 | 12707.000 |
| 0-20%     |       0.087 |      0.091 |        0.213 |  0.345 | 23277.000 |
| 20-40%    |       0.137 |      0.065 |        0.234 |  0.378 | 28495.000 |
| 40-60%    |       0.179 |      0.059 |        0.242 |  0.411 | 28633.000 |
| 60-80%    |       0.205 |      0.055 |        0.244 |  0.429 | 28495.000 |
| 80-100%   |       0.259 |      0.055 |        0.219 |  0.449 | 20875.000 |
| last      |       0.166 |      0.038 |        0.239 |  0.390 | 12707.000 |

## eda_by_length

| len_q   |   redundant_mean |   restates_mean |   irrelevant_mean |   slop_mean |   n_sentences |   median_words |
|:--------|-----------------:|----------------:|------------------:|------------:|--------------:|---------------:|
| Q1      |            0.037 |           0.109 |             0.204 |       0.320 |         2.696 |         41.000 |
| Q2      |            0.091 |           0.080 |             0.220 |       0.349 |         7.202 |        130.000 |
| Q3      |            0.108 |           0.066 |             0.222 |       0.352 |        10.450 |        211.000 |
| Q4      |            0.128 |           0.076 |             0.216 |       0.369 |        13.385 |        295.000 |
| Q5      |            0.176 |           0.074 |             0.210 |       0.397 |        21.588 |        454.000 |

## eda_by_transform

| transform_task   |   redundant_mean |   restates_mean |   irrelevant_mean |   slop_mean |   words |         n |
|:-----------------|-----------------:|----------------:|------------------:|------------:|--------:|----------:|
| False            |            0.106 |           0.091 |             0.215 |       0.364 | 234.019 | 12693.000 |
| True             |            0.122 |           0.000 |             0.212 |       0.307 | 248.804 |  1542.000 |

## eda_response_any

|            |   frac_responses_any_gt_0.5 |
|:-----------|----------------------------:|
| redundant  |                       0.392 |
| restates   |                       0.288 |
| irrelevant |                       0.494 |
| slop       |                       0.802 |

## eda_chosen_rejected

|                 |   chosen_mean |   rejected_mean |   mean_diff |   frac_chosen_lower |   frac_tie |   frac_chosen_higher |
|:----------------|--------------:|----------------:|------------:|--------------------:|-----------:|---------------------:|
| redundant_mean  |         0.108 |           0.108 |      -0.001 |               0.473 |      0.010 |                0.516 |
| restates_mean   |         0.081 |           0.081 |      -0.000 |               0.420 |      0.110 |                0.470 |
| irrelevant_mean |         0.211 |           0.218 |      -0.007 |               0.503 |      0.002 |                0.495 |
| slop_mean       |         0.353 |           0.362 |      -0.009 |               0.502 |      0.002 |                0.496 |
| redundant_sum   |         1.741 |           1.693 |       0.048 |               0.456 |      0.010 |                0.534 |
| restates_sum    |         0.863 |           0.787 |       0.076 |               0.399 |      0.110 |                0.491 |
| irrelevant_sum  |         2.515 |           2.331 |       0.184 |               0.462 |      0.002 |                0.536 |
| slop_sum        |         4.441 |           4.170 |       0.271 |               0.460 |      0.002 |                0.538 |
| log_words       |         5.194 |           5.031 |       0.163 |               0.411 |      0.005 |                0.584 |

## eda_chosen_rejected_attrs

|             |   chosen_mean |   rejected_mean |   frac_chosen_lower |   frac_tie |   frac_chosen_higher |
|:------------|--------------:|----------------:|--------------------:|-----------:|---------------------:|
| helpfulness |         3.624 |           1.942 |               0.018 |      0.157 |                0.825 |
| correctness |         3.665 |           2.093 |               0.019 |      0.207 |                0.775 |
| coherence   |         3.894 |           3.340 |               0.026 |      0.533 |                0.441 |
| complexity  |         1.714 |           1.611 |               0.102 |      0.709 |                0.188 |
| verbosity   |         1.975 |           1.950 |               0.243 |      0.464 |                0.293 |

## eda_corpus

|                               |      value |
|:------------------------------|-----------:|
| responses                     |  14235.000 |
| sentences_kept                | 157318.000 |
| median_sentences_per_response |      9.000 |
| median_words_per_response     |    211.000 |
| frac_transform                |      0.108 |
