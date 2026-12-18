Domain: Healthcare

Capstone: PharmEasy Healthcare Decision Intelligence (IIT Mandi, Minor in AI and Data Science). All data is synthetic, produced by `generate_data.py`; nothing here is real PharmEasy data and nothing here is clinical advice. Money is in Indian Rupees (INR).

## How to run

Requires Python 3.10 or newer. From a clean clone, run these commands from the repository root, in this order:

```
pip install -r requirements.txt
python generate_data.py
python part1.py
python part2.py
python part3.py
python part4.py
```

`generate_data.py` must print `800 10 170 e26b46e82f1a1af44dcabc133050802e` (rows, columns, number of no-shows, MD5 of the file). Each Part script regenerates its files in `outputs/` exactly. `common.py` is a helper imported by `part2.py` and `part4.py`; importing it runs nothing. All graded numbers are computed by code in this repository using only the Python standard library and NumPy (pinned in `requirements.txt`).

Repository layout: `data/records.csv`; `part1.py` to `part4.py`; `common.py`; `outputs/` with `part1_results.txt` to `part4_results.txt`, `part2_thresholds.csv`, `part2_knn_cv.csv`, `part3_segments.csv`, `part3_hierarchical.csv`, `part4_splits.csv`, `part4_voting.csv`, `part4_adaboost.csv` and `part4_architecture.csv`.

## Part 1 findings

All numbers are from `outputs/part1_results.txt`.

**R1.1 Planning claim.** The mean care-plan cost is 8.9382 (INR 8,938) with standard error 0.3243, giving a 95% interval of 8.3026 to 9.5738. For H0: mean = 8.0, z_stat = 2.8930, which is larger than the critical value 1.96, so H0 is rejected (reject_h0 = yes). A Type I error here would mean concluding that the average care-plan cost is not INR 8,000 when it really is INR 8,000. The gap is 8.9382 - 8.0 = 0.9382 column units, about INR 938 per patient (roughly 11.7% above plan). That is large enough to matter in practice: across 800 patients it is about INR 7.5 lakh of under-budgeting, so the difference is both statistically and practically meaningful.

**R1.2 Sample size.** To estimate the average within INR 500 at 95% confidence, n_required = 1293, but only 800 rows are available. With the current 800 rows the margin of error is about INR 636 (1.96 x 0.3243), so the planning team needs about 493 more records to reach the target precision, or must accept the wider margin.

**R1.3 Gradient descent.** gd_slope_gap = 0.0000 (below the 0.001 limit). Gradient descent reached the closed-form line because the squared-error cost has a single minimum, so small repeated downhill steps (the cost fell from gd_J0 = 163.9178 to gd_J100 = 40.3698, unchanged at gd_J500) end at the same line the formula gives directly: slope 0.6701 and intercept -3.6598 in both methods.

**R1.4 Funnel check.** resid_sd_ratio_raw = 3.7525 and resid_sd_ratio_log = 1.0396. The raw model shows a clear funnel: the spread of residuals in the upper half of fitted values (8.6891) is about 3.8 times that in the lower half (2.3155). The log-log model removes it: the ratio falls to about 1 (0.5369 against 0.5165), because the noise is proportional to the cost rather than a fixed amount.

**R1.5 Multiple regression.** Predictors in Task 1.7 with absolute coefficient above 0.05 are ln(X4) (1.1576), X2 missed visits (0.0940), X3 copay ratio (0.1067) and X6 chronic flag (0.1518). This is a mechanical rule on coefficients in different units, not a ranking of importance; for example X3 passes the threshold because it is measured on a 0-to-1 scale, where one unit is a very large step. The adjusted R-squared rises from loglog_adj_r2 = 0.6561 to mr_adj_r2 = 0.7403, so the extra predictors do earn their place.

## Part 2 findings

All numbers are from `outputs/part2_results.txt`, `part2_thresholds.csv` and `part2_knn_cv.csv`.

**R2.1 Learning rate.** After 200 updates the training losses, lowest to highest, are 0.3703 (eta = 1.0), 0.3776 (eta = 0.1) and 0.5091 (eta = 0.01): a learning rate that is too small learns very slowly and is still far from the minimum, while a large rate can reach it quickly here (although a rate that is too large can overshoot and bounce on other problems).

**R2.2 Weights.** The three predictors with the largest absolute weight are X3 copay burden (0.9013), X1 months registered (-0.5554) and X2 missed visits (0.5505). The largest odds ratio is odds_ratio_X3 = 2.4629: a patient whose out-of-pocket share of the bill is one standard deviation higher has about 2.5 times the odds of missing a scheduled appointment, other predictors fixed.

**R2.3 Accuracy and thresholds.** blind_accuracy = 0.7875 (predict "attends" for everyone) against tau_0.5_accuracy = 0.8042: the real model is only 1.7 points better, and the blind rule catches no no-shows at all, so accuracy rewards ignoring the minority class and is a weak score here. Lowering the threshold from 0.5 to 0.3 raised recall from 0.4706 to 0.7451 (24 to 38 of 51 no-shows caught) and lowered precision from 0.5455 to 0.4634 (more reminder calls to people who would have attended anyway).

**R2.4 Logistic versus KNN.** At tau = 0.3 the logistic model has f1 = 0.5714 and recall = 0.7451, while KNN (best K = 5) has knn_f1 = 0.3696 and knn_recall = 0.3333. The logistic model is clearly better: the nearest-neighbour majority vote behaves like a strict 0.5 cut-off on a class that is only about 21% of the records.

**R2.5 Deployment.** I would deploy the logistic regression with the cost-chosen threshold tau = 0.15 (cost_tau). On the test rows it costs INR 6,050 (cost_test_at_tau), compared with INR 11,800 at tau = 0.5 (cost_test_at_0.5) and INR 20,400 if nobody is flagged (cost_test_flag_nobody). The threshold was chosen on the training rows because the test rows must stay unseen; choosing it on the test rows would make the reported test cost optimistically biased and no longer an honest estimate for new patients.

## Part 3 findings

All numbers are from `outputs/part3_results.txt`, `part3_segments.csv` and `part3_hierarchical.csv`.

**R3.1 K-means and the elbow.** The four successive WCSS drops are WCSS(2) - WCSS(3) = 659.8282, WCSS(3) - WCSS(4) = 108.0739, WCSS(4) - WCSS(5) = 171.0575 and WCSS(5) - WCSS(6) = 45.5466. The big gain from 2 to 3 clusters and the much smaller next drop make elbow_k = 3, so K = 3 is supported. The drops do not shrink steadily (the 4-to-5 drop is larger than the 3-to-4 drop): the pinned starting rows give one reproducible solution, not necessarily the global optimum for every K.

**R3.2 Segments** (sizes 322, 255 and 223, adding to 800; named by how they use the service, not by any medical judgement):

- **Segment A, "Established steady patients"** (322 records; about 47.5 months registered, 1.95 missed visits, copay ratio 0.225, outcome_rate 0.0186). Action: keep standard automated reminders; no extra calls are needed.
- **Segment B, "High-bill frequent reschedulers"** (255 records; 6.07 missed visits, highest average bill 28.72 and highest mean care-plan cost 17.12, outcome_rate 0.2353). Action: offer flexible rescheduling and a care-plan review, since this group drives cost.
- **Segment C, "New high-copay low-adherence patients"** (223 records; 14.4 months registered, copay ratio 0.712, adherence 38.5, outcome_rate 0.4664). Action: early reminder calls and a payment-plan conversation during onboarding.

Segment C has the highest outcome_rate, 0.4664 (about 47% no-shows).

**R3.3 Hierarchical clustering.** At the cut, single linkage gives 4 clusters: {E2, E3, E6}, {E1}, {E4} and {E5}. Complete linkage gives 2 clusters: {E1, E4, E5} and {E2, E3, E6}. The two rules disagree because single linkage joins clusters through their closest pair, so its merge heights rise gently (1.3 up to 3.4) and the largest gap appears early; complete linkage uses the farthest pair, so the final merge between the two families jumps to 7.9, which shows two well-separated groups.

**R3.4 PCA.** Step 1 of PCA, the mean vector, is all zeros because the data was standardised first. PC1 is driven by X1 months registered (+0.5317), X3 copay ratio (-0.5187), X5 adherence (+0.4418), X2 missed visits (-0.4100) and X4 bill (-0.2916): it contrasts long-registered, adherent patients with high-copay, high-friction ones. Two components keep 75.9% of the variance (cumulative_ratio_2 = 0.7593), so components_for_80pct = 3 (cumulative 0.8616). The mean PC1 scores are +1.7773 for segment A, -0.7831 for B and -1.6709 for C, so PC1 orders the segments in the same way as their no-show rates, from lowest to highest.

## Part 4 findings

All numbers are from `outputs/part4_results.txt`, `part4_splits.csv`, `part4_voting.csv`, `part4_adaboost.csv` and `part4_architecture.csv`.

**R4.1 Best split.** The best split by both information gain (0.1252) and Gini gain (0.0606) is S4, "registered 24 months or less": it divides the 560 training rows into a yes side with a 45.7% no-show rate and a no side with only 8.9%, the most uneven (purest) children of the four candidates. A tree grown until every leaf is pure would overfit because it would memorise noise in the training rows and fail on new patients. One stopping rule is a maximum tree depth (another is a minimum number of samples per leaf).

**R4.2 Which model to ship.** I would ship the logistic regression. On the test rows its f1 is 0.5714 and recall 0.7451, against 0.5532 and 0.7647 for the one-question stump, 0.5507 and 0.7451 for soft voting, 0.5344 and 0.6863 for hard voting, and 0.3696 and 0.3333 for KNN. Combining models did not help: both votes score below logistic regression alone, because the weak KNN model pulls them down.

**R4.3 AdaBoost.** After round 1 normalisation the two misclassified points (3 and 7) have weight 0.2500 each, a total of 0.5000. Round 2 trusts h2 more than h1 because its weighted error is lower (round2_error = 0.1667 against round1_error = 0.2500), which gives it the larger weight (round2_alpha = 0.8047 against round1_alpha = 0.5493). The ensemble classifies 6 of the 8 points correctly (ensemble_accuracy = 0.7500).

**R4.4 Architecture sizing.**

Model A option 2 (convolutional network):

| Layer | Output shape (height x width x depth) | Parameters |
|---|---|---|
| cnn_conv1 (5x5, 6 filters, stride 1, padding 2) | 28 x 28 x 6 | 156 |
| ReLU, max-pool 2x2 stride 2 | 14 x 14 x 6 | 0 |
| cnn_conv2 (5x5, 16 filters, stride 1, padding 0) | 10 x 10 x 16 | 2,416 |
| ReLU, max-pool 2x2 stride 2 | 5 x 5 x 16 | 0 |
| flatten | 400 | 0 |
| cnn_dense1 (32 neurons, ReLU) | 32 | 12,832 |
| cnn_dense2 (10 neurons) | 10 | 330 |

cnn_total = 15,734, against mlp_total = 13,002 for the fully connected option (12,560 + 272 + 170). Convolution scales to large inputs: a fully connected layer on a 128 x 128 x 3 input with 1,024 neurons needs fc_layer_params = 50,332,672 parameters, while a convolutional layer with 64 filters of 3 x 3 needs only conv_layer_params = 1,792.

Model B (recurrent network): W_xh is 128 x 64, W_hh is 128 x 128 and W_hy is 16 x 128, with biases b_h (128) and b_y (16), so rnn_total = 26,768. This total does not grow with longer sequences because the same weights are reused at every time step.

For 10 classes I would use ReLU as the hidden-layer activation and softmax at the output with categorical cross-entropy loss.

A very deep plain network can stop learning in its early layers because the gradient is multiplied by many small numbers on its way back through the layers and shrinks towards zero (vanishing gradients). A skip connection adds a layer's input to its output, which gives the gradient a short direct path back to the early layers.

## Model-choice memo

To: Head of Scheduling Operations
Subject: Which no-show model to put into production

Recommendation: ship the logistic-regression model, flagging a patient for a reminder call when the predicted no-show probability is at least 0.15.

Why this model. On 240 held-out patients (51 real no-shows), logistic regression at a 0.3 cut-off scored F1 0.5714 and recall 0.7451, against 0.3696 and 0.3333 for nearest-neighbours. A one-question rule (registered 24 months or less) did surprisingly well at F1 0.5532, but combining models did not help: soft voting reached F1 0.5507 and hard voting 0.5344, both below logistic regression alone.

Threshold and cost. A wasted reminder costs INR 50 and an empty slot costs INR 400, so we should call generously. The 0.15 threshold was chosen on training rows only. On the test rows it costs INR 6,050, versus INR 11,800 at the default 0.5 and INR 20,400 if nobody is called, a saving of about 70% against doing nothing.

Limitation. Every figure comes from one synthetic dataset and one 240-row test split with only 51 no-shows, so real costs could move noticeably. Re-check the threshold on live data before relying on it.

Next builds. Neither the scan-routing network (Model A) nor the referral-note network (Model B) is worth building before this structured model is in production, because the structured model already answers today's scheduling question with data we hold.

## Limitations

1. **Synthetic data.** Every record comes from a generator with known rules, not from real PharmEasy patients. Real data would be messier (missing values, drift over time, unmeasured causes), so none of the costs, rates or effects here should be treated as a statement about the real business.
2. **One split and few positive test records.** All test results come from a single 240-row test set containing only 51 no-shows. Small changes in the split could move recall, F1 and the INR costs noticeably, and no confidence intervals are given for these test metrics.
3. **Threshold and costs depend on assumptions.** The threshold tau = 0.15 was tuned on training rows with the assumed costs of INR 50 per wasted call and INR 400 per empty slot. If the real costs differ, or patient behaviour shifts, the best threshold changes; the choice of K = 5 in KNN is also valid for the pinned folds only.
4. **Pinned procedures, not global optima.** K-means uses fixed starting rows, so the segments are one reproducible solution and not necessarily the best grouping; the hierarchical clustering uses a small supplied table of six cohorts, so its conclusions say little about the patient base itself.
5. **Simple model forms.** The logistic and regression models assume additive effects on the log-odds or log-cost scale and omit interactions. Weights are estimates from 560 rows: for example the insured flag has almost no weight here even though it is a modelled factor in the generator's design, so single coefficients should not be over-interpreted.
6. **Sizing, not building.** The neural-network sections (Models A and B) only count shapes and parameters; no network was trained, so nothing here shows that either model would perform well.
7. **Scheduling only.** Nothing in this analysis is clinical advice, and no model here diagnoses or treats anyone; the models only help decide whom to remind before an appointment.
