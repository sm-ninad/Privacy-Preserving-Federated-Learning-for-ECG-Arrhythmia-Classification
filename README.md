# Privacy-Preserving Federated Learning for ECG Arrhythmia Classification

Five-class heartbeat classification on MIT-BIH with a 1D-CNN, comparing centralized, federated (FedAvg, FedProx) and local-only training. In the federated setups, signals stay with each simulated client and only model weights are aggregated.

## Repository contents

| Path | Content |
|---|---|
| `ecg-arythmia-classification.ipynb` | Kaggle notebook with the training log of the reported run |
| `data.py` | Loading, cleaning and normalization |
| `partition.py` | IID, Non-IID and train/validation splits |
| `model.py` | 1D-CNN |
| `train.py` | Local training, FedAvg, FedProx, baselines and metrics |
| `report.py` | Tables and figures |
| `main.py` | Runs all experiments |
| `results/` | Metrics, per-round history, figures and run configuration |

## How to run

### On Kaggle

1. Open the notebook in Kaggle.
2. Add the dataset [`shayanfazeli/heartbeat`](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) with **Add Input**.
3. Set the accelerator to **GPU T4 x2** (one GPU is used).
4. Run all cells. The quick-test cell is optional.

### Locally

1. `pip install -r requirements.txt`
2. Put `mitbih_train.csv` and `mitbih_test.csv` from the dataset above in `data/`.
3. `python main.py`

## Dataset

[ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat): pre-segmented MIT-BIH beats of 187 samples.

| Set | N | S | V | F | Q | Total |
|---|---|---|---|---|---|---|
| Train | 72,471 | 2,223 | 5,788 | 641 | 6,431 | 87,554 |
| Test | 18,118 | 556 | 1,448 | 162 | 1,608 | 21,892 |

The data is strongly imbalanced: about 83% of beats are class N.

## Method

- **Cleaning:** rows with NaN/inf values, invalid labels or flat signals are dropped (none were found).
- **Normalization:** per-beat z-score.
- **Test set:** `mitbih_test.csv`, never used for training. All final values are from round 20.
- **Clients:** K = 5, all taking part in every round (C = 1.0).
- **IID split:** stratified, so every client has the same class mix.
- **Non-IID split:** Dirichlet (alpha = 0.5) label and quantity skew.
- **Local validation:** 10% of each client's shard, stratified.
- **Model:** three Conv1D blocks (32, 64, 128 channels) with GroupNorm, then a small dense head. 101,637 parameters.
- **Training:** R = 20 rounds, E = 1 local epoch, Adam (lr 0.001), batch size 128, cross-entropy without class weights, seed 42.

| Experiment | Description |
|---|---|
| `centralized` | Pooled training data, 20 epochs (reference upper bound) |
| `fedavg_iid` | FedAvg on the IID split |
| `fedavg_noniid` | FedAvg on the Non-IID split |
| `fedprox_noniid` | FedProx (mu = 0.01) on the Non-IID split |
| `local_noniid` | Each client trains alone; metrics are the average of the 5 client models |

In federated runs the Adam optimizer restarts for each client every round. Centralized and local-only training keep the optimizer state.

### Client data

![Beats per class for each client](results/client_distribution.png)

Non-IID shard sizes (before the validation split):

| Client | N | S | V | F | Q | Total |
|---|---|---|---|---|---|---|
| 1 | 77 | 99 | 1,696 | 17 | 2,894 | 4,783 |
| 2 | 24 | 145 | 642 | 1 | 129 | 941 |
| 3 | 18,265 | 1,415 | 2,737 | 75 | 158 | 22,650 |
| 4 | 19,789 | 396 | 149 | 173 | 3,056 | 23,563 |
| 5 | 34,316 | 168 | 564 | 375 | 194 | 35,617 |

## Results

### Final test metrics

| Experiment | Accuracy | Precision (macro) | Precision (weighted) | Recall (macro) | Recall (weighted) | F1 (macro) | F1 (weighted) | ROC-AUC (macro) | PR-AUC (macro) |
|---|---|---|---|---|---|---|---|---|---|
| Centralized | 0.9857 | 0.9550 | 0.9854 | 0.8885 | 0.9857 | 0.9181 | 0.9851 | 0.9946 | 0.9545 |
| FedAvg IID | 0.9816 | 0.9180 | 0.9815 | 0.8775 | 0.9816 | 0.8928 | 0.9809 | 0.9907 | 0.9299 |
| FedAvg Non-IID | 0.9795 | 0.9240 | 0.9793 | 0.8727 | 0.9795 | 0.8931 | 0.9787 | 0.9911 | 0.9365 |
| FedProx Non-IID | 0.9778 | 0.9314 | 0.9776 | 0.8506 | 0.9778 | 0.8844 | 0.9767 | 0.9893 | 0.9245 |
| Local-only Non-IID | 0.7547 | 0.6940 | 0.9299 | 0.7558 | 0.7547 | 0.6536 | 0.7676 | 0.9544 | 0.8058 |

### Per-class recall

| Experiment | N | S | V | F | Q |
|---|---|---|---|---|---|
| Centralized | 0.9968 | 0.7500 | 0.9606 | 0.7469 | 0.9882 |
| FedAvg IID | 0.9958 | 0.6691 | 0.9406 | 0.7963 | 0.9857 |
| FedAvg Non-IID | 0.9970 | 0.6547 | 0.9261 | 0.8272 | 0.9583 |
| FedProx Non-IID | 0.9983 | 0.6295 | 0.9033 | 0.7654 | 0.9565 |
| Local-only Non-IID | 0.7312 | 0.6784 | 0.8916 | 0.5321 | 0.9456 |

### Per-class F1

| Experiment | N | S | V | F | Q |
|---|---|---|---|---|---|
| Centralized | 0.9929 | 0.8407 | 0.9567 | 0.8094 | 0.9910 |
| FedAvg IID | 0.9908 | 0.7807 | 0.9514 | 0.7522 | 0.9888 |
| FedAvg Non-IID | 0.9895 | 0.7663 | 0.9484 | 0.7836 | 0.9778 |
| FedProx Non-IID | 0.9884 | 0.7543 | 0.9403 | 0.7631 | 0.9759 |
| Local-only Non-IID | 0.7785 | 0.4978 | 0.6844 | 0.4639 | 0.8436 |

### Performance against communication round

![Test macro F1 by round](results/curve_test_f1_macro.png)

![Test accuracy by round](results/curve_test_accuracy.png)

### Confusion matrices

| Centralized | FedAvg IID |
|---|---|
| ![Centralized](results/centralized/confusion_matrix.png) | ![FedAvg IID](results/fedavg_iid/confusion_matrix.png) |
| **FedAvg Non-IID** | **FedProx Non-IID** |
| ![FedAvg Non-IID](results/fedavg_noniid/confusion_matrix.png) | ![FedProx Non-IID](results/fedprox_noniid/confusion_matrix.png) |

Local-only (summed over the 5 client models):

![Local-only](results/local_noniid/confusion_matrix.png)

### System metrics: communication cost

The model has 101,637 parameters, about 0.41 MB as 32-bit floats. In each round every client downloads the global model and uploads its update. Values are calculated from model size and exclude protocol overhead.

| Experiment | Per round (5 clients) | Total (20 rounds) |
|---|---|---|
| FedAvg IID, FedAvg Non-IID, FedProx | 4.07 MB | 81.3 MB |
| Local-only | 0 MB | 0 MB |

Centralized training exchanges no model weights but requires clients to send their raw signals to one place. Training time was not recorded.

## Discussion

### IID vs Non-IID gap

The final gap between FedAvg IID and FedAvg Non-IID is very small.

| Metric | IID | Non-IID | IID minus Non-IID |
|---|---|---|---|
| Accuracy | 0.9816 | 0.9795 | 0.0021 |
| Macro F1 | 0.8928 | 0.8931 | -0.0003 |
| Macro recall | 0.8775 | 0.8727 | 0.0048 |

Both first pass a macro F1 of 0.85 at round 6. A likely reason is that clients 3, 4 and 5 hold about 93% of the data and contain all five classes, and FedAvg weights clients by sample count. Full participation and one local epoch also limit how far client models drift apart. These explanations were not tested separately. A smaller alpha, more local epochs or partial participation could show a larger gap.

### Effect on individual classes

Under Non-IID data, recall fell for Q (0.986 to 0.958), V (0.941 to 0.926) and S (0.669 to 0.655), and rose for F (0.796 to 0.827). F has only 162 test beats, so small differences there should be read with care.

S is the hardest class in every federated run. FedAvg Non-IID labels 179 of 556 S beats (32%) as N, compared with 128 (23%) for centralized training.

### FedProx

FedProx did not improve on FedAvg here: macro F1 was 0.8844 against 0.8931. Only mu = 0.01 and one seed were tried, so this does not show that FedProx is worse in general.

### Federated vs centralized and local-only

Centralized training reached the highest macro F1 (0.9181), about 0.025 above FedAvg, and reached 0.85 by round 2. Local-only models averaged 0.6536. On this split, sharing model weights recovers most of the benefit of pooling data without moving raw signals.

## Limitations

- The dataset has no patient IDs, so beats from one patient may appear in both training and test sets. Scores are likely higher than they would be on new patients.
- Each experiment was run with one seed. Differences of a few thousandths may be noise.
- Federated learning keeps raw data local but gives no formal privacy guarantee. Model updates can leak information; differential privacy or secure aggregation would address this.
