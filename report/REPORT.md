# Comparing a Basic RNN and an LSTM for Daily Temperature Forecasting

**Course:** Deep Learning 6A & 6B · **Assignment 3, Project Part B** · **Author:** Maham

## 1. Problem statement
Recurrent networks process sequences one step at a time while carrying a hidden state. A basic (Elman) RNN is simple but struggles to remember information over long spans because gradients vanish when back-propagated through many time steps. The LSTM adds a gated memory cell designed to fix this. This project trains both architectures on the **same sequence dataset, with the same data splits, optimiser, width and seeds**, and compares accuracy, stability, cost and behaviour as the input sequence gets longer.

**Task:** given the minimum temperatures of the previous *L* days, predict the next day's minimum temperature (one-step-ahead regression).

## 2. Dataset
* **Daily Minimum Temperatures in Melbourne, Australia, 1981–1990** — 3,650 daily values (secondary dataset; Australian Bureau of Meteorology data, distributed in Jason Brownlee's public datasets collection). File: `data/daily-min-temperatures.csv`.
* The series has strong yearly seasonality plus day-to-day noise, so it is predictable but not trivially so.
* **Split (chronological, no shuffling):** 70% train (2,555 days), 15% validation, 15% test (the final ~1.4 years). Chronological splitting avoids leaking the future into training.
* **Scaling:** min-max scaling with the minimum and maximum taken from the training part only.
* **Windows:** sliding windows of length *L* (main experiment *L* = 30) → input shape `(L, 1)`, target = next day.

## 3. Models
Both models have one recurrent layer with **32 units** followed by a `Dense(1)` output.

| | Basic RNN | LSTM |
|---|---|---|
| Update | h_t = tanh(W_x x_t + W_h h_{t-1} + b) | gates i, f, o and candidate g; c_t = f·c_{t-1} + i·g; h_t = o·tanh(c_t) |
| Trainable parameters | 1,121 | 4,385 |

The LSTM has about 4× the parameters at equal width because it learns four sets of weights (three gates plus the candidate) per unit.

**Training setup (identical for both):** Adam, learning rate 1e-3, MSE loss, batch size 64, up to 60 epochs with early stopping (patience 8, best weights restored), TensorFlow/Keras, CPU only, seed 42 for the main run.

## 4. Results
Errors are in °C on the **held-out test set**. The "Naive" row predicts tomorrow = today.

### 4.1 Main experiment (L = 30, seed 42)
| Model | MAE | RMSE | R² | Parameters | Epochs | Train time |
|---|---|---|---|---|---|---|
| Naive (yesterday) | 2.038 | 2.574 | 0.564 | – | – | – |
| Basic RNN | **1.812** | **2.308** | **0.650** | 1,121 | 19 | 5.7 s |
| LSTM | 1.825 | 2.370 | 0.630 | 4,385 | 19 | 8.0 s |

Both networks beat the naive baseline clearly (about 11% lower MAE). In this single run the RNN is marginally ahead of the LSTM (0.013 °C MAE), which is within seed-to-seed noise, so we do not draw a conclusion from one run.

![Predictions](predictions.png)
![Training curves](loss_curves.png)

### 4.2 Window-length study (3 seeds each, mean ± std of test MAE, °C)
| Window L | RNN MAE | LSTM MAE | RNN R² | LSTM R² | Mean train time RNN / LSTM |
|---|---|---|---|---|---|
| 7 | **1.754 ± 0.001** | 1.773 ± 0.011 | 0.665 | 0.659 | 7.0 s / 11.5 s |
| 30 | 1.777 ± 0.019 | **1.746 ± 0.008** | 0.661 | 0.672 | 13.3 s / 17.7 s |
| 90 | 1.752 ± 0.005 | **1.729 ± 0.002** | 0.670 | 0.679 | 18.5 s / 37.5 s |

![Comparison](comparison.png)

## 5. Discussion
1. **Accuracy.** The two models are very close. The basic RNN is slightly better with a short 7-day window; the LSTM is slightly better with 30 and 90 days, and its best result (L = 90, MAE 1.729 °C) is the best of all configurations. The gaps are at most about 0.03 °C, comparable to the seed-to-seed spread for the RNN, so the honest summary is "LSTM has a small, consistent edge on longer windows, not a decisive one".
2. **Stability.** The LSTM's standard deviation across seeds is smaller at L = 30 and L = 90 (0.008 vs 0.019, 0.002 vs 0.005), consistent with gating giving smoother optimisation.
3. **Cost.** The LSTM has about 3.9× the parameters and trains 1.3× to 2× slower; at L = 90 it takes about twice as long as the RNN for a ~1.3% MAE improvement.
4. **Why the difference is small here.** Tomorrow's minimum temperature depends mostly on the last few days plus the season. That is a short-memory problem, which a basic RNN handles adequately, so the LSTM's long-term-memory advantage has little to exploit. A task with long-range dependencies (long text, long-lag signals) would be expected to separate the models more.
5. **Learning dynamics.** Both models converge in roughly 19 epochs and show no strong over-fitting thanks to early stopping.

## 6. Limitations
* One dataset, one location, one-step-ahead forecasting; results may differ on other sequence tasks.
* Only 3 seeds in the window study and a fixed hidden size of 32; no hyper-parameter search per model, so each model may be slightly under-tuned.
* Univariate input only (no calendar features such as day of year).

## 7. Conclusion
A basic RNN and an LSTM both learn useful temperature dynamics and clearly beat a persistence baseline. The LSTM gives a small and more stable gain at longer input windows, at the price of roughly four times the parameters and up to twice the training time. For short-memory tasks like this one, the simple RNN is a competitive and cheaper choice.

## 8. Reproducibility and deployment
* Code: `src/train.py` (`python src/train.py` retrains everything; `--eval-only` reloads saved weights).
* Weights: `weights/rnn_model.keras`, `weights/lstm_model.keras` (+ `.weights.h5` and JSON copies).
* Demo: static site in `site/`, deployed on Vercel. The trained weights are exported to `site/model.json` and the RNN and LSTM forward passes are re-implemented in JavaScript (checked against Keras: maximum difference 7e-6 °C), so no server is needed.
