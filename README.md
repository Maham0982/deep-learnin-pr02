# RNN vs LSTM — Daily Minimum Temperature Forecasting
Deep Learning 6A & 6B · Assignment 3 · Project Part (B). A basic RNN and an LSTM are trained on the same sequence dataset and compared.

**Live demo:** _paste your Vercel URL_ · **Report:** [report/REPORT.md](report/REPORT.md) · **Slides:** [presentation/RNN_vs_LSTM.pptx](presentation/RNN_vs_LSTM.pptx) · **Video:** _paste YouTube link_

## Results (test set, L = 30)
| Model | MAE °C | RMSE °C | R² | Params |
|---|---|---|---|---|
| Naive (tomorrow = today) | 2.038 | 2.574 | 0.564 | – |
| Basic RNN | 1.812 | 2.308 | 0.650 | 1,121 |
| LSTM | 1.825 | 2.370 | 0.630 | 4,385 |

Across 3 seeds and windows of 7/30/90 days the LSTM is slightly better and more stable on longer windows (best: L=90, MAE 1.729), the RNN on the 7-day window. See the report.

## Structure
```
data/        daily-min-temperatures.csv (3,650 days, Melbourne 1981-90)
src/train.py training, evaluation, plots, weight export
weights/     rnn_model.keras, lstm_model.keras, *.weights.h5, *_weights.json
results/     metrics.json, window_study.json, plots
site/        Vercel web demo (index.html + model.json, in-browser inference)
report/      REPORT.md
presentation/ RNN_vs_LSTM.pptx, video script
submission/  LinkedIn post, checklist
```
## Run
```bash
pip install -r requirements.txt
python src/train.py              # full pipeline (about 6 min on CPU)
python src/train.py --eval-only  # reload saved weights, print test metrics
```
## Load the weights
```python
from tensorflow.keras.models import load_model
rnn  = load_model("weights/rnn_model.keras")
lstm = load_model("weights/lstm_model.keras")
# input: (batch, 30, 1) of min-max scaled temperatures, scale = (t - lo) / (hi - lo); lo/hi are in site/model.json
```
## Deploy (Vercel)
Import the repo, set **Root Directory** to `site`, Framework **Other**, no build command.

## Dataset
Daily Minimum Temperatures in Melbourne (secondary dataset, Australian Bureau of Meteorology via Jason Brownlee's public datasets): https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv
