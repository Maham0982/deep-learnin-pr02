"""RNN vs LSTM on Daily Minimum Temperatures (Melbourne, 1981-1990).
Task: given the last L days, predict the next day's minimum temperature.
Usage:  python src/train.py            # full pipeline: train, study, plots, export
        python src/train.py --eval-only # reload saved weights and re-print test metrics
        (stages for slow machines: main | study 7 | study 30 | study 90 | finish)
"""
import os, sys, json, time, random
import numpy as np, pandas as pd
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models, callbacks

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)
UNITS, EPOCHS, BATCH, LR, MAIN_L, MAIN_SEED = 32, 60, 64, 1e-3, 30, 42

def seed_all(s):
    random.seed(s); np.random.seed(s); tf.random.set_seed(s)

def load():
    df = pd.read_csv(P("data", "daily-min-temperatures.csv"))
    return df["Date"].values, df["Temp"].values.astype("float32")

def windows(x, L):
    X = np.stack([x[i:i + L] for i in range(len(x) - L)])[..., None]
    return X, x[L:]

def prep(L):
    dates, t = load()
    n = len(t); a, b = int(n * .7), int(n * .85)          # chronological 70/15/15
    lo, hi = float(t[:a].min()), float(t[:a].max())       # scaler fit on train only
    s = (t - lo) / (hi - lo)
    sp = lambda lo_, hi_: windows(s[max(lo_ - L, 0):hi_], L)
    return dict(train=sp(0, a), val=sp(a, b), test=sp(b, n), lo=lo, hi=hi,
                test_dates=dates[b:], raw=t, b=b)

def build(kind, L):
    cell = layers.SimpleRNN if kind == "rnn" else layers.LSTM
    m = models.Sequential([layers.Input((L, 1)), cell(UNITS, name=kind), layers.Dense(1, name="out")])
    m.compile(tf.keras.optimizers.Adam(LR), "mse")
    return m

def metrics(y, p, lo, hi):
    y, p = y * (hi - lo) + lo, p.ravel() * (hi - lo) + lo
    e = y - p
    return dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())),
                R2=float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()))

def run(kind, L, seed, d):
    seed_all(seed); m = build(kind, L)
    es = callbacks.EarlyStopping(patience=8, restore_best_weights=True)
    t0 = time.time()
    h = m.fit(*d["train"], validation_data=d["val"], epochs=EPOCHS, batch_size=BATCH, callbacks=[es], verbose=0)
    sec = time.time() - t0
    r = metrics(d["test"][1], m.predict(d["test"][0], verbose=0), d["lo"], d["hi"])
    r.update(train_seconds=sec, epochs_run=len(h.history["loss"]), params=int(m.count_params()))
    return m, h.history, r

def main():
    d = prep(MAIN_L)
    for k in ("rnn", "lstm"):
        m = models.load_model(P("weights", f"{k}_model.keras"))
        print(k.upper(), metrics(d["test"][1], m.predict(d["test"][0], verbose=0), d["lo"], d["hi"]))

def stage_main():
    d = prep(MAIN_L); out, hist = {}, {}
    for k in ("rnn", "lstm"):
        m, hist[k], out[k] = run(k, MAIN_L, MAIN_SEED, d)
        m.save(P("weights", f"{k}_model.keras")); m.save_weights(P("weights", f"{k}.weights.h5")); print(k.upper(), out[k], flush=True)
    out["naive_baseline"] = metrics(d["test"][1][1:], d["test"][0][1:, -1, 0], d["lo"], d["hi"])
    json.dump(dict(config=dict(units=UNITS, epochs=EPOCHS, batch=BATCH, lr=LR, window=MAIN_L, seed=MAIN_SEED), main=out), open(P("results", "metrics.json"), "w"), indent=2)
    json.dump({k: {a: [float(v) for v in b] for a, b in h.items()} for k, h in hist.items()}, open(P("results", "history.json"), "w"))

def stage_study(L):
    dl = prep(L); res = {}
    for k in ("rnn", "lstm"):
        rs = [run(k, L, s, dl)[2] for s in (1, 2, 3)]
        res[k] = {m: [float(np.mean([r[m] for r in rs])), float(np.std([r[m] for r in rs]))] for m in ("MAE", "RMSE", "R2")}
        res[k]["train_seconds"] = float(np.mean([r["train_seconds"] for r in rs])); print("L", L, k, res[k]["MAE"], flush=True)
    json.dump(res, open(P("results", f"_study_{L}.json"), "w"))

def stage_finish():
    d = prep(MAIN_L); M = json.load(open(P("results", "metrics.json"))); out = M["main"]; naive = out["naive_baseline"]
    hist = json.load(open(P("results", "history.json")))
    study = {L: json.load(open(P("results", f"_study_{L}.json"))) for L in (7, 30, 90)}
    json.dump(study, open(P("results", "window_study.json"), "w"), indent=2)
    for L in (7, 30, 90): os.remove(P("results", f"_study_{L}.json"))
    mods = {k: models.load_model(P("weights", f"{k}_model.keras")) for k in ("rnn", "lstm")}
    yt = d["test"][1]
    plt.figure(figsize=(7, 4))
    for k, c in (("rnn", "tab:orange"), ("lstm", "tab:blue")):
        plt.plot(hist[k]["val_loss"], c=c, label=f"{k.upper()} val"); plt.plot(hist[k]["loss"], c=c, ls="--", alpha=.5, label=f"{k.upper()} train")
    plt.xlabel("epoch"); plt.ylabel("MSE (scaled)"); plt.legend(); plt.title("Training curves"); plt.tight_layout(); plt.savefig(P("results", "loss_curves.png"), dpi=140); plt.close()
    sc = lambda a: a * (d["hi"] - d["lo"]) + d["lo"]
    pr = {k: sc(mods[k].predict(d["test"][0], verbose=0).ravel()) for k in mods}; ytc = sc(yt)
    plt.figure(figsize=(9, 4)); plt.plot(ytc[-120:], "k", label="Actual"); plt.plot(pr["rnn"][-120:], c="tab:orange", label="RNN"); plt.plot(pr["lstm"][-120:], c="tab:blue", label="LSTM")
    plt.ylabel("deg C"); plt.xlabel("last 120 test days"); plt.legend(); plt.title("Predictions vs actual"); plt.tight_layout(); plt.savefig(P("results", "predictions.png"), dpi=140); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6)); Ls = [7, 30, 90]
    for k, c in (("rnn", "tab:orange"), ("lstm", "tab:blue")):
        ax[0].errorbar(Ls, [study[L][k]["MAE"][0] for L in Ls], [study[L][k]["MAE"][1] for L in Ls], c=c, marker="o", capsize=3, label=k.upper())
    ax[0].axhline(naive["MAE"], c="gray", ls=":", label="Naive"); ax[0].set_xlabel("input window (days)"); ax[0].set_ylabel("test MAE (deg C)"); ax[0].legend(); ax[0].set_title("Window-length study (3 seeds)")
    ax[1].bar(["RNN", "LSTM"], [out["rnn"]["train_seconds"], out["lstm"]["train_seconds"]], color=["tab:orange", "tab:blue"]); ax[1].set_ylabel("train seconds"); ax[1].set_title("Training time (L=30)")
    plt.tight_layout(); plt.savefig(P("results", "comparison.png"), dpi=140); plt.close()
    w = lambda m, n: [a.tolist() for a in m.get_layer(n).get_weights()]
    pack = lambda k: dict(zip(["Wx", "Wh", "b"], w(mods[k], k))) | dict(zip(["Wo", "bo"], w(mods[k], "out")))
    ex = dict(window=MAIN_L, units=UNITS, lo=d["lo"], hi=d["hi"], metrics=out, study=study, rnn=pack("rnn"), lstm=pack("lstm"),
              samples=[dict(date=str(d["test_dates"][i]), history=[round(float(v), 1) for v in d["raw"][d["b"] + i - MAIN_L: d["b"] + i]], actual=float(ytc[i]),
                            rnn=float(pr["rnn"][i]), lstm=float(pr["lstm"][i])) for i in range(0, len(ytc), 6)])
    json.dump(ex, open(P("site", "model.json"), "w"), separators=(",", ":"))
    for k in ("rnn", "lstm"): json.dump(pack(k) | {"kind": k}, open(P("weights", f"{k}_weights.json"), "w"))

if __name__ == "__main__":
    a = sys.argv[1:]
    if "--eval-only" in a: main()
    elif a[:1] == ["main"]: stage_main()
    elif a[:1] == ["study"]: stage_study(int(a[1]))
    elif a[:1] == ["finish"]: stage_finish()
    else: stage_main(); [stage_study(L) for L in (7, 30, 90)]; stage_finish()
