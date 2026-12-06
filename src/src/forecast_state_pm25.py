"""
Forecasting next-year state-level population-weighted PM2.5 in India (1998-2023):
simple baselines vs an LSTM (PyTorch).

Run from the repository root:
    python src/forecast_state_pm25.py

Inputs : data/state_year_pm25_climate_1998_2023.csv
Outputs: results/test_metrics.csv, results/lstm_seed_metrics.csv,
         results/state_test_rmse.csv, results/test_predictions.csv,
         results/figure_forecast_results.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "state_year_pm25_climate_1998_2023.csv"
OUT = ROOT / "results"

# ---------------- settings ----------------
WINDOW = 5                       # years of history used as input
TRAIN_END, VAL_END = 2014, 2017  # target years: train <= 2014, validation 2015-2017, test 2018-2023
SEEDS = [1, 2, 3, 4, 5]          # LSTM repeated with 5 random seeds
INPUTS = ["pm25", "temp_c", "log_precip", "rh_pct", "wind_ms"]


def load():
    d = pd.read_csv(DATA).sort_values(["state", "year"]).reset_index(drop=True)
    d["log_precip"] = np.log1p(d["precip_mm"])
    years = d.year.nunique()
    assert (d.groupby("state").year.count() == years).all(), "every state needs every year"
    return d


def windows(d, mu, sd):
    z = d.copy()
    z[INPUTS] = (d[INPUTS] - mu) / sd
    X, y, meta = [], [], []
    for st, g in z.groupby("state", sort=False):
        a = g[INPUTS].to_numpy(np.float32)
        raw = d.loc[g.index, "pm25"].to_numpy()
        for t in range(WINDOW, len(g)):
            X.append(a[t - WINDOW:t])
            y.append(a[t, 0])
            meta.append((st, int(g.year.iloc[t]), raw[t], raw[t - WINDOW:t]))
    meta = pd.DataFrame(meta, columns=["state", "year", "obs", "history"])
    return np.stack(X), np.array(y, np.float32), meta


def rmse(o, p): return float(np.sqrt(np.mean((o - p) ** 2)))
def mae(o, p): return float(np.mean(np.abs(o - p)))


class LSTM(nn.Module):
    def __init__(self, n_in, hidden=16, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


def train_lstm(X, y, tr, va, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    t = lambda a: torch.tensor(a)
    Xtr, ytr, Xva, yva = t(X[tr]), t(y[tr]), t(X[va]), t(y[va])
    m = LSTM(X.shape[2])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.MSELoss()
    g = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xtr, ytr),
                                     batch_size=32, shuffle=True, generator=g)
    best, state, wait = np.inf, None, 0
    for ep in range(500):
        m.train()
        for xb, yb in dl:
            opt.zero_grad(); lossf(m(xb), yb).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = lossf(m(Xva), yva).item()
        if v < best - 1e-5:
            best, wait, state = v, 0, {k: w.clone() for k, w in m.state_dict().items()}
        else:
            wait += 1
            if wait >= 30:
                break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        return m(t(X)).numpy(), ep + 1


def main():
    OUT.mkdir(exist_ok=True)
    d = load()
    # scaling from training-period years only (no information from later years)
    train_rows = d.year <= TRAIN_END - 1
    mu, sd = d.loc[train_rows, INPUTS].mean(), d.loc[train_rows, INPUTS].std()
    X, y, meta = windows(d, mu, sd)
    tr = (meta.year <= TRAIN_END).to_numpy()
    va = ((meta.year > TRAIN_END) & (meta.year <= VAL_END)).to_numpy()
    te = (meta.year > VAL_END).to_numpy()
    unz = lambda v: v * sd["pm25"] + mu["pm25"]
    obs = meta.obs.to_numpy()
    hist = np.stack(meta["history"].to_numpy())
    print(f"windows: train {tr.sum()}, validation {va.sum()}, test {te.sum()} "
          f"| states {meta.state.nunique()} | test years {meta.year[te].min()}-{meta.year[te].max()}")

    pred = {}
    pred["Persistence"] = hist[:, -1]
    pred["3-year mean"] = hist[:, -3:].mean(1)
    xs = np.arange(WINDOW)
    slope = ((xs - xs.mean()) * (hist - hist.mean(1, keepdims=True))).sum(1) / ((xs - xs.mean()) ** 2).sum()
    pred["Linear trend (5 y)"] = hist.mean(1) + slope * (WINDOW - xs.mean())

    # ridge on the flattened (already standardised) window; alpha chosen on validation
    Xf = X.reshape(len(X), -1)
    alphas = [0.1, 1, 10, 100]
    va_err = [rmse(obs[va], unz(Ridge(alpha=a).fit(Xf[tr], y[tr]).predict(Xf[va]))) for a in alphas]
    a_best = alphas[int(np.argmin(va_err))]
    pred["Ridge (lags)"] = unz(Ridge(alpha=a_best).fit(Xf[tr | va], y[tr | va]).predict(Xf))
    print(f"ridge alpha chosen on validation: {a_best}")

    seed_preds, seed_rows = [], []
    for s in SEEDS:
        p, ep = train_lstm(X, y, tr, va, s)
        p = unz(p); seed_preds.append(p)
        seed_rows.append({"seed": s, "epochs": ep, "test_RMSE": rmse(obs[te], p[te]),
                          "test_MAE": mae(obs[te], p[te])})
    seeds = pd.DataFrame(seed_rows)
    pred["LSTM (5-seed mean)"] = np.mean(seed_preds, axis=0)

    no2020 = te & (meta.year != 2020).to_numpy()
    res = pd.DataFrame({k: {"RMSE": rmse(obs[te], v[te]), "MAE": mae(obs[te], v[te]),
                            "RMSE_excl_2020": rmse(obs[no2020], v[no2020])}
                        for k, v in pred.items()}).T
    res["RMSE_vs_persistence_pct"] = 100 * (res.RMSE / res.loc["Persistence", "RMSE"] - 1)
    res = res.round(2)
    res.to_csv(OUT / "test_metrics.csv", index_label="model")
    seeds.round(3).to_csv(OUT / "lstm_seed_metrics.csv", index=False)
    print("\nTest period metrics (ug/m3):\n", res.to_string())
    print("\nLSTM by seed:\n", seeds.round(2).to_string(index=False))

    tp = meta.loc[te, ["state", "year", "obs"]].copy()
    for k, v in pred.items():
        tp[k] = v[te]
    tp.round(3).to_csv(OUT / "test_predictions.csv", index=False)
    st = tp.groupby("state").apply(lambda g: pd.Series(
        {f"RMSE_{k}": rmse(g.obs, g[k]) for k in pred}), include_groups=False).round(2)
    st.to_csv(OUT / "state_test_rmse.csv")
    better = (st["RMSE_LSTM (5-seed mean)"] < st["RMSE_Ridge (lags)"]).sum()
    print(f"\nLSTM lower RMSE than ridge in {better} of {len(st)} states")

    # ---------------- figure ----------------
    # Methods:
    # 1. State-year population-weighted PM2.5 (36 states/UTs, 1998-2023) with annual climate.
    # 2. Inputs: previous 5 years of PM2.5, temperature, log precipitation, humidity, wind.
    # 3. Target: next-year PM2.5; models trained on target years to 2014, tuned on 2015-2017.
    # 4. Panel a: RMSE over all test state-years (2018-2023); LSTM points are 5 random seeds.
    # 5. Panel b: observed PM2.5 and test-period forecasts for one example state (Uttar Pradesh).
    order = list(res.index)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.2]})
    yy = np.arange(len(order))[::-1]
    for yi, k in zip(yy, order):
        c = "#c0392b" if k.startswith("LSTM") else "#4a4a4a"
        a1.plot(res.loc[k, "RMSE"], yi, "o", color=c, ms=6, zorder=3)
        if k.startswith("LSTM"):
            a1.plot(seeds.test_RMSE, np.full(len(seeds), yi) + np.linspace(-0.15, 0.15, len(seeds)),
                    "o", mfc="none", color=c, ms=4, alpha=0.7)
    a1.set_yticks(yy, order)
    a1.set_xlabel("Test RMSE, 2018–2023 (µg/m³)")
    a1.set_title(f"Error by model (n = {te.sum()})", loc="left", pad=14)
    a1.set_xlim(0, res.RMSE.max() * 1.15)
    a1.text(0.02, 1.0, "lower = better", transform=a1.transAxes, ha="left", va="bottom",
            fontsize=7, color="#666666")
    show = "Uttar Pradesh" if "Uttar Pradesh" in set(d.state) else d.state.iloc[0]
    g = d[d.state == show]
    a2.plot(g.year, g.pm25, "-o", color="black", ms=3, lw=1, label="Observed")
    gt = tp[tp.state == show]
    a2.plot(gt.year, gt["Ridge (lags)"], "s--", color="#4a4a4a", ms=3, lw=1, label="Ridge forecast")
    a2.plot(gt.year, gt["LSTM (5-seed mean)"], "^-", color="#c0392b", ms=3, lw=1, label="LSTM forecast")
    a2.axvspan(VAL_END + 0.5, d.year.max() + 0.5, color="#eeeeee", zorder=0)
    a2.set_xlabel("Year"); a2.set_ylabel("PM2.5 (µg/m³)")
    a2.set_title(f"{show}: test period shaded", loc="left", pad=14)
    a2.legend(frameon=False, fontsize=7, loc="upper left")
    a2.margins(0.04)
    for ax, L in ((a1, "a"), (a2, "b")):
        ax.text(-0.18 if ax is a2 else -0.62, 1.10, L, transform=ax.transAxes, weight="bold", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(OUT / "figure_forecast_results.png", dpi=300, bbox_inches="tight")
    return fig


if __name__ == "__main__":
    main()
