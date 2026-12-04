# Market Coherence Dashboard

### *An add-on for [wess_hmm](https://github.com/kratu/wess_hmm)*

A live terminal dashboard for intraday index futures (NIFTY by default) that
answers a simple question: **is today's market structure clean enough to trust?**

Regime models tell you *what* the market is doing right now. This dashboard tracks
*how consistently* it has been doing it across the session. It condenses persistence,
stability, entropy and flip activity into one number, the
**Market Structure Coherence Score (MCS)**. It then maps that score to a band that a
strategy engine can act on: trade with full confidence, apply soft constraints, or
stand aside.

It pulls live bars from [OpenAlgo](https://openalgo.in), refreshes on a schedule
and only prints to the terminal. It never places orders.

![Market Coherence Matrix: terminal dashboard showing structural, micro, opportunity and risk metrics with the final MCS and routing band](mcs_dashboard_cover.png)

> **Requires wess_hmm.** This project does not include a regime model. It uses the
> hybrid HMM + Wasserstein inference engine and trained models from
> [wess_hmm](https://github.com/kratu/wess_hmm), and adds a second layer on top.

---

## What it adds

wess_hmm labels each bar of the session as **Trending**, **Range**, **Choppy** or
**Transitional**. A label on its own doesn't tell you whether the session has been
*coherent*. A morning that keeps flipping between Trending-Up and Trending-Down is
very different from one that trended cleanly for two hours.

The Market Coherence Dashboard scores that coherence. From the regime sequence it
computes:

| Layer | Metrics |
|---|---|
| Structural | trend persistence, stability ratio, regime bias, normalised entropy, transition rate, directional persistence |
| Micro / tape | micro-coherence, fast entropy, flip density, price-flip density |
| Opportunity vs risk | TOI (trend opportunity index), NRI (noise risk index), RTRI |

These combine into the **Market Structure Coherence Score (MCS)**, from −1 to +1,
which maps to an engine band:

| MCS | Band | Meaning |
|---|---|---|
| > +0.40 | `TREND_CONFIDENT` | coherent structure, full logic |
| −0.40 … +0.40 | `BALANCED` | mixed structure, soft constraints |
| < −0.40 | `DEFENSIVE` | incoherent structure, no entries |

## Sample output

```
✲✦▾ Hybrid Wasserstein + HMM Regime Inference:          ← from wess_hmm
Time          Regime         Direction              Duration
09:15–09:35   Transitional   Neutral →        25m █████░░░░░
10:30–11:30   Trending       Up ↑             65m ██████████
...
                  MARKET COHERENCE MATRIX (DASHBOARD - MCS v2.2)   ← this add-on
 STRUCTURAL LAYER                             MICRO / TAPE
 Persistence        : ████████▒     +0.72     Micro-Coherence     : ███████       +0.59
 Stability Ratio    : ███████▓      +0.65     Entropy-fast        : ████▓          0.40
 ...
 MCS Final           :  +0.38 (MarketRegimeBand.BALANCED)
 Confidence         : ██████▓        56%

Latest regime: Trending-Down
Regime : Trending-Down → proceed with trend strategy
✦ Engine: Balanced. Soft Constraints.
```

## Reading the dashboard

Each line of the Market Coherence Matrix in one sentence. Signed values (`+0.72`)
run from −1 to +1, and unsigned values (`0.40`) run from 0 to 1.

**Structural layer** (the whole session's regime sequence)

| Term | What it tells you |
|---|---|
| Persistence | How often the market stays in the same regime from one bar to the next, discounted for noise. Higher means cleaner, more continuous regimes. |
| Stability Ratio | Time in stable trending regimes vs. unstable ones (Choppy, Transitional). Positive means trend time dominates. |
| Regime Bias | Average regime score across the session (Trending-Up +1, Trending-Down −0.8, Range 0, Transitional −0.6, Choppy −0.7). Shows which way, and how cleanly, the session leans. |
| Entropy (norm) | How mixed the regime labels are. 0 = one regime all session, 1 = every regime equally common. |
| Transition Rate | Share of bars where the regime changes. Lower is calmer. |
| Dir Persistence | Within trending bars, how consistently the direction (up/down) holds. |

**Micro / tape** (the most recent bars only)

| Term | What it tells you |
|---|---|
| Micro-Coherence | Short-term version of the structural score: how orderly the latest stretch of regimes is. |
| Entropy-fast | Regime mix over the recent window, counting up- and down-trends separately. High means the tape is jumping between states. |
| Flip Density | How often the regime label flips in the recent window. |
| Price Flip Density | How often price itself reverses bar to bar (up, down, up…). This one comes from closes, not regime labels. |
| RTRI (risk) | Regime Transition Risk Index: the average of Entropy-fast and Flip Density. It shows how likely the current regime is to break. |
| Dir Flip Density | How often trending bars switch between up and down. |

**Opportunity vs. risk**

| Term | What it tells you |
|---|---|
| TOI (Opportunity) | Trend Opportunity Index. It combines the MCS, micro-coherence and slope agreement, minus transition risk. Higher means better conditions for trend trades. |
| Structural Score | The weighted blend of the structural layer before it's combined with the micro layer. |
| Slope Coherence | Whether long, fast and micro price slopes point the same way. It reads 0 unless your own code supplies slope values. |
| NRI (Noise Risk) | Noise Risk Index: one score that combines all the noise and flip measures. Higher means whipsaw risk. |
| Noise Fraction | Share of the session's instability that a strategy would actually feel (Choppy and Transitional time, flips, entropy). |
| Flip Intensity | Directional flips weighted by how short the trend segments are. Frequent, short-lived reversals score highest. |

**Summary**

| Term | What it tells you |
|---|---|
| MCS Final | Market Structure Coherence Score: the structural and micro layers combined, with caps applied when the tape is hostile. It sets the band. |
| Trend Frac | Share of the whole session spent in a Trending regime. |
| Recent Trend (30) | Same idea over the last 30 samples, weighted toward the newest. |
| Δ MCS / Δ Micro / Δ EntFast | Change since the previous refresh, so you can see whether things are improving or getting worse. |
| Routing Verdict | The resulting band: `TREND_CONFIDENT`, `BALANCED` or `DEFENSIVE`. |
| Confidence | How tradable the session is (not a directional call). It's the MCS rescaled to 0–100%, reduced by the noise fraction. |

## Setup

Clone both projects side by side:

```
your-folder/
  wess_hmm/                    ← https://github.com/kratu/wess_hmm
  market_coherence_dashboard/  ← this project
```

```bash
git clone https://github.com/kratu/wess_hmm.git
git clone https://github.com/kratu/market_coherence_dashboard.git

cd market_coherence_dashboard
pip install -r ../wess_hmm/requirements.txt
pip install -r requirements.txt

cp .env.example .env           # add your OpenAlgo API key
python run_metrics.py
```

If wess_hmm lives somewhere else, set `WESS_HMM_PATH` in `.env`. If it can't be
found, the dashboard stops at startup and tells you where it looked.

## Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `OPENALGO_API_KEY` | — | OpenAlgo API key (same name as in wess_hmm) |
| `OPENALGO_API_HOST` | `http://127.0.0.1:5000` | OpenAlgo host |
| `WESS_HMM_PATH` | `../wess_hmm` | path to your wess_hmm clone |
| `SYMBOL` | `NIFTY` | underlying; the nearest futures contract is resolved at startup |
| `FUT_SYMBOL` | — | optional fixed contract, e.g. `NIFTY29DEC26FUT` |

## Usage

Start your OpenAlgo server, then from the project folder run:

```bash
python run_metrics.py
```

At startup the script resolves the futures contract (e.g. `NIFTY29DEC26FUT`),
runs one inference pass straight away, and then keeps refreshing on a schedule.
Run it during market hours (09:15–15:30 IST). Press `Ctrl+C` to stop.

Early in the session the first passes may report a feature warm-up while bars
accumulate. That's expected. The MCS dashboard appears once there's enough data.

### Using the MCS in your own strategy

`run_metrics.py` is also a template. The latest result lives in
`mcs.regime_metrics.regime_state.last_result`, and its `band` field holds a
`MarketRegimeBand`. Replace the `print` calls in `core_step()` with your own
entry logic, for example skipping new entries when the band is `DEFENSIVE`.

## How it runs

`run_metrics.py` follows the same layout as wess_hmm's `usage_example.py`:

- `regime_inference()` runs every **180 s**. It fetches today's futures bars from
  OpenAlgo, runs the wess_hmm model, computes the MCS and prints the dashboard.
- `core_step()` runs every **35 s**. It reads the latest regime and MCS band and
  prints the routing decision.

Bar size adapts through the session: 1-minute bars until 10:30, 1-minute bars
resampled to 3 minutes until 11:20, then 5-minute bars. This is a workaround for 
the limitation of the no inference in the first market hour due to low data.

### Choppy override

In a Choppy regime, `core_step()` can defer to the MCS band when momentum is
strongly accelerating. The momentum readings come from a separate engine that is
**not** part of this project, so out of the box a Choppy regime always holds. To use
the override, put objects with `score`, `n_readings`, `accelerating`,
`slope_decel` and `micro_flat` attributes into `order_mgr.state["_last_uni_momentum"]`,
or an object with a `score` attribute into `order_mgr.state["_last_adx_momentum"]`.

## Project layout

```
run_metrics.py        scheduler + regime decision printout (start here)
config.py             reads settings from the environment / .env
mcs/_wess.py          finds and imports wess_hmm
mcs/regime_metrics.py MCS pipeline and dashboard rendering
```

---

## Limitations

**Regime classification looks backward.** Every regime label, and so every MCS
reading, is built from bars that have already closed. The dashboard describes how
the market *has been* behaving. It can't predict what the market will do next, and
it can't see a regime change until that change shows up in the data. Treat a
reading as context for your decisions, not as a forecast or a trade signal.

This lag shows up in a few practical ways:

- **Shifts are confirmed late.** A new regime has to last long enough to outweigh
  the session's history before the scores move. Sharp reversals, and news-driven
  moves especially, will often be over before the band changes.
- **Updates are periodic.** The MCS refreshes every 3 minutes, so between runs the
  dashboard can show a state that's out of date.
- **The open is thin.** Just after 09:15 there are too few bars for reliable
  scores, and early readings can swing sharply.
- **It's only as good as wess_hmm.** If the underlying regime model mislabels the
  market, for example after market conditions drift from its training data, the
  MCS inherits those errors.

---

## Intended Use

This repository is meant for **quantitative research, algorithmic experimentation
and educational use**. It's a framework for exploring regime-aware trading and how
coherent market structure is within a session. It's a display tool, not a
production trading signal generator, and it places no orders.

---

## Common Issues

- **`wess_hmm was not found`**: clone [wess_hmm](https://github.com/kratu/wess_hmm)
  next to this project, or set `WESS_HMM_PATH` in `.env` to its folder. The error
  lists the paths it checked.
- **`data/regime_*.pkl is missing`**: your wess_hmm clone has no trained models.
  Re-clone it, or train them with `hybrid_wes_hmm_trainer.py`.
- **`ModuleNotFoundError`** for packages such as `hmmlearn`: install wess_hmm's
  requirements as well as this project's (`pip install -r ../wess_hmm/requirements.txt`).
- **`Could not fetch futures expiries`**: make sure the OpenAlgo server is running,
  `OPENALGO_API_KEY` is set to your key and `SYMBOL` is valid. You can also set
  `FUT_SYMBOL` directly to skip the lookup.
- **`No Data Received`**: the market is closed, or today is a market holiday. The
  dashboard only uses today's intraday bars.
- **`Feature warmup` messages** right after the open are normal. The dashboard
  fills in once enough bars have built up.

---

## Legal Disclaimer

```
DISCLAIMER

This repository and all associated code, documentation, and examples
are provided strictly for educational, research, and training purposes.

The author makes no warranty regarding accuracy, completeness,
reliability, or fitness for any trading or financial application.

All trading decisions are made at your own risk. The author
assumes no liability for any financial loss, damage, or misuse.

This project does not constitute financial advice or an invitation to trade.
Users are responsible for verifying correctness, suitability, and regulatory compliance.
```

---

## Citation

If you use this project, please cite it together with the regime model it builds on:

> **Market Coherence Dashboard: Market Structure Coherence Score (MCS) for Hybrid Regime Inference (2026)**
> [https://github.com/kratu/market_coherence_dashboard](https://github.com/kratu/market_coherence_dashboard)

> **Hybrid Regime Inference: A Probabilistic-Distributional Model for Market Structure Detection (2025)**
> [https://github.com/kratu/wess_hmm](https://github.com/kratu/wess_hmm)

---

## Author & License

Developed by **Jeevan Jonas**
Artist · UX · Quant Designer

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

© 2026 Jeevan Jonas. Licensed under the Apache License, Version 2.0.
You may use, modify and distribute this software under the terms of the Apache 2.0 License.
Open source and suitable for research, education and derivative development, the same as wess_hmm.
