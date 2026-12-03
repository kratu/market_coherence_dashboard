"""
Market Coherence Dashboard — Run Metrics
----------------------------------------
A companion add-on to wess_hmm (https://github.com/kratu/wess_hmm).

wess_hmm classifies the live market into Trending / Range / Choppy /
Transitional regimes with a hybrid HMM + Wasserstein model. This script
runs that inference and adds the Market Structure Coherence Score (MCS)
on top: how persistent, stable and decisive the regime sequence has been
through the session. The MCS maps to an engine band:

    • TREND_CONFIDENT  — regimes are coherent, full logic
    • BALANCED         — mixed structure, soft constraints
    • DEFENSIVE        — incoherent structure, no entries

The script prints the regime segments, the MCS dashboard, and the
resulting regime/band decision on a schedule.

Dependencies:
    - wess_hmm           (hybrid_regime_infer.py + trained models in data/)
    - mcs/regime_metrics (MCS pipeline, this project)
    - config.py          (API key and connection settings)
    - OpenAlgo API       (for live market data)

Intended Use:
    For educational and research purposes only. Not financial advice.
    Display only: this script places no orders.
"""


from datetime import datetime
import time
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.schedulers.base import SchedulerAlreadyRunningError
import logging
import pandas as pd
import sys
from openalgo import api
from pytz import timezone
from config import API_KEY, API_HOST, UNDERLYING, FUT_SYMBOL

from mcs.regime_metrics import (
    MarketRegimeBand,
    regime_inference as mcs_regime_inference,
    regime_state,
    get_latest_regime,
)

client = api(api_key=API_KEY, host=API_HOST)

IST = timezone("Asia/Kolkata")
latest_regime = "Unknown"  # Default initial regime

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("run_metrics")


# STRATEGY STATE ---------------------------------------------------------------------------------

class StrategyState:
    """
    Minimal stand-in for a strategy's state.

    mcs.regime_metrics.regime_inference() skips work while a position is open
    or after shutdown; this dashboard never holds positions, so both flags stay
    fixed. The optional momentum readings (_last_uni_momentum,
    _last_adx_momentum) feed the Choppy override in core_step(); they come
    from a separate momentum engine and are absent here, so Choppy holds.
    """
    def __init__(self):
        self.state = {"machine_state": True, "position_open": False}


order_mgr = StrategyState()


def resolve_futures_symbol() -> str:
    """Nearest-expiry futures contract, e.g. NIFTY29DEC26FUT."""
    if FUT_SYMBOL:
        return FUT_SYMBOL

    resp = client.expiry(symbol=UNDERLYING, exchange="NFO", instrumenttype="futures")
    if not isinstance(resp, dict) or str(resp.get("status", "")).lower() == "error" or not resp.get("data"):
        raise RuntimeError(f"Could not fetch futures expiries for {UNDERLYING}: {resp}. Set FUT_SYMBOL in .env.")

    ts = pd.to_datetime(pd.Series([str(d) for d in resp["data"]]), format="%d-%b-%y", errors="coerce").dropna()
    now = datetime.now(IST)
    future = sorted(t for t in ts.dt.tz_localize(IST) if t.replace(hour=15, minute=30) > now)
    if not future:
        raise RuntimeError(f"No future expiries returned for {UNDERLYING}. Set FUT_SYMBOL in .env.")
    return f"{UNDERLYING}{future[0].strftime('%d%b%y').upper()}FUT"


fut = None  # resolved at startup


# REGIME INFERENCE + MCS --------------------------------------------------------------------------

def regime_inference():
    """
    Run wess_hmm regime inference and the MCS pipeline.
    Prints regime segments and the MCS dashboard; stores the result in regime_state.
    """
    try:
        mcs_regime_inference(client, order_mgr, fut, logger=logger, SIMULATE_TIME=False)
    except Exception:
        logger.exception("regime_inference failed")


# CORE STEP ---------------------------------------------------------------------------------------

def core_step():
    """
    Core step function to be scheduled periodically.
    Reads the latest regime + MCS band and prints the routing decision.
    """
    global latest_regime

    now = datetime.now(IST)

    # Always resolve the latest regime from regime engine state.
    live_regime = get_latest_regime()
    if live_regime is None and isinstance(regime_state.last_result, dict):
        live_regime = regime_state.last_result.get("latest_regime")
    latest_regime = live_regime if live_regime is not None else "Unknown"

    print("\n" + "✦" * 60 + "\n")
    print(f"\n✦✦✦ Market Coherence Dashboard ✦✦✦ | {fut} | Current time: {now.strftime('%H:%M:%S')} \n")

    # Normalize regime input (Option B compatible)
    if hasattr(latest_regime, "cls"):
        reg_cls = latest_regime.cls
        reg_dir = latest_regime.direction
        reg_label = f"{reg_cls}-{reg_dir}" if reg_cls == "Trending" else reg_cls
    else:
        reg_label = latest_regime
        reg_cls = latest_regime
        reg_dir = None

    print(f"\nLatest regime: {reg_label}")
    print("⎯" * 100)

    # ---- TREND REGIMES ----
    if reg_cls == "Trending":
        msg = f"Regime : {reg_label} → proceed with trend strategy"
        print(msg)
        # trend_strategy(direction=reg_dir.lower())

    # ---- TRANSITIONAL ----
    elif reg_cls == "Transitional":
        msg = "Regime : Transitional → proceed (no new risk)"
        print(msg); logger.info(msg)

    # ---- RANGE / MILD TREND ----
    elif reg_cls == "Range":
        msg = f"Regime : {reg_label} → proceed with caution"
        print(msg); logger.info(msg)

    # ---- CHOPPY ----
    elif reg_cls == "Choppy":
        _r = regime_state.last_result or {}
        _d = _r.get("diagnostics") or {}
        _toi = float(_d.get("toi", 0.0))
        _nri = float(_d.get("nri", 1.0))
        _uni_snap       = order_mgr.state.get("_last_uni_momentum")
        _uni_score      = int(getattr(_uni_snap, "score", 0) or 0)
        _uni_n          = int(getattr(_uni_snap, "n_readings", 0) or 0)
        _uni_accel      = bool(getattr(_uni_snap, "accelerating", False))
        _uni_decel      = bool(getattr(_uni_snap, "slope_decel", False))
        _uni_micro_flat = bool(getattr(_uni_snap, "micro_flat", False))
        _adx_momentum   = order_mgr.state.get("_last_adx_momentum")
        _adx_score      = _adx_momentum.score if _adx_momentum else 0
        _uni_override   = (
            _uni_snap is not None
            and _uni_score >= 5
            and _uni_n >= 3
            and _uni_accel
            and not _uni_decel
            and not _uni_micro_flat
            and _nri < 0.50
        )
        if _uni_override or (_toi > 0.60 and _nri < 0.34 and _adx_momentum and _adx_score >= 3):
            msg = (
                f"Regime : Choppy → OVERRIDE (toi={_toi:.2f} nri={_nri:.2f} "
                f"uni_score={_uni_score} uni_accel={_uni_accel} uni_decel={_uni_decel}) — deferring to band gate"
            )
            print(msg); logger.info(msg)
        else:
            msg = f"Regime : Choppy → skip/hold (toi={_toi:.2f} nri={_nri:.2f} adx_score={_adx_score} uni_score={_uni_score})"
            print(msg); logger.info(msg)
            return

    # ---- FALLBACK ----
    else:
        msg = f"Unknown regime state: {latest_regime} → default hold"
        print(msg); logger.info(msg)
        return

    print("⎯" * 100)

    res = regime_state.last_result
    if not res:
        print("✦ MCS not yet computed. Waiting for scheduler…")
        band = MarketRegimeBand.DEFENSIVE
    else:
        band = res["band"]

    if band == MarketRegimeBand.DEFENSIVE:
        msg = "✦ Engine: Defensive. No Entries."
        print(msg); logger.info(msg)
        return
    elif band == MarketRegimeBand.BALANCED:
        msg = "✦ Engine: Balanced. Soft Constraints."
        print(msg); logger.info(msg)
    else:
        msg = "✦ Engine: Trend-Confident. Full Logic."
        print(msg); logger.info(msg)


# Note: concurrent job updates may require a threading.Lock in live use
# Regime inference + MCS run every 3 minutes
# Core step executes every 35 seconds using the latest regime state


# SETUP SCHEDULER ---------------------------------------------------------------------------------
def setup_scheduler(scheduler):
    """
    Configures jobs with optimized intervals, misfire grace, and logging.
    """

    scheduler.add_job(
        core_step,
        trigger='interval',
        seconds=35,
        id='core_step',
        max_instances=1,
        replace_existing=True,
        coalesce=True,
        misfire_grace_time=5
    )

    scheduler.add_job(
        regime_inference,
        trigger='interval',
        seconds=180,  # run every 3 minutes
        id='regime_inference',
        max_instances=1,
        replace_existing=True,
        coalesce=True,
    )
    print("⚙ Scheduler configured")


if __name__ == "__main__":
    print("⚙ Initializing Market Coherence Dashboard (wess_hmm add-on)...")
    print("⎯" * 100)

    fut = resolve_futures_symbol()
    print(f"FUTURES → {fut}")

    scheduler = BackgroundScheduler(timezone=IST)
    setup_scheduler(scheduler)

    regime_inference()  # Initial run
    core_step()

    try:
        scheduler.start()
    except SchedulerAlreadyRunningError:
        print("Scheduler already running; continuing.")

    try:
        print("Market Coherence Dashboard is running.")
        while True:
            time.sleep(1)
    except (KeyboardInterrupt, SystemExit):
        print("◘ Signal received. Initiating shutdown...")
        scheduler.shutdown(wait=False)
        sys.exit(0)
