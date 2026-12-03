"""
regime_metrics.py

Market regime stability metrics built on top of the hybrid
Wasserstein + HMM multiscale regime inference.

Inputs:
    - A sequence of regime labels over time, e.g.:
      ["Trending", "Trending", "Choppy", "Trending", "Transitional", ...]

Outputs:
    - Component metrics:
        * trend_persistence
        * transition_rate
        * stability_ratio
        * entropy_norm
        * burstiness
        * regime_bias
        * weighted_regime_distribution
    - Aggregated Market Structure Coherence Score (MCS)
        * MCS > +0.40   → TREND_CONFIDENT
        * -0.40..+0.40  → BALANCED
        * MCS < -0.40   → DEFENSIVE
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import math
import time
import statistics
import warnings

from datetime import datetime, timedelta, time as dtime
from pytz import timezone
import numpy as np
import pandas as pd

from mcs._wess import infer  # HMM+Wasserstein module, provided by wess_hmm


# --- globals (internal state) ---
regime_history = []
latest_regime = None
# state = {
#     "prev_mcs": None,
#     "prev_micro": None,
#     "prev_entropy_fast": None,
# }

IST = timezone("Asia/Kolkata")

VERBOSE = True
# --- simulation control ---
SIM_TIME = dtime(10, 15)   # default simulated early-session
# Toggle between fixed test date and today's date
USE_FIXED_DATE = False          # set to False for live runs
DAYS_AGO = 1         

@dataclass
class RegimeState:
    """
    Rolling state for regime + filter snapshot.
    Clean, explicit, dataclass-compliant.
    """
    last_result: Optional[dict] = None

    prev_mcs: Optional[float] = None
    prev_micro: Optional[float] = None
    prev_entropy_fast: Optional[float] = None
    prev_nri: Optional[float] = None
    last_history_ts: Optional[datetime] = None


# global regime state
regime_state = RegimeState()


from enum import Enum, auto


def _regime_early_return(summary: str, logger=None):
    """
    Fallback-safe early return: if we have a previous regime_state.last_result,
    keep using it; otherwise return a minimal 'not ok' dict.
    """
    if logger:
        logger.info(f"[Regime] Early-exit: {summary}")

    if regime_state.last_result is not None:
        # Preserve existing state in globals; just surface summary for caller
        return regime_state.last_result

    # Cold start: nothing to fall back to
    return {"ok": False, "summary": summary}

def normalize_regime_label(r) -> str:
    """
    Normalize regime to a string label usable by legacy consumers.
    Option B invariant:
        - Structural decisions use cls
        - Direction is appended only where explicitly needed
    """
    if hasattr(r, "cls"):
        if hasattr(r, "direction") and r.direction in ("Up", "Down"):
            return f"{r.cls}-{r.direction}"
        return r.cls
    return r


def _label_cls_direction(label) -> Tuple[str, Optional[str]]:
    if hasattr(label, "cls"):
        cls = getattr(label, "cls")
        direction = getattr(label, "direction", None)
        if direction in ("Up", "Down"):
            return str(cls), str(direction)
        return str(cls), None

    s = str(label)
    if "-" in s:
        cls, tail = s.split("-", 1)
        tail = tail.strip()
        if tail in ("Up", "Down"):
            return cls.strip(), tail
        return cls.strip(), None
    return s.strip(), None


def _replace_trending_direction(label, new_direction: str):
    cls, _ = _label_cls_direction(label)
    if cls != "Trending" or new_direction not in ("Up", "Down"):
        return label

    if hasattr(label, "cls"):
        confidence = getattr(label, "confidence", None)
        try:
            return type(label)("Trending", new_direction, confidence)
        except Exception:
            pass

    return f"Trending-{new_direction}"


def _apply_trending_direction_hysteresis(
    labels: Sequence,
    *,
    required_consecutive: int = 2,
) -> List:
    """
    Require N consecutive opposite-direction Trending bars before flipping
    Trending-Up <-> Trending-Down.
    """
    out = []
    active_dir: Optional[str] = None
    pending_dir: Optional[str] = None
    pending_count = 0

    for label in labels:
        cls, direction = _label_cls_direction(label)
        if cls != "Trending" or direction not in ("Up", "Down"):
            pending_dir = None
            pending_count = 0
            out.append(label)
            continue

        if active_dir is None:
            active_dir = direction
            pending_dir = None
            pending_count = 0
            out.append(label)
            continue

        if direction == active_dir:
            pending_dir = None
            pending_count = 0
            out.append(label)
            continue

        if pending_dir == direction:
            pending_count += 1
        else:
            pending_dir = direction
            pending_count = 1

        if pending_count >= max(1, int(required_consecutive)):
            active_dir = direction
            pending_dir = None
            pending_count = 0
            out.append(label)
        else:
            out.append(_replace_trending_direction(label, active_dir))

    return out


def _estimate_bar_width_minutes(index: pd.DatetimeIndex) -> float:
    if index is None or len(index) < 2:
        return 1.0
    deltas = []
    sample_n = min(20, len(index) - 1)
    for i in range(sample_n):
        try:
            delta_min = (index[i + 1] - index[i]).total_seconds() / 60.0
        except Exception:
            continue
        if delta_min > 0:
            deltas.append(delta_min)
    if not deltas:
        return 1.0
    return max(1.0, float(np.median(deltas)))


def _segment_duration_minutes(index: pd.DatetimeIndex, start: int, end_exclusive: int, bar_width: float) -> float:
    if end_exclusive <= start:
        return bar_width
    try:
        return max(
            bar_width,
            (index[end_exclusive - 1] - index[start]).total_seconds() / 60.0 + bar_width,
        )
    except Exception:
        return max(bar_width, float(end_exclusive - start) * bar_width)


def _merge_short_regime_segments(
    labels: Sequence,
    index: pd.DatetimeIndex,
    *,
    min_duration_min: float = 5.0,
    trend_extension_cap_min: float = 2.0,
) -> List:
    """
    Merge short contiguous regime segments into the nearest adjacent regime.
    Used for early-session 1m stabilization before downstream MCS/history.
    """
    out = list(labels)
    n = len(out)
    if n < 2:
        return out

    bar_width = _estimate_bar_width_minutes(index)

    for _ in range(n):
        segments = []
        seg_start = 0
        seg_key = normalize_regime_label(out[0])

        for i in range(1, n):
            k = normalize_regime_label(out[i])
            if k != seg_key:
                segments.append((seg_start, i, seg_key))
                seg_start = i
                seg_key = k
        segments.append((seg_start, n, seg_key))

        changed = False
        if len(segments) <= 1:
            break

        for si, (start, end, _key) in enumerate(segments):
            dur = _segment_duration_minutes(index, start, end, bar_width)
            if dur >= float(min_duration_min):
                continue

            seg_cls, _ = _label_cls_direction(out[start])

            candidates = []
            if si > 0:
                prev_start, prev_end, _ = segments[si - 1]
                prev_dur = _segment_duration_minutes(index, prev_start, prev_end, bar_width)
                prev_cls, _ = _label_cls_direction(out[prev_start])
                candidates.append(
                    {
                        "si": si - 1,
                        "start": prev_start,
                        "dur": prev_dur,
                        "cls": prev_cls,
                    }
                )
            if si < len(segments) - 1:
                next_start, next_end, _ = segments[si + 1]
                next_dur = _segment_duration_minutes(index, next_start, next_end, bar_width)
                next_cls, _ = _label_cls_direction(out[next_start])
                candidates.append(
                    {
                        "si": si + 1,
                        "start": next_start,
                        "dur": next_dur,
                        "cls": next_cls,
                    }
                )

            if not candidates:
                continue

            # Class-aware merge preference:
            # prefer non-Trending neighbors over Trending neighbors.
            non_trending = [c for c in candidates if c["cls"] != "Trending"]
            pool = non_trending if non_trending else candidates
            target = max(pool, key=lambda c: c["dur"])

            # Trend-extension cap:
            # when a short non-trending segment merges into Trending, cap the
            # extension pressure by skipping such merge if > cap and no better
            # non-trending alternative exists.
            if (
                seg_cls != "Trending"
                and target["cls"] == "Trending"
                and dur > float(trend_extension_cap_min)
            ):
                alt = [c for c in candidates if c["cls"] != "Trending"]
                if alt:
                    target = max(alt, key=lambda c: c["dur"])
                else:
                    continue

            replacement = out[target["start"]]
            for j in range(start, end):
                out[j] = replacement
            changed = True
            break

        if not changed:
            break

    return out


def _merge_single_bar_segments(
    labels: Sequence,
    index: pd.DatetimeIndex,
) -> List:
    """
    Merge any 1-bar regime segment into a nearest adjacent segment.
    Applied globally to avoid single-timestamp regime blips in summaries.
    """
    out = list(labels)
    n = len(out)
    if n < 2:
        return out

    for _ in range(n):
        segments = []
        seg_start = 0
        seg_key = normalize_regime_label(out[0])

        for i in range(1, n):
            k = normalize_regime_label(out[i])
            if k != seg_key:
                segments.append((seg_start, i, seg_key))
                seg_start = i
                seg_key = k
        segments.append((seg_start, n, seg_key))

        if len(segments) <= 1:
            break

        changed = False
        for si, (start, end, _key) in enumerate(segments):
            seg_len = end - start
            if seg_len != 1:
                continue

            candidates = []
            if si > 0:
                ps, pe, _ = segments[si - 1]
                p_cls, _ = _label_cls_direction(out[ps])
                candidates.append({"si": si - 1, "start": ps, "len": pe - ps, "cls": p_cls})
            if si < len(segments) - 1:
                ns, ne, _ = segments[si + 1]
                n_cls, _ = _label_cls_direction(out[ns])
                candidates.append({"si": si + 1, "start": ns, "len": ne - ns, "cls": n_cls})

            if not candidates:
                continue

            non_trending = [c for c in candidates if c["cls"] != "Trending"]
            pool = non_trending if non_trending else candidates
            target = max(pool, key=lambda c: c["len"])

            replacement = out[target["start"]]
            out[start] = replacement
            changed = True
            break

        if not changed:
            break

    return out

def get_latest_regime():
    return latest_regime

def duration_bar(
    duration_min: int,
    max_ref_min: int = 50,
    width: int = 10
) -> str:
    """
    Convert duration (minutes) into a block bar.

    - max_ref_min: duration that maps to full bar
    - width: number of blocks
    """
    if duration_min <= 0:
        return "░" * width

    ratio = min(duration_min / max_ref_min, 1.0)
    filled = int(round(ratio * width))

    if filled == 0:
        return "░" + " " * (width - 1)

    return "█" * filled + "░" * (width - filled)


def regime_inference(
        client,
        order_mgr,
        fut,
        logger=None,
        SIMULATE_TIME=False,
        window_start=dtime(9,15),
        lookback_bars=120,
        max_history=5000,
    ):
    """
    Full regime inference + MCS pipeline.
    Returns a dict with:
        ok, latest_regime, mcs, band, summary, regime_history.
    """

    global latest_regime, regime_history

    # Skip this process when the position is open
    if order_mgr.state.get("position_open"):
        return

    if not order_mgr.state["machine_state"]:
        logger.debug("[REGIME_INF-1] Shutdown initiated regime_inference — aborting core logic.")
        return

    # ---------------------------------------------------
    # 1. Simulated or real timestamp
    # ---------------------------------------------------
    real_now = datetime.now(IST)

    if SIMULATE_TIME:
        now = real_now.replace(
            hour=SIM_TIME.hour,
            minute=SIM_TIME.minute,
            second=0,
            microsecond=0
        )
    else:
        now = real_now

    if USE_FIXED_DATE:
        test_date = (now - timedelta(days=DAYS_AGO))
        today_str = test_date.strftime("%Y-%m-%d")
        print(f"[TEST MODE] Using fixed date → {today_str}")
    else:
        today_str = now.strftime("%Y-%m-%d")
        print(f"[LIVE MODE] Using today's date → {today_str}")

    #today_str = now.strftime("%Y-%m-%d")

    # ---------------------------------------------------
    # 2. Timeframe selection — based on bars available since session open
    # ---------------------------------------------------
    # ATR(14) + rolling(14) warmup consumes ~14 bars; need 10 clean feature rows.
    # Minimum bar requirements per timeframe:
    #   5m native:        25 bars  →  25×5 = 125 min  →  11:20
    #   3m native:        40 bars  →  40×3 = 120 min  →  11:15
    #   1m→3m resample:  25 bars  →  25×3 =  75 min  →  10:30
    #   1m native:        always
    _SESSION_OPEN_MIN = 9 * 60 + 15
    _now_min          = now.hour * 60 + now.minute
    _elapsed          = max(0, _now_min - _SESSION_OPEN_MIN)

    _resample_1m_to_3m = False
    if _elapsed >= 25 * 5:       # ≥ 125 min  →  11:20  native 5m
        timeframe = "5m"
    elif _elapsed >= 25 * 3:     # ≥  75 min  →  10:30  fetch 1m, resample → 3m
        timeframe = "1m"
        _resample_1m_to_3m = True
    else:                        # <  75 min            native 1m
        timeframe = "1m"

    _regime_primary_tf = "3m(resampled)" if _resample_1m_to_3m else timeframe

    # ---------------------------------------------------
    # 3. Fetch raw data for the day
    # ---------------------------------------------------
    df = client.history(
        symbol=fut,
        exchange="NFO",
        interval=timeframe,
        start_date=today_str,
        end_date=today_str,
    )

    if isinstance(df, dict) and df.get("status") == "error":
        msg = f"no data received: {df.get('message')}"
        print("⚠ No Data Received", df.get("message"))
        return _regime_early_return(msg, logger)

    df.columns = [c.lower() for c in df.columns]

    if not isinstance(df.index, pd.DatetimeIndex):
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        df.set_index("datetime", inplace=True)

    df.sort_index(inplace=True)

    # Resample 1m → 3m when in the 10:30–11:14 window
    if _resample_1m_to_3m and not df.empty:
        _agg = {}
        if "open"   in df.columns: _agg["open"]   = "first"
        if "high"   in df.columns: _agg["high"]   = "max"
        if "low"    in df.columns: _agg["low"]    = "min"
        if "close"  in df.columns: _agg["close"]  = "last"
        if "volume" in df.columns: _agg["volume"] = "sum"
        df = df.resample("3min").agg(_agg).dropna(subset=["close"])


    # ---------------------------------------------------
    # 4. Truncate df to early-session window if simulating
    # ---------------------------------------------------
    if SIMULATE_TIME:
        day = df.index[0].date()
        start_dt = datetime.combine(day, window_start, IST)
        end_dt   = datetime.combine(day, SIM_TIME,    IST)

        df = df.loc[(df.index >= start_dt) & (df.index <= end_dt)]

        if df.empty:
            return {"ok": False, "summary": "simulated DF empty (time window too small)."}


    # ---------------------------------------------------
    # 5. Compute features (HMM + cluster pipeline)  [v2.1]
    # ---------------------------------------------------
    infer.load_models_once()

    raw_features = infer.compute_features(df)
    if raw_features is None or len(raw_features) < 10:
        # Native 1m: don't fallback to coarser bars
        if timeframe == "1m" and not _resample_1m_to_3m:
            print(f"ℹ Feature warmup on 1m ({len(df)} bars) — waiting for more data")
        else:
            for _fallback_tf in ("3m", "1m"):
                if timeframe == _fallback_tf:
                    continue
                print(f"⚠ Feature warmup on {timeframe} ({len(df)} bars) — retrying with {_fallback_tf}")
                df_fb = client.history(
                    symbol=fut,
                    exchange="NFO",
                    interval=_fallback_tf,
                    start_date=today_str,
                    end_date=today_str,
                )
                if isinstance(df_fb, dict) and df_fb.get("status") == "error":
                    continue
                df_fb.columns = [c.lower() for c in df_fb.columns]
                if not isinstance(df_fb.index, pd.DatetimeIndex):
                    df_fb["datetime"] = pd.to_datetime(df_fb["datetime"], errors="coerce")
                    df_fb.set_index("datetime", inplace=True)
                df_fb.sort_index(inplace=True)
                raw_features_fb = infer.compute_features(df_fb)
                if raw_features_fb is not None and len(raw_features_fb) >= 10:
                    df = df_fb
                    raw_features = raw_features_fb
                    timeframe = _fallback_tf
                    print(f"✦ Fallback to {_fallback_tf} succeeded ({len(df)} bars)")
                    break

    if raw_features is None or len(raw_features) < 10:
        return _regime_early_return(f"insufficient feature rows ({len(df)} bars).", logger)

    _fallback_note = f" (fallback from {_regime_primary_tf})" if timeframe != _regime_primary_tf else ""
    print(f"[REGIME] Using {timeframe} timeframe{_fallback_note} | elapsed={_elapsed}min bars={len(df)} features={len(raw_features)}")
    raw_features = raw_features.reindex(df.index).dropna()
    df = df.loc[raw_features.index]

    # v2.1: two separate arrays — X_pca for HMM, X_std for Wasserstein context.
    # Wasserstein context is now computed inside infer_regime_multiscale.
    X_std = np.clip(infer.scaler.transform(raw_features), -4, 4)
    X_pca = infer.transform_features(raw_features)

    gov = infer.RegimeGovernor(min_hold=infer.MIN_HOLD_MIN)
    df["RegimeLabel"] = infer.infer_regime_multiscale(
        X_pca     = X_pca,
        X_std     = X_std,
        df_index  = df.index,
        model     = infer.hmmf,
        governor  = gov,
        clusterer = infer.clusterer,
    )

    # Early-session stabilization (specific policy):
    # for bars before 10:20 IST, collapse short regime segments.
    _EARLY_SEGMENT_MERGE_CUTOFF_MIN = 10 * 60 + 20
    if len(df) >= 2:
        _mins = (df.index.hour * 60) + df.index.minute
        _early_n = int((_mins < _EARLY_SEGMENT_MERGE_CUTOFF_MIN).sum())
    else:
        _early_n = 0

    if _early_n >= 2:
        _orig_labels = df["RegimeLabel"].tolist()
        _early_labels = _orig_labels[:_early_n]
        _hyst_labels = _apply_trending_direction_hysteresis(
            _early_labels,
            required_consecutive=2,
        )
        _merged_early = _merge_short_regime_segments(
            _hyst_labels,
            df.index[:_early_n],
            min_duration_min=3.0,
            trend_extension_cap_min=2.0,
        )
        _merged_labels = _merged_early + _orig_labels[_early_n:]
        _orig_keys = [normalize_regime_label(x) for x in _orig_labels]
        _merged_keys = [normalize_regime_label(x) for x in _merged_labels]
        if _merged_keys != _orig_keys:
            df["RegimeLabel"] = _merged_labels
            print("✦ Early-session smoothing applied on <10:20 bars: hysteresis + class-aware sub-3m segment merge")

    # Global cleanup: remove single-bar regime blips (all sessions/timeframes).
    _labels_now = df["RegimeLabel"].tolist()
    _labels_no_singletons = _merge_single_bar_segments(_labels_now, df.index)
    _k_now = [normalize_regime_label(x) for x in _labels_now]
    _k_ns = [normalize_regime_label(x) for x in _labels_no_singletons]
    if _k_ns != _k_now:
        df["RegimeLabel"] = _labels_no_singletons
        print("✦ Regime smoothing applied: merged 1-bar segments into nearest regime")
    
    # ---------------------------------------------------
    # 6. Update regime_history
    # ---------------------------------------------------
    seq = df["RegimeLabel"].tolist()
    latest_regime = seq[-1]

    # Append only bars newer than the last processed timestamp.
    # Prevents re-adding the full intraday sequence on every call.
    idx = list(df.index)
    if regime_state.last_history_ts is None:
        new_seq = seq
    else:
        start_i = 0
        while start_i < len(idx) and idx[start_i] <= regime_state.last_history_ts:
            start_i += 1
        new_seq = seq[start_i:]

    if new_seq:
        regime_history.extend(new_seq)
    if idx:
        regime_state.last_history_ts = idx[-1]

    if len(regime_history) > max_history:
        regime_history[:] = regime_history[-max_history:]

    # ---------------------------------------------------
    # 6b. Segment summary (merged from regime_inference_simple)
    # ---------------------------------------------------
    if VERBOSE:
        segments = infer.summarize_regime_periods(df)
        print("\n✲✦▾ Hybrid Wasserstein + HMM Regime Inference:")
        print(f"{'Time':<13} {'Regime':<14} {'Direction':<12} {'Duration':>18}")
        print("⎯" * 100)

        if len(df.index) >= 2:
            _deltas = []
            _sample_n = min(20, len(df.index) - 1)
            for i in range(_sample_n):
                _delta_min = (df.index[i + 1] - df.index[i]).total_seconds() / 60.0
                if _delta_min > 0:
                    _deltas.append(_delta_min)
            _bw = max(1, int(round(float(np.median(_deltas))))) if _deltas else 1
        else:
            _bw = 1

        for start, end, reg in segments:
            s, e     = start.strftime("%H:%M"), end.strftime("%H:%M")
            time_str = f"{s}–{e}"
            if hasattr(reg, "cls"):
                regime_str = f"{reg.cls:<14}"
                dir_str    = f"{'Up ↑' if reg.direction == 'Up' else 'Down ↓' if reg.direction == 'Down' else 'Neutral →':<12}"
            else:
                regime_str = f"{str(reg):<14}"
                dir_str    = f"{'':<12}"
            duration_min = max(_bw, int((end - start).total_seconds() // 60) + _bw)
            bar          = duration_bar(duration_min, 50, width=10)
            print(f"{time_str:<13} {regime_str} {dir_str} {f'{duration_min:>3}m {bar}':>18}")
        print("⎯" * 100)

    # ---------------------------------------------------
    # 7. MCS evaluation
    # ---------------------------------------------------
    if len(regime_history) < 10:
        return _regime_early_return("too few regime samples (<10)", logger)

    mcs_result = compute_mcs(
        regimes=regime_history,
        close_series=df["close"].tolist(),
        lookback=lookback_bars,
        rules_score=None,                # use real score later
        vix_value=None,                  # plug NSE VIX here
        slope_context=None,              # pass slope values here
    )

    mcs = mcs_result["mcs"]
    band = mcs_result["band"]

    

    # ---------------------------------------------------
    # 7b. Rolling deltas (new state system)
    # ---------------------------------------------------
    curr_mcs = mcs_result["mcs"]
    curr_micro = mcs_result["components"].get("micro", 0.0)
    curr_entropy_fast = mcs_result["diagnostics"].get("entropy_fast", 0.0)
    curr_nri = mcs_result["diagnostics"].get("nri", 0.0)

    delta_mcs = curr_mcs - regime_state.prev_mcs if regime_state.prev_mcs is not None else 0.0
    delta_micro = curr_micro - regime_state.prev_micro if regime_state.prev_micro is not None else 0.0
    delta_entropy_fast = (
        curr_entropy_fast - regime_state.prev_entropy_fast
        if regime_state.prev_entropy_fast is not None else 0.0
    )
    delta_nri = curr_nri - regime_state.prev_nri if regime_state.prev_nri is not None else 0.0

    # Store
    regime_state.prev_mcs = curr_mcs
    regime_state.prev_micro = curr_micro
    regime_state.prev_entropy_fast = curr_entropy_fast
    regime_state.prev_nri = curr_nri

    # ---------------------------------------------------
    # 8. Early session adjustment
    # ---------------------------------------------------
    if now.time() < dtime(10, 0) and band == MarketRegimeBand.TREND_CONFIDENT:
        mcs *= 0.75  # opening dampener (was 0.50)
        if len(regime_history) < 30:
            mcs *= (len(regime_history) / 30)  # sample penalty for thin history
        if mcs < 0.40:
            band = MarketRegimeBand.BALANCED
        # else: genuine strong early signal passes through as TREND_CONFIDENT

    # ---------------------------------------------------
    # 9. Final summary
    # ---------------------------------------------------
    final_summary = f"{mcs_result['summary']} | adj_mcs={mcs:.2f}, band={band}"
    
    # ---------------------------------------------------
    # 10. Final return package
    # ---------------------------------------------------
    result = mcs_result.copy()
    result.update({
        "mcs": mcs,                           # adjusted MCS after early-session dampener
        "band": band,                         # adjusted band
        "summary": final_summary,
        "regime_history": regime_history,
        "delta_mcs": delta_mcs,
        "delta_micro": delta_micro,
        "delta_entropy_fast": delta_entropy_fast,
        "delta_nri": delta_nri,
        "latest_regime": latest_regime,
        "ok": True,
    })

    regime_state.last_result = result

    if VERBOSE:
        print(render_matrix(result, now, today_str))
        print(print_matrix(result))
        print("⎯" * 110)
        print(print_narrative(result))
        print("⎯" * 110)
    
    # Log minimal readable summary
    # if logger is not None:
    #     logger.info(print_matrix(result))
        
    return result


def _clamp01(x: float) -> float:
    """
    Clamp to [0.0, 1.0] for probabilistic / risk metrics.
    """
    return max(0.0, min(1.0, x))


def compute_slope_coherence(
    slope_long: float,
    slope_fast: float,
    slope_micro: float,
    vwap_slope: Optional[float] = None,
    ref_slope_strength: float = 0.30,
) -> float:
    """
    Slope Coherence Index (SCI) in [-1, +1].

    - Uses sign agreement across long / fast / micro / vwap slopes
    - Uses average magnitude vs a reference strength
    """

    slopes = [slope_long, slope_fast, slope_micro]
    if vwap_slope is not None:
        slopes.append(vwap_slope)

    # filter out exact zeros to avoid polluting sign agreement
    nonzero = [s for s in slopes if s != 0]
    if not nonzero:
        return 0.0

    signs = [1 if s > 0 else -1 for s in nonzero]
    sign_sum = sum(signs)

    # sign_agreement in [0,1]
    sign_agreement = abs(sign_sum) / len(signs)

    # magnitude term (average abs slope vs reference)
    avg_abs = sum(abs(s) for s in nonzero) / len(nonzero)
    if ref_slope_strength <= 0:
        norm_mag = 0.0
    else:
        norm_mag = min(avg_abs / ref_slope_strength, 1.0)

    # overall sign based on majority
    overall_sign = 1.0 if sign_sum > 0 else -1.0

    sci = overall_sign * sign_agreement * norm_mag
    return max(-1.0, min(1.0, sci))


# ──────────────────────────────────────────────────────────────
#  Enums / Config
# ──────────────────────────────────────────────────────────────

class MarketRegimeBand(str, Enum):
    TREND_CONFIDENT = "Trend Confident"
    BALANCED = "Balanced"
    RANGE_BREAKOUT = "Range Breakout"
    DEFENSIVE = "Defensive"

@dataclass(frozen=True)
class RegimeMetricsConfig:
    trend_regimes: Tuple[str, ...] = ("Trending",)
    neutral_regimes: Tuple[str, ...] = ("Range",)
    unstable_regimes: Tuple[str, ...] = ("Choppy", "Transitional")

    direction_bias: Dict[str, float] = field(
        default_factory=lambda: {
            "Up": +1.0,
            "Down": -1.0,
            "Neutral": 0.0,
        }
    )

    regime_direction_bias: Dict[Tuple[str, str], float] = field(
        default_factory=lambda: {
            ("Trending", "Up"): +1.0,
            ("Trending", "Down"): -1.0,
            ("Range", "Up"): +0.3,
            ("Range", "Down"): -0.3,
            ("Choppy", "Neutral"): 0.0,
        }
    )

    regime_scores: Dict[str, float] = field(
        default_factory=lambda: {
            "Trending": +1.00,
            "Range": 0.00,
            "Transitional": -0.60,
            "Choppy": -0.70,
        }
    )

    # Direction-aware overrides for regime_scores.
    # Key: (cls, direction) where direction is "Up", "Down", or None.
    # Fallback to regime_scores[cls] when key not present.
    regime_directional_scores: Dict[Tuple[str, Optional[str]], float] = field(
        default_factory=lambda: {
            ("Trending", "Up"):   +1.00,
            ("Trending", "Down"): -0.80,
            ("Trending", None):    0.00,
        }
    )
    # Micro-coherence windows
    # Micro-coherence windows
    micro_entropy_window: int = 20
    micro_flip_window: int = 15

    # Directional (Trending Up/Down) stability windows
    dir_persistence_window: int = 30
    dir_flip_window: int = 30
    directional_regimes: Tuple[str, ...] = ("Trending", "Range")

    # Directional persistence policy (conservative defaults)
    dir_persistence_default: float = 0.50  # used when insufficient trend-direction samples
    dir_persistence_floor: float = 0.35    # below this, cap MCS to BALANCED
    dir_mcs_cap: float = 0.38              # max MCS allowed when dir_persistence < floor
    # Minimum fraction of the dir_persistence_window that must have directional content
    # (Up/Down bars) to trust the computed dir_persistence.  Below this coverage,
    # fall back to dir_persistence_default so a Choppy/Transitional-dominated window
    # does not falsely project 1.00 from a handful of directional bars.
    dir_persistence_min_coverage: float = 0.30

    # OHLC price-chop window used for price_flip_density (combo_high_chop patch)
    price_flip_window: int = 48

    # Noise fraction weights (sum to 1.0)
    # combo_high_chop tuning:
    #   entropy 0.20, class_flip 0.08, dir_flip 0.12, flip_int 0.10,
    #   transition 0.10, unstable 0.25, price_flip 0.15
    noise_w_entropy_fast: float = 0.20
    noise_w_flip_density: float = 0.08
    noise_w_dir_flip_density: float = 0.12
    noise_w_flip_intensity: float = 0.10
    noise_w_transition_rate: float = 0.10
    noise_w_unstable_frac: float = 0.25
    noise_w_price_flip_density: float = 0.15
    noise_force_defensive: float = 0.80    # if noise_frac >= this, force DEFENSIVE

    # NRI weights (positive terms sum to 1.0 in combo_high_chop tuning)
    nri_w_entropy_fast: float = 0.20
    nri_w_flip_density: float = 0.12
    nri_w_dir_flip_density: float = 0.12
    nri_w_flip_intensity: float = 0.11
    nri_w_rtri: float = 0.20
    nri_w_noise_frac: float = 0.10
    nri_w_price_flip_density: float = 0.15
    nri_w_sci_abs_penalty: float = 0.10
    # Direct unstable-regime (Choppy/Transitional) contribution to NRI.
    # Bypasses the noise_frac indirection so sustained Choppy sessions register clearly.
    nri_w_unstable_frac: float = 0.45

    # Tape hostility thresholds
    tape_hostile_entropy_fast: float = 0.70   # path 1: entropy + flip density
    tape_hostile_flip_density: float = 0.35
    tape_hostile_entropy_high: float = 0.85   # path 2: entropy + noise fraction
    tape_hostile_noise_frac: float = 0.40

    # Micro coherence weights
    w_micro_entropy_fast: float = 0.40
    w_micro_class_flip: float = 0.30
    w_micro_dir_flip: float = 0.30


    # Weights for MCS 2.0/2.1 (sum not required = 1.0)
    w_structural: float = 0.55
    w_micro: float = 0.25
    w_rules: float = 0.15
    w_vix: float = 0.05

    # Minimum history length before you trust MRS at all
    min_history: int = 30

    # Entropy smoothing to avoid log(0)
    entropy_eps: float = 1e-12

    # MRS weights across normalized components (sum should be 1.0)
    w_regime_bias: float = 0.40
    w_stability_ratio: float = 0.25
    w_persistence: float = 0.15
    w_entropy: float = 0.10
    w_transition: float = 0.05
    w_burstiness: float = 0.05

    # Thresholds for band classification
    upper_band: float = 0.40
    lower_band: float = -0.40

    # Range-breakout / imbalance-formation thresholds (NEW)
    # These describe a market phase (balance resolving), not a strategy.

    # Range-breakout should not fire if market is already strongly trending
    range_trend_frac_ceiling: float = 0.60

    # Tape should be resolving (entropy + noise not extreme)
    range_entropy_fast_ceiling: float = 0.75
    range_nri_ceiling: float = 0.35
    range_flip_density_ceiling: float = 0.25

    # Optional: require at least some opportunity / coherence (prevents “breakout” in junk)
    range_mcs_floor: float = -0.10


def get_default_config() -> RegimeMetricsConfig:
    return RegimeMetricsConfig()


#  Core helpers

def _ensure_sequence(regimes: Iterable[str]) -> List[str]:
    seq = list(regimes)
    # Strip Nones / empty labels defensively
    return [r for r in seq if r]

def _get_cls_dir(r) -> Tuple[str, Optional[str]]:
    """
    Returns (cls, direction) where:
      - cls is the structural regime class (e.g., 'Trending', 'Choppy')
      - direction is 'Up'/'Down' when available, else None
    Works with both:
      - objects that expose .cls and .direction
      - legacy strings like 'Trending-Up' or 'Trending'
    """
    if hasattr(r, "cls"):
        cls = getattr(r, "cls")
        direction = getattr(r, "direction", None)
        if direction in ("Up", "Down"):
            return cls, direction
        return cls, None

    s = str(r)
    if "-" in s:
        cls, tail = s.split("-", 1)
        tail = tail.strip()
        if tail in ("Up", "Down"):
            return cls.strip(), tail
        return cls.strip(), None
    return s.strip(), None


def _is_directional_cls(cls: str, cfg: "RegimeMetricsConfig") -> bool:
    return cls in cfg.directional_regimes

def _count_transitions(regimes):
    n = len(regimes)
    if n < 2:
        return 0, 0

    stays = 0
    transitions = 0

    prev = regimes[0].cls if hasattr(regimes[0], "cls") else regimes[0]

    for r in regimes[1:]:
        curr = r.cls if hasattr(r, "cls") else r
        if curr == prev:
            stays += 1
        else:
            transitions += 1
        prev = curr

    return stays, transitions


def calc_trend_persistence_and_transition_rate(
    regimes: Sequence[str],
) -> Tuple[float, float]:
    """
    Trend persistence = fraction of consecutive steps that *stay* in same regime.
    Transition rate = fraction of steps that flip regime.

    Both in [0, 1]. If not enough history, both 0.0.
    """
    stays, transitions = _count_transitions(regimes)
    total_pairs = stays + transitions
    if total_pairs == 0:
        return 0.0, 0.0
    persistence = stays / total_pairs
    transition_rate = transitions / total_pairs
    return persistence, transition_rate


def calc_micro_coherence(
    regimes: Sequence[str],
    cfg: RegimeMetricsConfig,
) -> Tuple[float, float, float]:
    """
    Returns:
        micro_coh: micro-coherence score in [-1, +1]
        entropy_fast: short-window entropy [0, 1]
        flip_density: flips per bar in short window [0, ~1]

    Direction-aware: Trending-Up → Trending-Down counts as a flip,
    and Transitional is treated as a distinct noisy state.
    """
    if not regimes:
        return 0.0, 0.0, 0.0

    # Direction-aware labels: "Trending-Up", "Trending-Down", "Choppy", "Transitional", etc.
    # This ensures direction reversals within Trending are detected as flips.
    norm_dir = []
    for r in regimes:
        cls = r.cls if hasattr(r, "cls") else r
        direction = getattr(r, "direction", None) if hasattr(r, "cls") else None
        if direction in ("Up", "Down") and cls in cfg.directional_regimes:
            norm_dir.append(f"{cls}-{direction}")
        else:
            norm_dir.append(cls)

    w_ent = cfg.micro_entropy_window
    w_flip = cfg.micro_flip_window

    # --- Entropy over recent window (direction-aware) ---
    recent_for_entropy = norm_dir[-w_ent:]
    entropy_fast = _calc_entropy_norm_raw(recent_for_entropy)

    # --- Flip density over recent window (direction-aware) ---
    recent_for_flips = norm_dir[-w_flip:]
    flips = sum(
        1 for i in range(1, len(recent_for_flips))
        if recent_for_flips[i] != recent_for_flips[i - 1]
    )
    # Normalize by transition opportunities, not sample count.
    flip_density = flips / max(1, len(recent_for_flips) - 1)

    # --- Coherence components ---
    c_entropy_fast = 1.0 - 2.0 * entropy_fast
    c_flips_class = 1.0 - 2.0 * min(flip_density, 0.5)

    # Directional flips inside Trending are a stronger micro-level penalty.
    dir_metrics = calc_directional_persistence_and_flip_metrics(regimes, cfg)

    dir_persistence  = dir_metrics["dir_persistence"]
    dir_flip_density = dir_metrics["dir_flip_density"]
    flip_intensity   = dir_metrics["flip_intensity"]


    # Choppy discount: absence of directional flips in a Choppy tape is not
    # coherence — it is structurelessness. Without this, a 100%-Choppy window
    # produces dir_flip_density=0 → c_flips_dir=+1.0, inflating micro_coh
    # to values only a clean trending tape should achieve.
    #
    # Measure what fraction of the flip window is Choppy-labelled and scale
    # the coherence credit down proportionally.  Full Choppy → credit = 0.
    _choppy_count = sum(
        1 for lbl in recent_for_flips if lbl == "Choppy"
    )
    _choppy_frac = _choppy_count / max(1, len(recent_for_flips))
    c_flips_dir = (1.0 - 2.0 * min(dir_flip_density, 0.5)) * (1.0 - _choppy_frac)

    # Weighted blend (sum of weights normalized)
    w_ent = cfg.w_micro_entropy_fast
    w_class = cfg.w_micro_class_flip
    w_dir = cfg.w_micro_dir_flip

    micro_coh = (
        w_ent * c_entropy_fast +
        w_class * c_flips_class +
        w_dir * c_flips_dir
    ) / (w_ent + w_class + w_dir)

    micro_coh = max(-1.0, min(1.0, micro_coh))

    return micro_coh, entropy_fast, flip_density

def calc_directional_persistence_and_flip_metrics(
    regimes: Sequence[str],
    cfg: RegimeMetricsConfig,
    timestamps: Optional[Sequence[datetime]] = None,
):
    """
    Directional stability in direction-bearing regimes.

    Returns dict with raw counters + derived metrics.
    """

    if not regimes:
        return {
            "dir_persistence": cfg.dir_persistence_default,
            "dir_flip_density": 0.0,
            "flip_intensity": 0.0,
            "avg_dir_segment_len": 0.0,
            "dir_sample_count": 0,
            "dir_flip_count": 0,
        }

    w = int(cfg.dir_persistence_window) if cfg.dir_persistence_window else len(regimes)
    recent = list(regimes)[-w:]

    dirs = []
    for r in recent:
        cls, d = _get_cls_dir(r)
        if not _is_directional_cls(cls, cfg):
            continue
        if d == "Up":
            dirs.append(+1)
        elif d == "Down":
            dirs.append(-1)

    n = len(dirs)
    if n < 2:
        return {
            "dir_persistence": cfg.dir_persistence_default,
            "dir_flip_density": 0.0,
            "flip_intensity": 0.0,
            "avg_dir_segment_len": float(n),
            "dir_sample_count": n,
            "dir_flip_count": 0,
        }

    flip_count = sum(1 for i in range(1, n) if dirs[i] != dirs[i - 1])
    dir_flip_density = flip_count / max(1, n - 1)
    dir_persistence = 1.0 - dir_flip_density

    # Segment lengths
    run_lengths = []
    run = 1
    for i in range(1, n):
        if dirs[i] == dirs[i - 1]:
            run += 1
        else:
            run_lengths.append(run)
            run = 1
    run_lengths.append(run)

    avg_seg = sum(run_lengths) / len(run_lengths)
    flip_intensity = dir_flip_density * (1.0 / max(1.0, avg_seg))

    # Thin-sample coverage guard: if less than dir_persistence_min_coverage of the
    # window has directional content (e.g. session dominated by Choppy/Transitional),
    # the computed dir_persistence is statistically unreliable — fall back to default.
    window_size = len(recent)
    coverage = n / max(1, window_size)
    if coverage < cfg.dir_persistence_min_coverage:
        dir_persistence = cfg.dir_persistence_default
    else:
        # Staleness guard: if the most recent block is non-directional (Choppy /
        # Transitional / Range), the directional reads come entirely from earlier
        # blocks. Discount dir_persistence toward default proportional to how
        # long ago the last directional block ended.
        #
        # Count how many trailing blocks in `recent` are non-directional.
        trailing_non_dir = 0
        for r in reversed(recent):
            cls, _ = _get_cls_dir(r)
            if not _is_directional_cls(cls, cfg):
                trailing_non_dir += 1
            else:
                break
        if trailing_non_dir > 0:
            # staleness_frac: fraction of the window that is "stale" at the tail
            staleness_frac = _clamp01(trailing_non_dir / max(1, window_size))
            # Blend from computed toward default: full computed at 0 staleness,
            # full default at 100% staleness.
            dir_persistence = (
                (1.0 - staleness_frac) * dir_persistence +
                staleness_frac * cfg.dir_persistence_default
            )

    return {
        "dir_persistence": _clamp01(dir_persistence),
        "dir_flip_density": _clamp01(dir_flip_density),
        "flip_intensity": _clamp01(flip_intensity),
        "avg_dir_segment_len": avg_seg,
        "dir_sample_count": n,
        "dir_flip_count": flip_count,
    }


def calc_effective_trend_persistence(
    class_persistence: float,
    dir_persistence: float,
) -> float:
    """Conservative effective persistence used by MCS structural layer."""
    return max(0.0, min(1.0, class_persistence * dir_persistence))


def calc_recent_trend_fraction(
    regimes: Sequence[str],
    cfg: RegimeMetricsConfig,
    window: int = 30,
) -> float:
    """
    Fraction of trend-friendly regimes in the last N samples.

    When the sequence is shorter than `window` (early session / block-based
    sequences with few blocks) the window saturates and "recent" becomes
    identical to the full-session average — providing no recency information.

    Fix: exponentially weight samples so the tail always dominates.
    The most recent sample carries weight α, the oldest carries weight α^N,
    where α = exp(ln(0.1) / window) ≈ 0.926 for window=30.  This ensures the
    last ~10% of the window carries >50% of the total weight regardless of how
    many blocks are present.
    """
    if not regimes:
        return 0.0

    recent = regimes[-window:]
    trend_set = set(cfg.trend_regimes)

    import math as _math
    n = len(recent)
    # decay rate: oldest block has weight 0.1 relative to newest
    alpha = _math.exp(_math.log(0.1) / max(1, window))

    total_w = 0.0
    trend_w = 0.0
    for i, r in enumerate(recent):
        # i=0 is oldest in the slice; weight increases toward the tail
        age = n - 1 - i          # 0 = newest, n-1 = oldest
        w = alpha ** age
        cls = r.cls if hasattr(r, "cls") else r
        if cls in trend_set:
            trend_w += w
        total_w += w

    return trend_w / max(total_w, 1e-12)


def calc_trend_fraction(regimes: Sequence[str], cfg: "RegimeMetricsConfig") -> float:
    """Fraction of samples whose regime CLASS is in cfg.trend_regimes."""
    if not regimes:
        return 0.0
    trend_set = set(cfg.trend_regimes)
    trend_count = 0
    for r in regimes:
        cls, _d = _get_cls_dir(r)
        if cls in trend_set:
            trend_count += 1
    return trend_count / len(regimes)


def calc_transitions_per_hour(
    regimes: Sequence[str],
    timestamps: Optional[Sequence[datetime]]
) -> float:
    """
    Estimate transitions per hour using timestamps.
    If timestamps unavailable → return 0.
    """
    if timestamps is None:
        return 0.0
    if len(regimes) < 2 or len(timestamps) < 2:
        return 0.0

    stays, flips = _count_transitions(regimes)
    total_secs = (timestamps[-1] - timestamps[0]).total_seconds()
    if total_secs <= 0:
        return 0.0

    hours = total_secs / 3600
    return flips / hours if hours > 0 else 0.0


def calc_price_flip_density(
    close_series: Optional[Sequence[float]],
    window: int = 48,
) -> float:
    """
    Direction-change density on price closes.
    Uses sign(close[t]-close[t-1]); zero moves are ignored.
    """
    if close_series is None:
        return 0.0

    vals: List[float] = []
    for x in close_series:
        try:
            v = float(x)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            vals.append(v)

    if len(vals) < 3:
        return 0.0

    w = max(3, int(window))
    recent = vals[-w:]

    signs: List[int] = []
    for i in range(1, len(recent)):
        d = recent[i] - recent[i - 1]
        if d > 0:
            signs.append(+1)
        elif d < 0:
            signs.append(-1)

    if len(signs) < 2:
        return 0.0

    flips = sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1])
    return _clamp01(flips / max(1, len(signs) - 1))


def calc_stability_ratio(
    regimes: Sequence[str],
    cfg: RegimeMetricsConfig,
) -> float:
    """
    Stability ratio in [-1, +1]:

        (time_in_stable_trend_regimes - time_in_unstable_regimes)
        ---------------------------------------------------------
        (time_in_stable_trend_regimes + time_in_unstable_regimes)

    Neutral regimes are ignored in numerator and denominator.

    +1.0 → all trend_regimes, 0 unstable.
    -1.0 → all unstable_regimes, 0 trend.
     0.0 → balanced or insufficient info.
    """
    trend_set = {"Trending"}  # Option B invariant
    unstable_set = set(cfg.unstable_regimes)
    # Normalize regime sequence to regime class strings
    norm_regimes = [
        r.cls if hasattr(r, "cls") else r
        for r in regimes
    ]
    
    trend_count = sum(1 for r in norm_regimes if r in trend_set)
    unstable_count = sum(1 for r in norm_regimes if r in unstable_set)

    denom = trend_count + unstable_count
    if denom == 0:
        return 0.0
    return (trend_count - unstable_count) / denom

def _calc_entropy_norm_raw(labels: Sequence[str]) -> float:
    """
    Normalized Shannon entropy over pre-computed string labels, in [0, 1].
    Used by direction-aware micro-coherence where labels already encode direction.
    """
    n = len(labels)
    if n == 0:
        return 0.0
    counts: Dict[str, int] = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    probs = [(c / n) for c in counts.values()]
    k = len(probs)
    if k <= 1:
        return 0.0
    eps = 1e-12
    H = -sum(p * math.log(p + eps) for p in probs)
    # Normalise by the full direction-aware label alphabet (Transitional, Range, Choppy,
    # Trending-Up, Trending-Down = 5) so early-session windows with few observed labels
    # do not inflate entropy by normalising against log(k_present) instead of log(5).
    H_max = math.log(max(k, 5))
    if H_max <= 0:
        return 0.0
    return min(1.0, H / H_max)


def calc_entropy_norm(
    regimes: Sequence[str],
    cfg: RegimeMetricsConfig,
) -> float:
    """
    Normalized Shannon entropy of regime distribution, in [0, 1].

    0.0 → perfectly ordered (all one regime)
    1.0 → maximally disordered (all regimes equally likely)
    """
    n = len(regimes)
    if n == 0:
        return 0.0

    # Frequency per regime CLASS (Option B invariant)
    counts: Dict[str, int] = {}
    for r in regimes:
        key = r.cls if hasattr(r, "cls") else r
        counts[key] = counts.get(key, 0) + 1

    probs = [(c / n) for c in counts.values()]
    k = len(probs)
    if k <= 1:
        return 0.0

    # Shannon entropy H = -sum p log p
    eps = cfg.entropy_eps
    H = -sum(p * math.log(p + eps) for p in probs)
    # Normalise by the full class alphabet (Trending, Range, Transitional, Choppy = 4)
    # so early-session windows with only 1–2 classes do not inflate entropy by using
    # log(k_present) as the denominator instead of log(4).
    H_max = math.log(max(k, 4))
    if H_max <= 0:
        return 0.0

    return H / H_max


def calc_burstiness(
    regimes: Sequence[str],
) -> float:
    """
    Burstiness / clustering measure based on run lengths between regime changes.

    Uses the Goh-Barabási burstiness metric:
        B = (σ - μ) / (σ + μ) in [-1, 1]

    Applied to lengths of constant *regime-class* runs (Option B invariant).

    Interpretation:
        B ≈ -1  → very regular regime durations.
        B ≈ 0   → Poisson-like, random-ish.
        B ≈ +1  → extremely bursty: many short + a few long runs.

    For MCS, high B is treated as *less* stable (sign inverted upstream).
    """
    n = len(regimes)
    if n == 0:
        return 0.0

    # Normalize to regime CLASS (ignore direction)
    norm = [
        r.cls if hasattr(r, "cls") else r
        for r in regimes
    ]

    # Build run lengths
    run_lengths: List[int] = []
    current_len = 1
    prev = norm[0]

    for r in norm[1:]:
        if r == prev:
            current_len += 1
        else:
            run_lengths.append(current_len)
            current_len = 1
            prev = r

    run_lengths.append(current_len)

    # Single run → perfectly regular
    if len(run_lengths) < 2:
        return -1.0

    mu = statistics.mean(run_lengths)
    sigma = statistics.pstdev(run_lengths)

    if mu + sigma == 0:
        return 0.0

    B = (sigma - mu) / (sigma + mu)
    return max(-1.0, min(1.0, B))


def calc_regime_distribution_and_bias(
    regimes: Sequence[str],
    cfg: RegimeMetricsConfig,
) -> Tuple[Dict[str, float], float]:
    """
    Returns:
        - distribution: regime_class → probability
        - regime_bias: weighted bias in [-1, +1] using cfg.regime_scores
    """
    n = len(regimes)
    if n == 0:
        return {}, 0.0

    # Count by regime CLASS (Option B invariant)
    counts: Dict[str, int] = {}
    for r in regimes:
        key = r.cls if hasattr(r, "cls") else r
        counts[key] = counts.get(key, 0) + 1

    distribution: Dict[str, float] = {
        k: c / n for k, c in counts.items()
    }

    # Direction-aware weighted bias: iterate per bar to resolve (cls, direction) score.
    # Falls back to regime_scores[cls] for classes without a directional entry (Range, etc.).
    bias = 0.0
    for r in regimes:
        cls, direction = _get_cls_dir(r)
        score = cfg.regime_directional_scores.get(
            (cls, direction),
            cfg.regime_scores.get(cls, 0.0),
        )
        bias += score / n

    # Hard clamp bias to [-1, 1]
    bias = max(-1.0, min(1.0, bias))
    return distribution, bias

def calc_trend_noise_fractions(
    regimes: Sequence[str],
    entropy_fast: float,
    flip_density: float,
    transition_rate: float,
    dir_metrics: dict,
    cfg: RegimeMetricsConfig,
    price_flip_density: float = 0.0,
):
    """
    Quantitative noise model.

    noise_frac measures actual instability felt by strategies:
    - entropy_fast and flip_density are now direction-aware
    - unstable_frac captures Transitional + Choppy time as noise
    """

    # Directional instability
    dir_flip_density = dir_metrics["dir_flip_density"]
    flip_intensity   = dir_metrics["flip_intensity"]

    # Fraction of bars in unstable regimes (Transitional, Choppy)
    # computed over the recent micro window for better recency sensitivity.
    recent_w = max(1, max(cfg.micro_entropy_window, cfg.micro_flip_window))
    recent_regimes = list(regimes)[-recent_w:]
    unstable_set = set(cfg.unstable_regimes)
    unstable_count = sum(
        1 for r in recent_regimes
        if (r.cls if hasattr(r, "cls") else r) in unstable_set
    )
    unstable_frac = unstable_count / max(1, len(recent_regimes))

    # --- Transitional tail-dominance penalty (recent-window relative) ---
    # Computed only inside recent_regimes (same recency window as unstable_frac).
    # If trailing Transitional dominates the immediately preceding run in this
    # window, boost noise. Ratio 1:1 => no penalty, 1:5+ => full penalty.
    unstable_effective = unstable_frac
    tail_ratio = 0.0
    if recent_regimes:
        tail_len = 0
        for r in reversed(recent_regimes):
            cls = r.cls if hasattr(r, "cls") else r
            if cls == "Transitional":
                tail_len += 1
            else:
                break

        if tail_len > 0:
            prev_len = 0
            remaining = recent_regimes[: len(recent_regimes) - tail_len]
            if remaining:
                last_cls = remaining[-1].cls if hasattr(remaining[-1], "cls") else remaining[-1]
                for r in reversed(remaining):
                    cls = r.cls if hasattr(r, "cls") else r
                    if cls == last_cls:
                        prev_len += 1
                    else:
                        break

            # Session-start safeguard: if no prior run exists, treat as
            # neutral (ratio 1.0 => penalty 0.0) to avoid over-penalizing
            # startup noise when the window is entirely Transitional.
            if prev_len == 0:
                tail_ratio = 1.0
            else:
                tail_ratio = tail_len / prev_len
            tail_penalty = _clamp01((tail_ratio - 1.0) / 4.0)
            unstable_effective = _clamp01(max(unstable_frac, tail_penalty))

    w_price_flip = getattr(cfg, "noise_w_price_flip_density", 0.0)
    w_sum = (
        cfg.noise_w_entropy_fast + cfg.noise_w_flip_density +
        cfg.noise_w_dir_flip_density + cfg.noise_w_flip_intensity +
        cfg.noise_w_transition_rate + cfg.noise_w_unstable_frac +
        w_price_flip
    )
    if w_sum <= 0:
        warnings.warn(
            f"[regime_metrics] noise_w_* sum is {w_sum:.3f} (non-positive). "
            "Using nf=1.0 — noise_frac will be near zero. Check config.",
            stacklevel=2,
        )
        nf = 1.0
    elif abs(w_sum - 1.0) > 0.01:
        warnings.warn(
            f"[regime_metrics] noise_w_* sum is {w_sum:.3f} (expected 1.0). "
            "Auto-normalizing. Adjust config weights to suppress this warning.",
            stacklevel=2,
        )
        nf = w_sum
    else:
        nf = 1.0

    noise_frac = (
        cfg.noise_w_entropy_fast * _clamp01(entropy_fast) +
        cfg.noise_w_flip_density * _clamp01(flip_density) +
        cfg.noise_w_dir_flip_density * _clamp01(dir_flip_density) +
        cfg.noise_w_flip_intensity * _clamp01(flip_intensity) +
        cfg.noise_w_transition_rate * _clamp01(transition_rate) +
        cfg.noise_w_unstable_frac * _clamp01(unstable_effective) +
        w_price_flip * _clamp01(price_flip_density)
    ) / nf

    return _clamp01(noise_frac), unstable_frac, unstable_effective, tail_ratio


def compute_vix_modifier(vix: Optional[float]) -> float:
    """
    Convert India VIX into a small modifier in roughly [-0.25, +0.10].

    Idea:
        - Very low VIX → slightly more trust in trend-following.
        - Normal VIX → neutral.
        - Elevated VIX → modest penalty.
        - High VIX → stronger risk-off penalty.
    """
    if vix is None or not math.isfinite(vix):
        return 0.0

    if vix < 14.0:
        return +0.10
    elif vix < 17.0:
        return 0.0
    elif vix < 21.0:
        return -0.10
    else:
        return -0.25


# ──────────────────────────────────────────────────────────────
#  MCS computation
# ──────────────────────────────────────────────────────────────
def compute_mcs(
    regimes: Iterable[str],
    timestamps: Optional[Sequence[datetime]] = None,
    close_series: Optional[Sequence[float]] = None,
    lookback: Optional[int] = None,
    cfg: Optional[RegimeMetricsConfig] = None,
    rules_score: Optional[float] = None,
    vix_value: Optional[float] = None,
    slope_context: Optional[Dict[str, float]] = None,
    logger: Optional["logging.Logger"] = None,  # type: ignore[name-defined]
) -> Dict[str, object]:
    """
    Compute Market Coherence Score (MCS) from a sequence of regime labels.

    MCS 2.1:
        - Structural layer (persistence, stability, entropy, burstiness, bias)
        - Micro-coherence layer (entropy_fast, flip_density)
        - Optional rules_score (rules-based classifier, normalized to [-1, +1])
        - Optional vix_value (India VIX)
        - Optional slope_context → slope coherence index (SCI)
        - Derived:
            * rtri: regime transition risk index [0, 1]
            * toi: trend opportunity index [0, 1]
            * nri: noise risk index [0, 1]
    """
    if cfg is None:
        cfg = get_default_config()

    # Guard against partial config upgrades (fail fast with a clear message)
    for _k in (
        "range_trend_frac_ceiling",
        "range_entropy_fast_ceiling",
        "range_nri_ceiling",
        "range_flip_density_ceiling",
        "range_mcs_floor",
    ):
        if not hasattr(cfg, _k):
            raise AttributeError(f"RegimeMetricsConfig missing required field: {_k}")

    seq = _ensure_sequence(regimes)
    if lookback is not None and lookback > 0:
        seq = seq[-lookback:]

    n = len(seq)
    if n == 0:
        result = {
            "mcs": 0.0,
            "band": MarketRegimeBand.BALANCED,
            "n": 0,
            "metrics": {},
            "components": {},
            "diagnostics": {},
            "summary": "mcs: no history → 0.00 (balanced)",
        }
        if logger:
            logger.warning(result["summary"])
        else:
            print(result["summary"])
        return result

    # align timestamps if supplied
    if timestamps is not None and len(timestamps) >= n:
        ts = timestamps[-n:]
    else:
        ts = None

    # ── structural metrics
    class_persistence, transition_rate = calc_trend_persistence_and_transition_rate(seq)

    micro_coh, entropy_fast, flip_density = calc_micro_coherence(seq, cfg)

    # OHLC-level chop proxy (price direction-flip density)
    if close_series is not None:
        close_vals = list(close_series)
        if lookback is not None and lookback > 0:
            close_vals = close_vals[-lookback:]
    else:
        close_vals = None
    price_flip_density = calc_price_flip_density(
        close_vals,
        window=getattr(cfg, "price_flip_window", 48),
    )


    # Directional stability inside Trending
    dir_metrics = calc_directional_persistence_and_flip_metrics(seq, cfg, ts)
    dir_persistence   = dir_metrics["dir_persistence"]
    dir_flip_density  = dir_metrics["dir_flip_density"]
    flip_intensity    = dir_metrics["flip_intensity"]
    avg_dir_seg       = dir_metrics["avg_dir_segment_len"]

    # trend fraction (reintroduced)
    trend_frac = calc_trend_fraction(seq, cfg)

    # noise fraction (now safe: entropy_fast and flip_density exist)
    noise_frac, unstable_frac_raw, unstable_effective, transitional_tail_ratio = calc_trend_noise_fractions(
        regimes=seq,
        entropy_fast=entropy_fast,
        flip_density=flip_density,
        transition_rate=transition_rate,
        dir_metrics=dir_metrics,
        cfg=cfg,
        price_flip_density=price_flip_density,
    )

    # ── tape hostility (execution risk flag)
    # Triggers on: (1) classic noisy tape (high entropy + high flips), OR
    # (2) high entropy alone with elevated noise fraction (direction chop without class flips).
    tape_hostile = (
        (entropy_fast >= cfg.tape_hostile_entropy_fast and flip_density >= cfg.tape_hostile_flip_density) or
        (entropy_fast >= cfg.tape_hostile_entropy_high and noise_frac >= cfg.tape_hostile_noise_frac)
    )

    # Conservative effective persistence
    # Attenuate class_persistence by trend participation so regime-stable but non-trending
    # sessions (e.g. Transitional→Trending→Range) don't report misleadingly high persistence.
    # Floor 0.5 preserves some credit even in fully range/transitional sessions.
    trend_participation = 0.5 + 0.5 * trend_frac
    trend_attenuated_persistence = _clamp01(class_persistence * trend_participation)
    raw_persistence = calc_effective_trend_persistence(trend_attenuated_persistence, dir_persistence)

    # Penalize persistence in noisy tape
    persistence = raw_persistence * (1.0 - 0.35 * noise_frac)
    persistence = _clamp01(persistence)

    raw_stability = calc_stability_ratio(seq, cfg)

    # Penalize stability when tape is noisy (attenuation, not destruction)
    stability_ratio = raw_stability * (1.0 - 0.28 * noise_frac)
    stability_ratio = max(-1.0, min(1.0, stability_ratio))
    entropy_norm = calc_entropy_norm(seq, cfg)
    burstiness = calc_burstiness(seq)
    distribution, regime_bias = calc_regime_distribution_and_bias(seq, cfg)


    recent_trend_frac = calc_recent_trend_fraction(seq, cfg, window=30)
    transitions_per_hour = calc_transitions_per_hour(seq, ts)
    if ts is not None and len(ts) >= 2:
        duration_min = (ts[-1] - ts[0]).total_seconds() / 60.0
    else:
        duration_min = len(seq) * 1.0   # assume ~1 min per bar as fallback


    metrics = {
        "trend_persistence": persistence,
        "class_persistence": class_persistence,
        "dir_persistence": dir_persistence,
        "dir_flip_density": dir_flip_density,
        "flip_intensity": flip_intensity,
        "avg_dir_segment_len": avg_dir_seg,
        "transition_rate": transition_rate,
        "stability_ratio": stability_ratio,
        "entropy_norm": entropy_norm,
        "burstiness": burstiness,
        "regime_bias": regime_bias,
        "trend_frac": trend_frac,
        "noise_frac": noise_frac,
        "price_flip_density": price_flip_density,
        "unstable_frac_raw": unstable_frac_raw,
        "unstable_effective": unstable_effective,
        "transitional_tail_ratio": transitional_tail_ratio,
        "recent_trend_frac": recent_trend_frac,
        "transitions_per_hour": transitions_per_hour,
        "duration_min": duration_min,
        "dir_sample_count": dir_metrics["dir_sample_count"],
        "dir_flip_count": dir_metrics["dir_flip_count"],
        "tape_hostile": tape_hostile,
    }

    # ── normalized structural components in [-1, +1]
    c_persistence = 2.0 * persistence - 1.0
    c_transition = 1.0 - 2.0 * transition_rate
    c_stability = stability_ratio
    c_entropy = 1.0 - 2.0 * entropy_norm
    c_burstiness = -burstiness
    # Scale abs(bias) by trend_frac so only actually-trending bars contribute structural quality.
    # Pure Choppy/Transitional sessions have high abs(bias) from negative scores but low trend_frac,
    # which correctly suppresses the structural contribution.
    # regime_bias (signed) is still reported in metrics for directional context.
    c_regime_bias = trend_frac * abs(regime_bias)

    # ── structural aggregation
    mcs_structural = (
        cfg.w_regime_bias * c_regime_bias +
        cfg.w_stability_ratio * c_stability +
        cfg.w_persistence * c_persistence +
        cfg.w_entropy * c_entropy +
        cfg.w_transition * c_transition +
        cfg.w_burstiness * c_burstiness
    )
    mcs_structural = max(-1.0, min(1.0, mcs_structural))

    # ── rules-based score (optional)
    if rules_score is None or not math.isfinite(rules_score):
        rules_boost = 0.0
    else:
        rules_boost = max(-1.0, min(1.0, float(rules_score)))

    # ── VIX modifier
    vix_mod = compute_vix_modifier(vix_value)

    # ── slope coherence (optional)
    if slope_context:
        sci = compute_slope_coherence(
            slope_long=slope_context.get("slope_long", 0.0),
            slope_fast=slope_context.get("slope_fast", 0.0),
            slope_micro=slope_context.get("slope_micro", 0.0),
            vwap_slope=slope_context.get("vwap_slope", None),
        )
    else:
        sci = 0.0

    # ── top-level blend — normalize by active weight so dormant inputs
    # (rules_score=None, vix_value=None) don't compress the ceiling below 1.0.
    _active_w = cfg.w_structural + cfg.w_micro
    if rules_boost != 0.0:
        _active_w += cfg.w_rules
    if vix_mod != 0.0:
        _active_w += cfg.w_vix
    mcs_final = (
        cfg.w_structural * mcs_structural +
        cfg.w_micro * micro_coh +
        cfg.w_rules * rules_boost +
        cfg.w_vix * vix_mod
    ) / _active_w
    mcs_final = max(-1.0, min(1.0, mcs_final))

    # ── Hard defensive caps ─────────────────────────────────────────

    # Case 1: hostile tape (high entropy + high flip density) — cap but allow BALANCED
    if tape_hostile:
        mcs_final = min(mcs_final, 0.28)

    # Case 2: noisy tape even if direction is stable
    if entropy_fast >= 0.80 and flip_density >= 0.30:
        mcs_final = min(mcs_final, 0.35)

    # Case 3: overwhelming noise → heavy cap
    if noise_frac >= 0.82:
        mcs_final = min(mcs_final, 0.15)

    # ── conservative caps (directional chop should not look "coherent")
    if dir_persistence < cfg.dir_persistence_floor:
        mcs_final = min(mcs_final, cfg.dir_mcs_cap)


    # ── regime transition risk index (RTRI) in [0, 1]
    # stateless version: depends only on current entropy_fast + flip_density
    raw_rtri = 0.5 * entropy_fast + 0.5 * flip_density
    rtri = max(0.0, min(1.0, raw_rtri))

    # ── trend opportunity index (TOI) in [0, 1]
    raw_toi = (
        0.5 * mcs_final +
        0.3 * micro_coh +
        0.3 * sci -
        0.5 * rtri
    )
    toi = max(0.0, min(1.0, (raw_toi + 1.0) / 2.0))

    # ── noise risk index (NRI) in [0, 1]
    # Normalized: positive weights sum to 1.0 so NRI uses the full [0,1] range
    # as a gradient rather than clamping early.
    # Thresholds recalibrated from unnormalized (÷~2.2):
    #   range_nri_ceiling  0.65 → 0.35
    #   Gate B pass        <0.70 → <0.35   fail >0.85 → >0.45
    #   balance_resolving  <0.55 → <0.30
    #   NOISE_DOMINANT     >=0.70 → >=0.40
    #   RISK_OVERRIDES     >=0.65 → >=0.35
    #   RB RED nri         >0.70 → >0.35   MR LOW <0.40 → <0.20   MR GREEN >0.60 → >0.30
    # combo_high_chop patch:
    #   include OHLC price_flip_density and reduce dependence on low-signal
    #   directional flip terms during slope-with-whipsaw phases.
    raw_nri = (
        cfg.nri_w_entropy_fast * entropy_fast +
        cfg.nri_w_flip_density * flip_density +
        cfg.nri_w_dir_flip_density * dir_flip_density +
        cfg.nri_w_flip_intensity * flip_intensity +
        cfg.nri_w_rtri * rtri +
        cfg.nri_w_noise_frac * noise_frac +
        cfg.nri_w_price_flip_density * price_flip_density +
        cfg.nri_w_unstable_frac * unstable_frac_raw -
        cfg.nri_w_sci_abs_penalty * abs(sci)
    )

    nri = max(0.0, min(1.0, raw_nri))

    # ── band classification (thresholds + hard risk overrides)
    # if noise_frac >= cfg.noise_force_defensive:
    #     band = MarketRegimeBand.DEFENSIVE
    # elif mcs_final >= cfg.upper_band:
    #     band = MarketRegimeBand.TREND_CONFIDENT
    # elif mcs_final <= cfg.lower_band:
    #     band = MarketRegimeBand.DEFENSIVE
    # else:
    #     band = MarketRegimeBand.BALANCED

    # ── band classification (risk-first, phase-aware) ─────────────────────

    # ── balance resolving: all three must align — tape settling, noise falling, direction forming
    balance_resolving = (
        entropy_fast < 0.65
        and nri < 0.30
        and trend_frac > 0.55
    )

    # Hard defensive override (overwhelming noise only — tape_hostile now caps MCS instead)
    if noise_frac >= cfg.noise_force_defensive:
        band = MarketRegimeBand.DEFENSIVE

    # Established trend continuation (requires trend participation + directional stability)
    elif (
        mcs_final >= cfg.upper_band
        and trend_frac >= 0.58
        and dir_persistence >= cfg.dir_persistence_floor
    ):
        band = MarketRegimeBand.TREND_CONFIDENT

    # Range-breakout / imbalance forming (balance resolving, not full trend yet)
    elif (
        mcs_final >= cfg.range_mcs_floor
        and mcs_final < cfg.upper_band
        and trend_frac <= cfg.range_trend_frac_ceiling
        and entropy_fast <= cfg.range_entropy_fast_ceiling
        and nri <= cfg.range_nri_ceiling
        and flip_density <= cfg.range_flip_density_ceiling
    ):
        band = MarketRegimeBand.RANGE_BREAKOUT


    # Default: balanced auction / compression / mixed
    else:
        band = MarketRegimeBand.BALANCED

    components = {
        "structural": mcs_structural,
        "micro": micro_coh,
        "rules": rules_boost,
        "vix_mod": vix_mod,
        "sci": sci,
        "c_persistence": c_persistence,
        "c_transition": c_transition,
        "c_stability": c_stability,
        "c_entropy": c_entropy,
        "c_burstiness": c_burstiness,
        "c_regime_bias": c_regime_bias,
    }

    diagnostics = {
        "trend_frac": trend_frac,
        "noise_frac": noise_frac,
        "unstable_frac_raw": unstable_frac_raw,
        "unstable_effective": unstable_effective,
        "transitional_tail_ratio": transitional_tail_ratio,
        "recent_trend_frac": recent_trend_frac,
        "transitions_per_hour": transitions_per_hour,
        "entropy": entropy_norm,
        "entropy_fast": entropy_fast,
        "flip_density": flip_density,
        "price_flip_density": price_flip_density,
        # Backward-compatible alias for legacy callers expecting micro in diagnostics.
        "micro_coherence": micro_coh,
        "bias": regime_bias,
        "persistence": persistence,
        "burst": burstiness,
        "rtri": rtri,
        "toi": toi,
        "nri": nri,
        "tape_hostile": tape_hostile,
        "balance_resolving": balance_resolving,
        "confidence": _clamp01(((mcs_final + 1) / 2) * (1.0 - noise_frac)),
    }

    summary = (
        f"mcs={mcs_final:+.2f} band={band} | "
        f"struct={mcs_structural:+.2f} micro={micro_coh:+.2f} "
        f"rules={rules_boost:+.2f} vix={vix_mod:+.2f} sci={sci:+.2f} | "
        f"toi={toi:.2f} nri={nri:.2f} rtri={rtri:.2f} | "
        f"trend={trend_frac:.2f} noise={noise_frac:.2f} "
        f"recent_trend={recent_trend_frac:.2f} "
        f"ent={entropy_norm:.2f} ent_fast={entropy_fast:.2f} "
        f"flips={flip_density:.2f} pflip={price_flip_density:.2f}"
    )

    if logger:
        logger.info(summary)
    else:
        print(summary)

    return {
        "mcs": float(mcs_final),
        "band": band,
        "n": n,
        "metrics": metrics,
        "components": components,
        "diagnostics": diagnostics,
        "summary": summary,
    }


# Pretty terminal display for MCS 2.1 results (Unicode block edition)

def _bar(val: float, width: int = 10) -> str:
    """
    Unicode block bar with minimum visual cue.
    Guarantees at least one light block (░) even if val is 0.0.
    """

    val = max(0.0, min(1.0, val))

    # Convert to bar size
    blocks = int(val * width)

    # Partial remainder block
    remainder = (val * width) - blocks
    if   remainder >= 0.75: part = "▓"
    elif remainder >= 0.50: part = "▒"
    elif remainder >= 0.25: part = "░"
    else: part = ""

    # --- NEW: Force minimum visibility ---
    if blocks == 0 and part == "":
        return "░" + " " * (width - 1)

    # Standard behaviour
    return "█" * blocks + part + " " * (width - blocks - (1 if part else 0))

def _arrow(delta: float) -> str:
    """Return directional arrow for delta values."""
    if delta > 0.0001:
        return f"↑ {delta:+.2f}"
    elif delta < -0.0001:
        return f"↓ {delta:+.2f}"
    else:
        return f"→ {delta:+.2f}"


def confidence_bar(mcs: float, noise_frac: float = 0.0, width: int = 10):
    """
    Convert MCS [-1, +1] into a 0–1 confidence value and render bar.

    Confidence here is "tradability confidence", not directional belief.
    We suppress it when tape noise is high.
    """
    base = (mcs + 1.0) / 2.0   # [0, 1]
    nf = max(0.0, min(1.0, float(noise_frac)))

    conf = base * (1.0 - nf)
    conf = max(0.0, min(1.0, conf))

    return _bar(conf, width), int(conf * 100)


def print_matrix(res: dict) -> str:
    """
    Two-line MCS summary (for logger).
    Line 1 = structural metrics.
    Line 2 = delta arrows + change magnitudes.
    """

    d = res["diagnostics"]
    m = res["metrics"]

    delta_mcs   = res.get("delta_mcs", 0.0)
    delta_micro = res.get("delta_micro", 0.0)
    delta_efast = res.get("delta_entropy_fast", 0.0)

    # confidence 0–100%
    nf = float(d.get("noise_frac", 0.0))
    conf = int(((res["mcs"] + 1) / 2) * (1.0 - nf) * 100)

    # clean band name
    band_clean = str(res["band"]).split(".")[-1]

    # float formatters
    f  = lambda x: f"{x:.2f}"
    fs = lambda x: f"{x:+.2f}"

    
    indent = " " * 8
    # ---- Line 1: main coherence state ----
    line1 = (
        f"MCS={f(res['mcs'])} | "
        f"band={band_clean} | "
        f"TOI={f(d['toi'])} | "
        f"NRI={f(d['nri'])} | "
        f"bias={fs(m['regime_bias'])} | "
        f"conf={conf}% {indent}"
    )

    # ---- Line 2: delta arrows ----
    
    line2 = (
        f"{indent}Δ MCS {_arrow(delta_mcs)}"
        f"    Δ Micro {_arrow(delta_micro)}"
        f"    Δ EntFast {_arrow(delta_efast)}"
    )

    return line1 + " ◼︎◼︎◼︎ " + line2


def render_matrix(res: dict, now: datetime, day_str: str, width: int = 12) -> str:

    d = res["diagnostics"]
    c = res["components"]
    m = res["metrics"]

    delta_mcs   = res.get("delta_mcs", 0.0)
    delta_micro = res.get("delta_micro", 0.0)
    delta_efast = res.get("delta_entropy_fast", 0.0)

    # bar + numeric formatters
    def B(val): return _bar(max(0.0, min(1.0, val)), width)
    F  = lambda x: f"{x:>6.2f}"
    FS = lambda x: f"{x:>+6.2f}"
    GAP = "     "

    # confidence computation
    nf = float(d.get("noise_frac", 0.0))
    conf_bar, conf_pct = confidence_bar(
        res["mcs"],
        noise_frac=float(d.get("noise_frac", 0.0)),
        width=12
    )

    

    # one-line summary
    summary_line = (
        f"[SUMMARY] MCS {FS(res['mcs'])} | "
        f"TOI {F(d['toi'])} | "
        f"NRI {F(d['nri'])} | "
        f"Bias {FS(m['regime_bias'])} | "
        f"Regime {res['band']}"
    )

    # delta line
    delta_line = (
        f" Δ MCS { _arrow(delta_mcs) }"
        f"    Δ Micro { _arrow(delta_micro) }"
        f"    Δ EntFast { _arrow(delta_efast) }"
    )
    timestamp = now.strftime("%H:%M")
    lines = []
    lines.append(summary_line + "\n")
    lines.append(f"[{day_str}  –  {timestamp}]\n\n")
    lines.append("───────────────────────────────────────────────────────────────────────────────────────")
    lines.append(f"                  MARKET COHERENCE MATRIX (DASHBOARD - MCS v2.2) ")
    lines.append("───────────────────────────────────────────────────────────────────────────────────────\n")
    
   
    # --- Main matrix sections ---
    lines.append(" STRUCTURAL LAYER                             MICRO / TAPE")
    lines.append("─────────────────────────────────────────    ───────────────────────────────────────────")

    lines.append(
        f" Persistence        : {B(m['trend_persistence'])} {FS(m['trend_persistence'])}"
        f"{GAP}Micro-Coherence     : {B(c['micro'])} {FS(c['micro'])}"
    )

    lines.append(
        f" Stability Ratio    : {B(m['stability_ratio'])} {FS(m['stability_ratio'])}"
        f"{GAP}Entropy-fast        : {B(d['entropy_fast'])} {F(d['entropy_fast'])}"
    )

    lines.append(
        f" Regime Bias        : {B(m['regime_bias'])} {FS(m['regime_bias'])}"
        f"{GAP}Flip Density        : {B(d['flip_density'])} {F(d['flip_density'])}"
    )

    lines.append(
        f" Entropy (norm)     : {B(m['entropy_norm'])} {F(m['entropy_norm'])}"
        f"{GAP}Price Flip Density  : {B(d.get('price_flip_density', 0.0))} {F(d.get('price_flip_density', 0.0))}"
    )

    lines.append(
        f" Transition Rate    : {B(m['transition_rate'])} {F(m['transition_rate'])}"
        f"{GAP}RTRI (risk)         : {B(d['rtri'])} {F(d['rtri'])}"
    )
    lines.append(
        f" Dir Persistence    : {B(m.get('dir_persistence', 0.0))} {F(m.get('dir_persistence', 0.0))}"
        f"{GAP}Dir Flip Density    : {B(m.get('dir_flip_density', 0.0))} {F(m.get('dir_flip_density', 0.0))}\n"
    )


    lines.append(" OPPORTUNITY                                  RISK")
    lines.append("─────────────────────────────────────────    ──────────────────────────────────────────")

    lines.append(
        f" TOI (Opportunity)  : {B(d['toi'])} {F(d['toi'])}"
        f"{GAP}NRI (Noise Risk)    : {B(d['nri'])} {F(d['nri'])}"
    )

    lines.append(
        f" Structural Score   : {B(c['structural'])} {FS(c['structural'])}"
        f"{GAP}Noise Fraction      : {B(m['noise_frac'])} {F(m['noise_frac'])}"
    )

    lines.append(
        f" Slope Coherence    : {B(c['sci'])} {FS(c['sci'])}"
        f"{GAP}Flip Intensity      : {B(m.get('flip_intensity', 0.0))} {F(m.get('flip_intensity', 0.0))}\n"
    )
    
    lines.append("───────────────────────────────────────────────────────────────────────────────────────")
    lines.append(f" MCS Final           : {FS(res['mcs'])} ({res['band']})")
    lines.append(f" Trend Frac          : {B(m['trend_frac'])} {F(m['trend_frac'])}")
    lines.append(f" Recent Trend (30)   : {B(m['recent_trend_frac'])} {F(m['recent_trend_frac'])}\n")

    lines.append("───────────────────────────────────────────────────────────────────────────────────────")
    lines.append(delta_line + "\n")
    lines.append(f" Routing Verdict → {res['band']}")
    lines.append("───────────────────────────────────────────────────────────────────────────────────────")
    # CONFIDENCE SECTION
    
    lines.append(f" Confidence         : {conf_bar}  {conf_pct:>3d}%")  
    #lines.append(f" Tape         : {int(tape_hostile)}")  
    lines.append("───────────────────────────────────────────────────────────────────────────────────────\n\n")

    

    return "\n".join(lines)


def _f(x):  return f"{x:.2f}"
def _fs(x): return f"{x:+.2f}"
def _get(d: dict, key: str, default=None):
    return d.get(key, default)


NARRATIVE_BLOCKS = [

    # ── STRUCTURAL ────────────────────────────────────────────

    {
        "id": "STRUCT_TREND_PRESENT",
        "section": "STRUCTURE",
        "priority": 80,
        "when": lambda r: (
            _get(r.get("diagnostics", {}), "trend_frac", 0.0) >= 0.65
            and _get(r.get("metrics", {}), "dir_persistence", 0.0) > 0.0
        ),
        "render": lambda r: (
            f"Trend structure is present (TrendFrac {_f(_get(r['diagnostics'], 'trend_frac'))}, "
            f"DirPersistence {_f(_get(r['metrics'], 'dir_persistence'))})."
        ),
    },


    {
        "id": "STRUCT_WEAK",
        "section": "STRUCTURE",
        "priority": 40,
        "when": lambda r: r["diagnostics"]["trend_frac"] <= 0.40,
        "render": lambda r: (
            f"Directional structure remains weak (TrendFrac {_f(r['diagnostics']['trend_frac'])})."
        ),
    },

    # ── NOISE / STABILITY ─────────────────────────────────────

    {
        "id": "NOISE_DOMINANT",
        "section": "NOISE",
        "priority": 95,
        "when": lambda r: (
            r["diagnostics"]["nri"] >= 0.40
            and r["diagnostics"]["entropy_fast"] >= 0.80
        ),
        "render": lambda r: (
            f"Noise dominates tape behavior (NRI {_f(r['diagnostics']['nri'])}, "
            f"EntropyFast {_f(r['diagnostics']['entropy_fast'])}), "
            f"raising false continuation risk."
        ),
    },

    {
        "id": "STABILITY_DECAY",
        "section": "NOISE",
        "priority": 70,
        "when": lambda r: r["diagnostics"]["flip_density"] >= 0.18,
        "render": lambda r: (
            f"Regime stability is degrading (FlipDensity {_f(r['diagnostics']['flip_density'])})."
        ),
    },

    # ── OPPORTUNITY vs RISK ───────────────────────────────────

    {
        "id": "OPPORTUNITY_PRESENT",
        "section": "TENSION",
        "priority": 60,
        "when": lambda r: r["diagnostics"]["toi"] >= 0.55,
        "render": lambda r: (
            f"Opportunity remains detectable (TOI {_f(r['diagnostics']['toi'])}), "
            f"but requires selectivity."
        ),
    },

    {
        "id": "RISK_OVERRIDES_OPPORTUNITY",
        "section": "TENSION",
        "priority": 90,
        "when": lambda r: (
            r["diagnostics"]["nri"] >= 0.35
            and r["diagnostics"]["toi"] <= 0.50
        ),
        "render": lambda r: (
            f"Risk currently outweighs opportunity (NRI {_f(r['diagnostics']['nri'])} "
            f"vs TOI {_f(r['diagnostics']['toi'])})."
        ),
    },

    # ── FAILURE MODES ─────────────────────────────────────────

    {
        "id": "FALSE_BREAKOUT_RISK",
        "section": "FAILURE",
        "priority": 85,
        "when": lambda r: (
            r["diagnostics"]["entropy_fast"] >= 0.80
            and _get(r.get("components", {}), "micro") is not None
            and _get(r.get("components", {}), "micro") <= 0.20
        ),
        "render": lambda r: (
            "Breakout attempts are likely to fail early due to poor micro-level follow-through."
        ),
    },

    # ── OPERATIONAL POSTURE ───────────────────────────────────

    {
        "id": "POSTURE_DEFENSIVE",
        "section": "POSTURE",
        "priority": 90,
        "when": lambda r: r["band"] == MarketRegimeBand.DEFENSIVE,
        "render": lambda r: (
            "Defensive posture is appropriate; confirmation and reduced exposure are favored."
        ),
    },

    {
        "id": "POSTURE_BALANCED",
        "section": "POSTURE",
        "priority": 50,
        "when": lambda r: r["band"] == MarketRegimeBand.BALANCED,
        "render": lambda r: (
            "Balanced posture suggests selective participation with downstream risk controls."
        ),
    },

    {
        "id": "POSTURE_TREND",
        "section": "POSTURE",
        "priority": 80,
        "when": lambda r: r["band"] == MarketRegimeBand.TREND_CONFIDENT,
        "render": lambda r: (
            "Trend-following strategies may operate with standard execution parameters."
        ),
    },

    {
        "id": "DIAGNOSTIC_GAPS",
        "section": "STRUCTURE",
        "priority": 100,
        "when": lambda r: (
            any(k not in r["diagnostics"] for k in ("flip_density", "entropy_fast"))
            or "micro" not in r.get("components", {})
        ),
        "render": lambda r: (
            "Some micro-structure diagnostics are unavailable; "
            "interpretation is based primarily on structural signals."
        ),
    },

]


def print_narrative(res: dict) -> str:
    """
    Compile a comprehensive, multi-part MCS narrative.
    """

    sections = {
        "STRUCTURE": [],
        "NOISE": [],
        "TENSION": [],
        "FAILURE": [],
        "POSTURE": [],
    }

    # collect matching blocks
    for blk in NARRATIVE_BLOCKS:
        if blk["when"](res):
            sections[blk["section"]].append(blk)

    # sort by priority within section
    for sec in sections:
        sections[sec] = sorted(
            sections[sec], key=lambda b: b["priority"], reverse=True
        )

    lines = []
    band = str(res.get("band", "")).split(".")[-1]

    lines.append("")

    for sec, blocks in sections.items():
        if not blocks:
            continue

        rendered = []
        for blk in blocks:
            try:
                rendered.append(blk["render"](res))
            except Exception:
                rendered.append(f"[{blk['id']}] rendering failed")

        # first line inline
        lines.append(f"{sec} → {rendered[0]}")

        # additional lines (if any), indented
        for extra in rendered[1:]:
            lines.append(f"           {extra}")
        lines.append("⎯" * 110)
        lines.append("")


    return "\n".join(lines).rstrip()

