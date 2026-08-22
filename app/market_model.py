"""
Real statistical market-price forecasting for AgriSina.

Replaces the previous simulation (base_price + random walk) with an
actual time-series model: Holt-Winters (triple exponential smoothing),
which captures trend + weekly/seasonal patterns — appropriate for
agri commodity prices and cheap enough to run with no GPU.

DATA NOTE (read this before shipping to real users):
This module ships with a *synthetic* historical price generator
(`generate_seed_history`) so the pipeline is genuinely testable today.
For production you MUST replace this with real historical price data —
e.g. from PBS (Pakistan Bureau of Statistics), a district market
committee (mandi) price bulletin, or a paid agri-data API. Swap it in
via `load_history_from_csv`. Until that happens, forecasts are
statistically real but trained on illustrative, not actual, prices —
say so to users if this ships before real data is wired in.
"""
from __future__ import annotations

import math
import random
from datetime import datetime, timedelta
from typing import List, Dict, Any

import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


# --------------------------------------------------------------------
# Seed / placeholder historical data (SYNTHETIC — see module docstring)
# --------------------------------------------------------------------
_BASE_PRICES_PKR_PER_MAUND = {
    "Cotton": 8500,
    "Rice": 7200,
    "Wheat": 4600,
    "Sugar": 5200,
}


def generate_seed_history(crop_name: str, weeks: int = 104, seed: int = 42) -> pd.Series:
    """
    Produces a plausible weekly price series (trend + yearly seasonality
    + noise) for local development/testing ONLY. Not real market data.
    """
    rng = random.Random(f"{crop_name}-{seed}")
    base = _BASE_PRICES_PKR_PER_MAUND.get(crop_name, 5000)

    today = datetime.now()
    dates = [today - timedelta(weeks=(weeks - i)) for i in range(weeks)]

    prices = []
    for i in range(weeks):
        # Mild upward trend over 2 years
        trend = base * 0.0015 * i
        # Yearly seasonality (harvest gluts vs off-season highs)
        seasonal = base * 0.08 * math.sin(2 * math.pi * i / 52.0)
        # Random weekly noise
        noise = rng.uniform(-0.02, 0.02) * base
        prices.append(round(base + trend + seasonal + noise, 2))

    return pd.Series(prices, index=pd.DatetimeIndex(dates), name=crop_name)


def load_history_from_csv(path: str, crop_name: str, date_col: str = "date",
                           price_col: str = "price") -> pd.Series:
    """
    Load REAL historical prices from a CSV with at least [date, price]
    columns, weekly-resampled. Use this in production instead of
    generate_seed_history() once you have an actual data source.
    """
    df = pd.read_csv(path, parse_dates=[date_col])
    df = df.set_index(date_col).sort_index()
    series = df[price_col].resample("W").mean().interpolate()
    series.name = crop_name
    return series


# --------------------------------------------------------------------
# Forecasting model
# --------------------------------------------------------------------
def forecast_prices(history: pd.Series, horizon_weeks: int = 4) -> Dict[str, Any]:
    """
    Fits Holt-Winters exponential smoothing (additive trend, additive
    yearly seasonality if enough history exists) and returns a real
    statistical forecast for the next `horizon_weeks`.
    """
    has_seasonality = len(history) >= 104  # need >=2 full cycles for period=52

    model = ExponentialSmoothing(
        history,
        trend="add",
        seasonal="add" if has_seasonality else None,
        seasonal_periods=52 if has_seasonality else None,
        initialization_method="estimated",
    )
    fit = model.fit(optimized=True)
    forecast = fit.forecast(horizon_weeks)

    # Simple residual-based confidence band (not a full prediction interval,
    # but honest and cheap — replace with statsmodels' get_prediction()
    # confidence intervals if you need statistically rigorous bands)
    residuals = fit.resid
    resid_std = float(residuals.std())

    weekly_projection = []
    for i, (date, value) in enumerate(forecast.items(), start=1):
        weekly_projection.append({
            "week_offset": i,
            "projected_average_price_pkr_per_maund": round(float(value), 2),
            "lower_bound_pkr": round(float(value) - 1.28 * resid_std, 2),   # ~80% band
            "upper_bound_pkr": round(float(value) + 1.28 * resid_std, 2),
        })

    return {
        "model": "Holt-Winters Exponential Smoothing (statsmodels)",
        "history_weeks_used": len(history),
        "seasonality_applied": has_seasonality,
        "current_spot_estimate": round(float(history.iloc[-1]), 2),
        "four_week_forward_projection": weekly_projection,
        "residual_std_pkr": round(resid_std, 2),
    }


def market_forecast_inference(query) -> dict:
    """
    Drop-in replacement for the old simulated market_forecast_inference
    in ai_models.py. Same input/output contract (query.crop_name,
    query.district), but backed by a real fitted time-series model.
    """
    history = generate_seed_history(query.crop_name)  # swap for load_history_from_csv() in prod
    result = forecast_prices(history, horizon_weeks=4)

    trend_direction = "rising" if (
        result["four_week_forward_projection"][-1]["projected_average_price_pkr_per_maund"]
        > result["current_spot_estimate"]
    ) else "falling"

    advisory_urdu = (
        "اگلے چند ہفتوں میں قیمت بڑھنے کا امکان ہے — فصل روک کر رکھیں۔"
        if trend_direction == "rising" else
        "اگلے چند ہفتوں میں قیمت کم ہونے کا امکان ہے — جلد فروخت پر غور کریں۔"
    )

    return {
        "crop": query.crop_name,
        "target_district": query.district,
        "model_used": result["model"],
        "seasonality_applied": result["seasonality_applied"],
        "current_spot_market_average": result["current_spot_estimate"],
        "four_week_forward_projection": result["four_week_forward_projection"],
        "trend_direction": trend_direction,
        "strategic_action_advisory_urdu": advisory_urdu,
        "data_source_note": "SYNTHETIC seed data — replace with real mandi price feed before production use.",
    }