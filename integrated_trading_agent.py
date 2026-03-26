import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split


load_dotenv()


def _retry_with_backoff(func, max_retries=5, initial_delay=60, max_delay=600, backoff_factor=2):
    """Retry a function with exponential backoff for rate limiting (429)."""
    delay = initial_delay
    for attempt in range(max_retries):
        try:
            return func()
        except Exception as e:
            error_str = str(e).lower()
            if "429" in error_str or "rate limit" in error_str or "too many" in error_str:
                if attempt < max_retries - 1:
                    jitter = random.uniform(0.8, 1.2)
                    wait_time = min(delay * jitter, max_delay)
                    print(f"Rate limited (429). Waiting {wait_time:.1f}s before retry {attempt + 1}/{max_retries}...")
                    time.sleep(wait_time)
                    delay *= backoff_factor
                else:
                    print("Max retries exceeded. Giving up.")
                    raise
            else:
                raise
    raise RuntimeError("Failed after all retries")


def get_db_engine() -> Engine:
    """
    Create a SQLAlchemy engine for the Postgres trading database using
    environment variables instead of hard‑coding secrets.
    """
    user = os.getenv("DB_USER", "metabase")
    password = os.getenv("DB_PASSWORD", "mysecretpassword")
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "5432")
    db_name = os.getenv("DB_NAME", "trading")

    conn_str = f"postgresql://{user}:{password}@{host}:{port}/{db_name}"
    return create_engine(conn_str)


def fetch_historical_stock_data(
    engine: Optional[Engine] = None,
    api_key: Optional[str] = None,
    start_date_override: Optional[str] = None,
    sleep_seconds: int = 30,
) -> int:
    """
    Fetch grouped daily stock aggregates from Polygon and append to the
    Postgres `stocks` table. Uses POLYGON_API_KEY from env if api_key not given.
    Returns the number of dates successfully written.
    """
    try:
        from polygon import RESTClient
    except ImportError:
        raise ImportError(
            "Polygon API client required for fetch. Install with: pip install polygon-api-client"
        ) from None

    key = api_key or os.getenv("POLYGON_API_KEY")
    if not key:
        raise ValueError("POLYGON_API_KEY not set in environment and api_key not passed")

    if engine is None:
        engine = get_db_engine()

    result = engine.connect().execute(text("SELECT MAX(timestamp) FROM stocks")).fetchone()
    last_date = result[0] if result else None
    if last_date is None:
        last_date = pd.Timestamp("2023-01-01")
    else:
        last_date = pd.to_datetime(last_date)
    start_date = last_date + pd.Timedelta(days=1)
    if start_date_override:
        start_date = pd.to_datetime(start_date_override)
    end_date = pd.Timestamp.now().normalize()
    if start_date > end_date:
        print("Database is already up to date; no new dates to fetch.")
        return 0

    client = RESTClient(key)
    written = 0
    for date in pd.date_range(start=start_date, end=end_date):
        date_str = date.strftime("%Y-%m-%d")
        try:

            def _get():
                return client.get_grouped_daily_aggs(date_str, adjusted="true")

            grouped = _retry_with_backoff(_get)
        except Exception as e:
            print(f"Error fetching {date_str}: {e}")
            continue
        df = pd.DataFrame(grouped)
        if df.empty:
            print(f"No data for {date_str}; skipping.")
            continue
        # Normalize Polygon API column names to our schema (ticker, timestamp, open, high, low, close, volume)
        rename = {"T": "ticker", "t": "timestamp", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        try:
            if "timestamp" in df.columns:
                ts = df["timestamp"]
                if ts.dtype == "int64" or str(ts.dtype).startswith("int"):
                    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
                else:
                    df["timestamp"] = pd.to_datetime(df["timestamp"])
            df.to_sql("stocks", engine, if_exists="append", index=False)
            written += 1
            print(f"Wrote {date_str} ({len(df)} rows).")
        except Exception as e:
            print(f"Error writing {date_str}: {e}")
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)
    return written


def get_max_date(engine: Engine) -> Optional[pd.Timestamp]:
    """Return the latest timestamp (date) present in the stocks table, or None if empty."""
    result = engine.connect().execute(text("SELECT MAX(timestamp) FROM stocks")).fetchone()
    val = result[0] if result else None
    return pd.to_datetime(val) if val is not None else None


def load_price_history(
    engine: Engine,
    symbol: Optional[str] = None,
    min_date: Optional[str] = None,
    max_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load historical daily stock data from the Postgres `stocks` table.

    Assumes the table contains at least:
    - `timestamp` (datetime)
    - `ticker` or `symbol`
    - `open`, `high`, `low`, `close`, `volume`
    """
    conditions = []
    params = {}

    if symbol:
        conditions.append("ticker = :symbol")
        params["symbol"] = symbol
    if min_date:
        conditions.append("timestamp >= :min_date")
        params["min_date"] = min_date
    if max_date:
        conditions.append("timestamp <= :max_date")
        params["max_date"] = max_date

    where_clause = ""
    if conditions:
        where_clause = "WHERE " + " AND ".join(conditions)

    query = text(
        f"""
        SELECT
            timestamp,
            ticker,
            open,
            high,
            low,
            close,
            volume
        FROM stocks
        {where_clause}
        ORDER BY ticker, timestamp
        """
    )

    df = pd.read_sql(query, engine, params=params)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def create_target_and_features(
    df: pd.DataFrame,
    horizon_days: int = 5,
    target_threshold: float = 0.04,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Create a supervised learning dataset that predicts whether the stock
    gains at least `target_threshold` in `horizon_days` business days.
    """
    df = df.sort_values(["ticker", "timestamp"]).copy()
    df["future_close"] = df.groupby("ticker")["close"].shift(-horizon_days)
    df["target"] = (
        (df["future_close"] - df["close"]) / df["close"]
    ) >= target_threshold
    df = _add_feature_columns(df)
    df_supervised = df.dropna(subset=["future_close"]).copy()

    X = df_supervised[FEATURE_COLS].fillna(0.0)
    # Replace inf/-inf (e.g. from pct_change when denominator is 0) so sklearn accepts input
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    # Clip extreme values to avoid float32 overflow in tree builders
    X = X.clip(lower=-1e10, upper=1e10)
    y = df_supervised["target"].astype(int)

    meta = df_supervised[["ticker", "timestamp", "future_close"]].copy()
    return X, y, meta


FEATURE_COLS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "return_1d",
    "volatility_5d",
    "volume_change_1d",
    "ma_5",
    "ma_10",
]


def _add_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add feature columns (no target/future_close). Used for prediction on latest date."""
    df = df.sort_values(["ticker", "timestamp"]).copy()
    df["return_1d"] = df.groupby("ticker")["close"].pct_change()
    df["volatility_5d"] = (
        df.groupby("ticker")["return_1d"]
        .rolling(window=5, min_periods=3)
        .std()
        .reset_index(level=0, drop=True)
    )
    df["volume_change_1d"] = df.groupby("ticker")["volume"].pct_change()
    df["ma_5"] = (
        df.groupby("ticker")["close"]
        .rolling(window=5, min_periods=3)
        .mean()
        .reset_index(level=0, drop=True)
    )
    df["ma_10"] = (
        df.groupby("ticker")["close"]
        .rolling(window=10, min_periods=5)
        .mean()
        .reset_index(level=0, drop=True)
    )
    return df


def create_features_only(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute the same features as training but without target/future_close.
    Returns (X, meta) for all rows so we can predict on the last business day.
    """
    df = _add_feature_columns(df)
    X = df[FEATURE_COLS].fillna(0.0)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X = X.clip(lower=-1e10, upper=1e10)
    meta = df[["ticker", "timestamp"]].copy()
    return X, meta


@dataclass
class TradingModel:
    model: RandomForestClassifier
    feature_cols: list

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(features[self.feature_cols])[:, 1]


def train_trading_model(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[TradingModel, dict]:
    """
    Train a simple RandomForest classifier to predict whether a stock
    will gain >= 4% in the next 5 business days.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        random_state=random_state,
        class_weight="balanced",
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    metrics = {
        "classification_report": classification_report(
            y_test, y_pred, output_dict=True
        ),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    trading_model = TradingModel(
        model=clf,
        feature_cols=list(X.columns),
    )

    return trading_model, metrics


def save_trading_model(model: "TradingModel", path: str, trained_date: str) -> None:
    """
    Persist a TradingModel and its training date to disk with joblib.
    trained_date: YYYY-MM-DD string (latest date of data used for training).
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model, "trained_date": trained_date}
    joblib.dump(payload, path)


def load_trading_model(path: str) -> Optional[Tuple["TradingModel", Optional[str]]]:
    """
    Load a TradingModel and its training date from disk.
    Returns (model, trained_date_str) or (model, None) for legacy format, or None if missing.
    """
    if not os.path.isfile(path):
        return None
    obj = joblib.load(path)
    if isinstance(obj, dict) and "model" in obj and "trained_date" in obj:
        return (obj["model"], obj["trained_date"])
    # Legacy: single model object without date
    if hasattr(obj, "predict_proba") and hasattr(obj, "feature_cols"):
        return (obj, None)
    return None


@dataclass
class TradingDecision:
    symbol: str
    as_of: pd.Timestamp
    should_trade: bool
    probability_gain_4pct: float
    decision_threshold: float
    rationale: str


class TradingAgent:
    """
    Simple agent that uses the trained model to make a decision about
    whether we should trade a given stock as of the most recent data.
    """

    def __init__(
        self,
        engine: Engine,
        model: TradingModel,
        decision_threshold: float = 0.6,
    ) -> None:
        self.engine = engine
        self.model = model
        self.decision_threshold = decision_threshold

    def _latest_features_for_symbol(
        self,
        symbol: str,
    ) -> Optional[Tuple[pd.DataFrame, pd.Timestamp]]:
        """
        Compute the latest feature row for a given symbol using the same
        feature engineering logic as training.
        """
        raw = load_price_history(self.engine, symbol=symbol)
        if raw.empty:
            return None

        X, _, meta = create_target_and_features(raw)
        if X.empty:
            return None

        latest_idx = meta["timestamp"].idxmax()
        latest_ts = meta.loc[latest_idx, "timestamp"]

        latest_features = X.loc[[latest_idx]].copy()
        return latest_features, latest_ts

    def decide(self, symbol: str) -> Optional[TradingDecision]:
        """
        Decide whether to trade the given symbol based on the model's
        predicted probability of a >= 4% gain in 5 business days.
        """
        latest = self._latest_features_for_symbol(symbol)
        if latest is None:
            return None

        latest_features, as_of_ts = latest
        proba = float(self.model.predict_proba(latest_features)[0])
        should_trade = proba >= self.decision_threshold

        rationale = (
            "Predicted probability of >=4% gain in 5 business days "
            f"is {proba:.2f}, compared to decision threshold "
            f"{self.decision_threshold:.2f}."
        )

        return TradingDecision(
            symbol=symbol,
            as_of=as_of_ts,
            should_trade=should_trade,
            probability_gain_4pct=proba,
            decision_threshold=self.decision_threshold,
            rationale=rationale,
        )


def _last_business_day_on_or_before(date_ts: pd.Timestamp) -> pd.Timestamp:
    """Return the last business day on or before the given date (normalized)."""
    end = pd.Timestamp(date_ts.normalize().date())
    bd = pd.bdate_range(end=end, periods=1)
    if len(bd) > 0:
        return bd[0]
    # Fallback: step back by calendar days until we hit a weekday (Mon=0 .. Fri=4)
    for d in range(8):
        candidate = end - pd.Timedelta(days=d)
        if candidate.weekday() < 5:
            return candidate
    return end


def get_top_predictions_as_of(
    engine: Engine,
    model: TradingModel,
    as_of_date: str,
    n: int = 20,
    decision_threshold: float = 0.6,
    min_date: str = "2023-01-01",
) -> list[dict]:
    """
    (1) Last business day on or before the selected date is computed.
    (2) Price dataframe is cut at that date (max_date = last business day).
    (3) For each stock, take its latest row in that dataframe; run predictions.
    (4) Keep only stocks whose max(date) is within 7 days of the selected date; return top N.
    """
    as_of_ts = pd.to_datetime(as_of_date).normalize()
    last_bd = _last_business_day_on_or_before(as_of_ts)
    last_bd_str = last_bd.strftime("%Y-%m-%d")

    # (2) Cut dataframe at last business day
    prices = load_price_history(engine, min_date=min_date, max_date=last_bd_str)
    if prices.empty:
        return []

    X, meta = create_features_only(prices)
    if X.empty or meta.empty:
        return []

    # (3) Per ticker, take the row with max(timestamp) — each stock's latest row in the cut-off df
    latest_idx = meta.groupby("ticker")["timestamp"].idxmax()
    latest_meta = meta.loc[latest_idx].copy()
    X_latest = X.loc[latest_meta.index]

    # (4) Keep only stocks where max(date) is within 7 days of the selected date
    # i.e. ticker's latest date >= selected_date - 7 days (compare as dates only)
    cutoff_date = (as_of_ts - pd.Timedelta(days=7)).date()
    latest_meta["_dateval"] = pd.to_datetime(latest_meta["timestamp"]).dt.date
    within_window = latest_meta["_dateval"] >= cutoff_date
    latest_meta = latest_meta.loc[within_window].drop(columns=["_dateval"], errors="ignore")
    X_latest = X_latest.loc[latest_meta.index]
    if latest_meta.empty:
        return []

    proba = model.predict_proba(X_latest)
    latest_meta = latest_meta.copy()
    latest_meta["probability"] = proba
    latest_meta["should_trade"] = proba >= decision_threshold
    latest_meta = latest_meta.sort_values("probability", ascending=False).head(n)

    return [
        {
            "symbol": row["ticker"],
            "as_of_date": row["timestamp"].strftime("%Y-%m-%d"),
            "probability": round(float(row["probability"]), 4),
            "should_trade": bool(row["should_trade"]),
        }
        for _, row in latest_meta.iterrows()
    ]


def main():
    """
    Example end‑to‑end flow:
    - Load historical data from Postgres
    - Engineer features and targets
    - Train model and report evaluation metrics
    - Instantiate agent and request a decision for a sample symbol
    """
    print("Connecting to trading database...")
    engine = get_db_engine()
    print("Connected.")

    # Load a manageable recent window to keep training practical
    print("Loading historical prices from Postgres (from 2023-01-01)...")
    prices = load_price_history(engine, min_date="2023-01-01")
    if prices.empty:
        print("No price data found in `stocks` table.")
        return
    print(
        f"Loaded {len(prices):,} rows "
        f"for {prices['ticker'].nunique():,} tickers "
        f"from {prices['timestamp'].min().date()} "
        f"to {prices['timestamp'].max().date()}."
    )

    print("Building supervised dataset (features + 4%/5-day target)...")
    X, y, _ = create_target_and_features(prices)
    if X.empty:
        print("Not enough data to create supervised dataset.")
        return
    print(f"Supervised dataset ready: X shape = {X.shape}, positives = {y.sum():,}.")

    print("Training RandomForest model (this can take a moment)...")
    model, metrics = train_trading_model(X, y)
    print("Training complete.")
    print("Model ROC‑AUC:", metrics["roc_auc"])

    # Example: ask the agent for a decision on a single symbol
    sample_symbol = prices["ticker"].iloc[0]
    print(f"Running trading agent decision for sample symbol: {sample_symbol}...")
    agent = TradingAgent(engine=engine, model=model, decision_threshold=0.6)
    decision = agent.decide(sample_symbol)

    if decision is None:
        print(f"No decision could be made for symbol {sample_symbol}.")
    else:
        print(
            f"Decision for {decision.symbol} as of {decision.as_of.date()}: "
            f"{'TRADE' if decision.should_trade else 'DO NOT TRADE'} "
            f"(p(gain>=4%)={decision.probability_gain_4pct:.2f})"
        )
        print("Rationale:", decision.rationale)


if __name__ == "__main__":
    main()

