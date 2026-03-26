"""
Flask web app for the trading decision support system.
Exposes: max date, import data, build model, top N predictions, tickers, OHLC prices for chart.
Model is persisted to disk and loaded on startup.
"""
import os
from datetime import date

from flask import Flask, jsonify, request, send_from_directory
from sqlalchemy import text

from integrated_trading_agent import (
    create_target_and_features,
    fetch_historical_stock_data,
    get_db_engine,
    get_max_date,
    get_top_predictions_as_of,
    load_trading_model,
    load_price_history,
    save_trading_model,
    train_trading_model,
)

app = Flask(__name__, static_folder="static")

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "trading_model.joblib")

# Load saved model on startup if present (model, trained_date)
_loaded = load_trading_model(MODEL_PATH)
_trained_model = _loaded[0] if _loaded else None
_trained_date = _loaded[1] if _loaded else None
_train_metrics = None


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/max-date", methods=["GET"])
def api_max_date():
    """Return the latest date we have data for in the stocks table."""
    try:
        engine = get_db_engine()
        max_ts = get_max_date(engine)
        if max_ts is None:
            return jsonify({"max_date": None, "message": "No data in database."}), 200
        return jsonify({"max_date": max_ts.strftime("%Y-%m-%d")}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/import-data", methods=["POST"])
def api_import_data():
    """Trigger import of latest market data from Polygon into Postgres."""
    try:
        engine = get_db_engine()
        n = fetch_historical_stock_data(engine, sleep_seconds=30)
        return jsonify({"dates_written": n, "message": f"Wrote {n} date(s)."}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/build-model", methods=["POST"])
def api_build_model():
    """Train the classifier; optionally as of a date (exclude data beyond that date). Save model + trained_date."""
    global _trained_model, _trained_date, _train_metrics
    try:
        engine = get_db_engine()
        payload = request.get_json(silent=True) or {}
        train_as_of = payload.get("train_as_of")  # YYYY-MM-DD or None
        prices = load_price_history(
            engine,
            min_date="2023-01-01",
            max_date=train_as_of if train_as_of else None,
        )
        if prices.empty:
            return jsonify({"error": "No price data for that range. Import data or choose a different date."}), 400
        X, y, _ = create_target_and_features(prices)
        if X.empty:
            return jsonify({"error": "Not enough data to build supervised dataset."}), 400
        _trained_model, _train_metrics = train_trading_model(X, y)
        # Trained date = latest date of data used (for prediction date check)
        if train_as_of:
            trained_date = train_as_of
        else:
            trained_date = prices["timestamp"].max().strftime("%Y-%m-%d")
        _trained_date = trained_date
        save_trading_model(_trained_model, MODEL_PATH, trained_date)
        return jsonify({
            "message": "Model trained and saved.",
            "roc_auc": round(_train_metrics["roc_auc"], 4),
            "trained_date": trained_date,
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/model-info", methods=["GET"])
def api_model_info():
    """Return the current model's trained date, if any."""
    global _trained_model, _trained_date
    if _trained_model is None:
        return jsonify({"loaded": False, "trained_date": None}), 200
    return jsonify({
        "loaded": True,
        "trained_date": _trained_date,
    }), 200


@app.route("/api/top-stocks", methods=["GET"])
def api_top_stocks():
    """Return top N stocks by predicted probability as of a given date."""
    global _trained_model, _trained_date
    if _trained_model is None:
        return jsonify({"error": "No model trained. Build model first."}), 400
    as_of = request.args.get("as_of")
    if not as_of:
        as_of = date.today().isoformat()
    # Cannot use a model trained on data after the prediction date
    if _trained_date and _trained_date > as_of:
        return jsonify({
            "error": (
                f"The saved model was trained on {_trained_date}, which is after the prediction date {as_of}. "
                "Train a model as of that date or earlier (use 'Train as of date' when building the model)."
            ),
            "trained_date": _trained_date,
            "prediction_date": as_of,
        }), 400
    if _trained_date is None:
        return jsonify({
            "error": "The saved model has no training date (legacy format). Please rebuild the model to enable date checks.",
        }), 400
    try:
        n = int(request.args.get("n", 20))
        n = min(max(n, 1), 200)
    except (TypeError, ValueError):
        n = 20
    try:
        engine = get_db_engine()
        rows = get_top_predictions_as_of(
            engine, _trained_model, as_of_date=as_of, n=n, decision_threshold=0.6
        )
        return jsonify({"as_of": as_of, "n": n, "stocks": rows}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/tickers", methods=["GET"])
def api_tickers():
    """Return sorted list of distinct tickers from the stocks table."""
    try:
        engine = get_db_engine()
        result = engine.connect().execute(
            text("SELECT DISTINCT ticker FROM stocks ORDER BY ticker")
        ).fetchall()
        tickers = [row[0] for row in result]
        return jsonify({"tickers": tickers}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/prices", methods=["GET"])
def api_prices():
    """Return OHLCV time series for a given ticker (for candlestick chart)."""
    ticker = request.args.get("ticker")
    if not ticker:
        return jsonify({"error": "Missing ticker parameter."}), 400
    try:
        engine = get_db_engine()
        df = load_price_history(engine, symbol=ticker)
        if df.empty:
            return jsonify({"ticker": ticker, "prices": []}), 200
        df = df.sort_values("timestamp")
        prices = [
            {
                "date": row["timestamp"].strftime("%Y-%m-%d"),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": int(row["volume"]),
            }
            for _, row in df.iterrows()
        ]
        return jsonify({"ticker": ticker, "prices": prices}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
