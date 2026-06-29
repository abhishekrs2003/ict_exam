import pickle
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.pkl"
MODEL_PATH = MODEL_DIR / "gbr_model.pkl"
META_PATH = MODEL_DIR / "preproc_meta.pkl"  # optional

# --- Helpers ---
def load_pickle(path: Path, name: str):
    if not path.exists():
        print(f"Warning: {name} not found at {path}", file=sys.stderr)
        return None
    try:
        with path.open("rb") as f:
            return pickle.load(f)
    except Exception as e:
        print(f"Error loading {name} from {path}: {e}", file=sys.stderr)
        traceback.print_exc()
        return None

# --- Load model artifacts ---
preprocessor = load_pickle(PREPROCESSOR_PATH, "preprocessor")
model = load_pickle(MODEL_PATH, "model")
meta = load_pickle(META_PATH, "meta") or {}
categorical_cols = meta.get("categorical_cols", []) if meta else []
numeric_cols = meta.get("numeric_cols", []) if meta else []

# --- Voting CSV detection & aggregation (optional) ---
def find_voting_csv():
    candidates = [
        BASE_DIR / "Voting Final.csv",
        BASE_DIR / "voting_final.csv",
        BASE_DIR / "data" / "Voting Final.csv",
        BASE_DIR / "data" / "voting_final.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    for p in BASE_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() == ".csv" and p.name.lower() == "voting final.csv":
            return p
    return None

VOTING_CSV = find_voting_csv()
vdf = None
agg = None
donor_col = recipient_col = points_col = None
available_countries = []

if VOTING_CSV:
    try:
        vdf = pd.read_csv(VOTING_CSV)
        cols = vdf.columns.tolist()
        def pick(keywords):
            for c in cols:
                cl = c.lower()
                for k in keywords:
                    if k in cl:
                        return c
            return None
        donor_col = pick(["from", "voter", "voting", "sender", "origin"])
        recipient_col = pick(["to", "recipient", "receiving", "receiver", "country", "target"])
        points_col = pick(["point", "score", "vote", "pts", "points"])
        if donor_col and recipient_col and points_col:
            vdf[points_col] = pd.to_numeric(vdf[points_col], errors="coerce").fillna(0)
            agg = vdf.groupby([donor_col, recipient_col])[points_col].sum().reset_index(name="total_points")
            available_countries = sorted(agg[recipient_col].unique().tolist())
        else:
            print("Warning: Could not auto-detect donor/recipient/points columns in Voting CSV.", file=sys.stderr)
            print("Found columns:", cols, file=sys.stderr)
            vdf = None
    except Exception as e:
        print(f"Error reading voting CSV {VOTING_CSV}: {e}", file=sys.stderr)
        traceback.print_exc()
        vdf = None
else:
    print("Voting CSV not found in project tree. Top-donor feature will be disabled.", file=sys.stderr)

# --- Input column helper ---
def _ensure_input_columns(df: pd.DataFrame) -> pd.DataFrame:
    if categorical_cols or numeric_cols:
        for c in categorical_cols + numeric_cols:
            if c not in df.columns:
                df[c] = pd.NA
        df = df[categorical_cols + numeric_cols]
    return df

# --- Routes ---
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/predict", methods=["POST"])
def predict():
    # Ensure model & preprocessor loaded
    if preprocessor is None or model is None:
        return jsonify({"error": "Model or preprocessor not loaded. Check server logs."}), 500

    try:
        payload = request.get_json(force=True)
    except Exception as e:
        return jsonify({"error": "Invalid JSON payload", "details": str(e)}), 400

    # Normalize payload to DataFrame
    if isinstance(payload, dict):
        df = pd.DataFrame([payload])
    elif isinstance(payload, list):
        df = pd.DataFrame(payload)
    else:
        return jsonify({"error": "Input must be a JSON object or an array of objects"}), 400

    # Ensure expected columns if meta provided
    df = _ensure_input_columns(df)

    # Convert numeric columns where applicable
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Transform & predict
    try:
        X_trans = preprocessor.transform(df)
    except Exception as e:
        return jsonify({"error": "Preprocessing failed", "details": str(e)}), 400

    try:
        preds = model.predict(X_trans)
    except Exception as e:
        return jsonify({"error": "Model prediction failed", "details": str(e)}), 500

    preds_list = [float(np.round(float(p), 2)) for p in np.ravel(preds)]
    return jsonify({"predictions": preds_list})

@app.route("/top-donor", methods=["GET"])
def top_donor_page():
    # Render page with dropdown (countries list may be empty if CSV missing)
    return render_template("top_donor.html", countries=available_countries)

@app.route("/api/top-donor", methods=["GET"])
def api_top_donor():
    if vdf is None or agg is None:
        return jsonify({"error": "Voting data not available. Place 'Voting Final.csv' in the project and restart."}), 404

    recipient = request.args.get("recipient")
    if not recipient:
        return jsonify({"error": "recipient query param required, e.g. /api/top-donor?recipient=Spain"}), 400

    subset = agg[agg[recipient_col] == recipient]
    if subset.empty:
        return jsonify({"error": f"No voting records found for recipient '{recipient}'"}), 404

    top = subset.sort_values("total_points", ascending=False).iloc[0]
    donor = top[donor_col]
    points = float(top["total_points"])
    ranking = subset.sort_values("total_points", ascending=False)[[donor_col, "total_points"]].to_dict(orient="records")

    return jsonify({
        "recipient": recipient,
        "top_donor": donor,
        "points": round(points, 2),
        "ranking": ranking
    })

# --- Run ---
if __name__ == "__main__":
    print("Starting Flask app")
    print("Project base dir:", BASE_DIR)
    print("Model dir:", MODEL_DIR, "Exists:", MODEL_DIR.exists())
    print("Preprocessor loaded:", preprocessor is not None)
    print("Model loaded:", model is not None)
    print("Meta loaded:", bool(meta))
    print("Voting CSV:", str(VOTING_CSV) if VOTING_CSV else "Not found")
    if VOTING_CSV and vdf is not None:
        print("Detected columns:", {"donor_col": donor_col, "recipient_col": recipient_col, "points_col": points_col})
        print("Available recipient countries (first 20):", available_countries[:20])
    import pprint
    pprint.pprint([(rule.rule, sorted(list(rule.methods))) for rule in app.url_map.iter_rules()])
    app.run(host="0.0.0.0", port=5000, debug=True)