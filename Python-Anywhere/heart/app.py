"""
heart_api/app.py  —  Heart Attack Risk Prediction API
Run: python app.py
Then open http://127.0.0.1:5000
"""

import os, json, traceback, joblib
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)
MAIN_MENU_URL = os.environ.get("MAIN_MENU_URL", "/")


@app.context_processor
def inject_navigation_urls():
    return {"main_menu_url": MAIN_MENU_URL}

# ── 1. Locate models/ ────────────────────────────────────────────────────────
def find_model_dir():
    base = Path(__file__).parent
    for candidate in [
        base / "models",
        base.parent / "models",
        base.parent.parent / "models",
        Path(os.environ.get("MODEL_DIR", "models")),
    ]:
        if candidate.exists():
            print(f"[OK ] models/ found at: {candidate.resolve()}")
            return candidate
    raise FileNotFoundError("Cannot find models/ folder. Run heart_attack_ml_implementation.py first.")

MODEL_DIR = find_model_dir()

# ── 2. Load artifacts ─────────────────────────────────────────────────────────
print("[...] Loading model artifacts ...")
best_model     = joblib.load(MODEL_DIR / "best_model.pkl")
scaler         = joblib.load(MODEL_DIR / "scaler.pkl")
label_encoders = joblib.load(MODEL_DIR / "label_encoders.pkl")

with open(MODEL_DIR / "results_summary.json") as f:
    model_info = json.load(f)

print(f"[OK ] Model type     : {type(best_model).__name__}")
print(f"[OK ] Label encoders : {list(label_encoders.keys())}")
print(f"[OK ] Scaler n_feat  : {scaler.n_features_in_}")

# ── 3. Feature names ──────────────────────────────────────────────────────────
if hasattr(scaler, "feature_names_in_"):
    FEATURE_NAMES = list(scaler.feature_names_in_)
    print(f"[OK ] Feature source : scaler.feature_names_in_")
else:
    csv_candidates = [
        Path(__file__).parent / "heart_attack_prediction_dataset.csv",
        Path(__file__).parent.parent / "heart_attack_prediction_dataset.csv",
        Path(__file__).parent.parent.parent / "heart_attack_prediction_dataset.csv",
    ]
    csv_path = next((p for p in csv_candidates if p.exists()), None)
    if csv_path is None:
        raise FileNotFoundError("heart_attack_prediction_dataset.csv not found.")
    import pandas as pd
    _df = pd.read_csv(csv_path, nrows=1)
    _df = _df.drop(columns=["Patient ID", "Blood Pressure", "Heart Attack Risk"], errors="ignore")
    FEATURE_NAMES = list(_df.columns) + ["BP_Systolic", "BP_Diastolic"]
    print(f"[OK ] Feature source : CSV header fallback")

print(f"[OK ] Feature count  : {len(FEATURE_NAMES)}")
print(f"[OK ] Features       : {FEATURE_NAMES}")

# ── 4. Categorical options + risk config ──────────────────────────────────────
CAT_COLS = {col: sorted(list(le.classes_)) for col, le in label_encoders.items()}
print(f"[OK ] Categorical    : {list(CAT_COLS.keys())}")

LABEL_MAP = {0: "No_Risk", 1: "Heart_Attack_Risk"}
RISK_COLORS = {
    "No_Risk":           "#4CAF50",
    "Heart_Attack_Risk": "#C62828",
}

# ── 5. Routes ─────────────────────────────────────────────────────────────────
@app.route("/health")
def health():
    return jsonify({
        "status":     "ok",
        "model":      type(best_model).__name__,
        "n_features": len(FEATURE_NAMES),
        "best_model": model_info.get("best_model"),
        "accuracy":   model_info.get("best_accuracy"),
    })


@app.route("/")
def index():
    return render_template("index.html", cat_cols=CAT_COLS)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"error": "Empty JSON body"}), 400

        print(f"\n[REQ] Incoming keys ({len(data)}): {list(data.keys())[:6]} ...")

        features = []
        errors   = []

        for col in FEATURE_NAMES:
            val = data.get(col)

            if val is None:
                errors.append(f"Missing feature: '{col}'")
                features.append(0.0)
                continue

            if col in CAT_COLS:
                val_str = str(val).strip()
                le      = label_encoders[col]
                if val_str not in le.classes_:
                    low_map = {c.lower(): c for c in le.classes_}
                    val_str = low_map.get(val_str.lower(), val_str)
                try:
                    val = int(le.transform([val_str])[0])
                except ValueError:
                    errors.append(
                        f"Invalid category for '{col}': '{val_str}' "
                        f"(valid: {list(le.classes_[:5])}...)"
                    )
                    val = 0

            try:
                features.append(float(val))
            except (TypeError, ValueError) as exc:
                errors.append(f"Non-numeric value for '{col}': {val} — {exc}")
                features.append(0.0)

        if errors:
            msg = " | ".join(errors)
            print(f"[ERR] {msg}")
            return jsonify({"error": msg}), 400

        X        = np.array([features])
        X_scaled = scaler.transform(X)
        print(f"[DBG] X shape={X.shape}, first 5 raw={X[0,:5].round(2)}")

        pred_idx   = int(best_model.predict(X_scaled)[0])
        pred_label = LABEL_MAP.get(pred_idx, str(pred_idx))
        print(f"[OK ] Prediction: {pred_label}")

        proba = {}
        if hasattr(best_model, "predict_proba"):
            proba_arr = best_model.predict_proba(X_scaled)[0]
            proba = {LABEL_MAP.get(i, str(i)): round(float(p), 4)
                     for i, p in enumerate(proba_arr)}

        return jsonify({
            "prediction":    pred_label,
            "color":         RISK_COLORS.get(pred_label, "#888"),
            "probabilities": proba,
            "model":         type(best_model).__name__,
            "accuracy":      round(model_info.get("best_accuracy", 0), 4),
        })

    except Exception:
        print("\n[FATAL] Unhandled exception in /predict:")
        traceback.print_exc()
        return jsonify({"error": "Internal server error — check the Flask console."}), 500


@app.route("/debug/payload", methods=["POST"])
def debug_payload():
    data = request.get_json(force=True) or {}
    return jsonify({
        "received_count":  len(data),
        "expected_count":  len(FEATURE_NAMES),
        "missing_keys":    [k for k in FEATURE_NAMES if k not in data],
        "unexpected_keys": [k for k in data if k not in FEATURE_NAMES],
        "cat_cols":        list(CAT_COLS.keys()),
        "cat_options":     CAT_COLS,
    })


@app.route("/features")
def feature_importance():
    if hasattr(best_model, "feature_importances_"):
        fi = sorted(zip(FEATURE_NAMES, best_model.feature_importances_), key=lambda x: -x[1])
        return jsonify({"top_20": [{"feature": k, "importance": round(float(v), 6)} for k, v in fi[:20]]})
    return jsonify({"message": "Not available for this model type"})


# ── 6. Run ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  CardioAI — Heart Attack Risk Prediction API")
    print("  Web UI  : http://127.0.0.1:5000")
    print("  Health  : http://127.0.0.1:5000/health")
    print("  Debug   : http://127.0.0.1:5000/debug/payload")
    print("=" * 55 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)
