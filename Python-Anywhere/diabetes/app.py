"""
diabetes_api/app.py  —  DIABETES RISK PREDICTION API
Run: python app.py
Then open http://127.0.0.1:5000 and submit the form.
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
    raise FileNotFoundError("Cannot find models/ folder next to app.py")

MODEL_DIR = find_model_dir()

# ── 2. Load artifacts & print diagnostics ────────────────────────────────────
print("[...] Loading model artifacts ...")

best_model     = joblib.load(MODEL_DIR / "best_model.pkl")
scaler         = joblib.load(MODEL_DIR / "scaler.pkl")

with open(MODEL_DIR / "results_summary.json") as f:
    model_info = json.load(f)

print(f"[OK ] Model type     : {type(best_model).__name__}")
print(f"[OK ] Target classes : {model_info['target_classes']}")
print(f"[OK ] Scaler n_feat  : {scaler.n_features_in_}")

# ── 3. Feature names ─────────────────────────────────────────────────────────
FEATURE_NAMES = model_info["feature_names"]
print(f"[OK ] Feature names  : {FEATURE_NAMES}")


# ── 4. Risk classification ───────────────────────────────────────────────────
def classify_risk(prob_diabetic):
    """Map probability to risk category."""
    if prob_diabetic < 0.25:
        return "Low_Risk", "🟢"
    elif prob_diabetic < 0.50:
        return "Moderate_Risk", "🟡"
    elif prob_diabetic < 0.75:
        return "High_Risk", "🟠"
    else:
        return "Severe_Risk", "🔴"


# ── 5. Routes ────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    """Return basic service health and model metadata."""
    return jsonify({
        "status": "ok",
        "model": type(best_model).__name__,
        "n_features": len(FEATURE_NAMES),
        "best_model": model_info.get("best_model"),
        "accuracy": model_info.get("test_accuracy"),
    }), 200


@app.route("/", methods=["GET"])
def index():
    """Serve the main HTML page."""
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    POST endpoint for predictions.
    
    Expected JSON body:
    {
        "Pregnancies": <int>,
        "Glucose": <float>,
        "BloodPressure": <float>,
        "SkinThickness": <float>,
        "Insulin": <float>,
        "BMI": <float>,
        "DiabetesPedigreeFunction": <float>,
        "Age": <int>
    }
    """
    try:
        data = request.get_json()
        
        # Validate presence of all features
        missing = [f for f in FEATURE_NAMES if f not in data]
        if missing:
            return jsonify({
                "error": f"Missing features: {', '.join(missing)}"
            }), 400
        
        # Extract features in the correct order
        features = np.array([[data[f] for f in FEATURE_NAMES]], dtype=float)
        
        # Scale
        features_scaled = scaler.transform(features)
        
        # Predict
        y_pred = best_model.predict(features_scaled)[0]
        y_pred_proba = best_model.predict_proba(features_scaled)[0]
        
        prob_non_diabetic = float(y_pred_proba[0])
        prob_diabetic = float(y_pred_proba[1])
        
        risk_category, risk_icon = classify_risk(prob_diabetic)
        
        return jsonify({
            "prediction": int(y_pred),
            "risk_category": risk_category,
            "risk_icon": risk_icon,
            "probability_non_diabetic": prob_non_diabetic,
            "probability_diabetic": prob_diabetic,
            "model_info": {
                "name": model_info["best_model"],
                "accuracy": model_info["test_accuracy"],
                "f1_score": model_info["test_f1"],
            }
        }), 200
    
    except Exception as e:
        print(f"[ERROR] {traceback.format_exc()}")
        return jsonify({
            "error": str(e)
        }), 500


@app.route("/api/model-info", methods=["GET"])
def get_model_info():
    """Return model metadata."""
    return jsonify(model_info), 200


if __name__ == "__main__":
    print("\n" + "=" * 72)
    print("  DiabetesAI — Diabetes Risk Prediction System")
    print("=" * 72)
    print(f"\n  🌐 Starting Flask app on http://127.0.0.1:5000")
    print(f"  📊 Model: {model_info['best_model']}")
    print(f"  ✅ Accuracy: {model_info['test_accuracy']:.1%}")
    print("\n" + "=" * 72 + "\n")
    
    app.run(debug=True, host="127.0.0.1", port=5000)
