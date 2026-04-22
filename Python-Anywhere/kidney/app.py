"""
kidney_api/app.py  —  DEBUG VERSION
Run: python app.py
Then open http://127.0.0.1:5000 and submit the form.
The real error will print here in the console.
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
label_encoders = joblib.load(MODEL_DIR / "label_encoders.pkl")
target_encoder = joblib.load(MODEL_DIR / "target_encoder.pkl")

with open(MODEL_DIR / "results_summary.json") as f:
    model_info = json.load(f)

print(f"[OK ] Model type     : {type(best_model).__name__}")
print(f"[OK ] Target classes : {list(target_encoder.classes_)}")
print(f"[OK ] Label encoders : {list(label_encoders.keys())}")
print(f"[OK ] Scaler n_feat  : {scaler.n_features_in_}")

# ── 3. Feature names (robust for all sklearn versions) ───────────────────────
if hasattr(scaler, "feature_names_in_"):
    FEATURE_NAMES = list(scaler.feature_names_in_)
    print(f"[OK ] Feature source : scaler.feature_names_in_")
else:
    # Fallback: read column order from the CSV header
    csv_candidates = [
        Path(__file__).parent / "kidney_disease_dataset.csv",
        Path(__file__).parent.parent / "kidney_disease_dataset.csv",
        Path(__file__).parent.parent.parent / "kidney_disease_dataset.csv",
    ]
    csv_path = next((p for p in csv_candidates if p.exists()), None)
    if csv_path is None:
        raise FileNotFoundError(
            "kidney_disease_dataset.csv not found. "
            "Place it in the same folder as app.py or one level up."
        )
    import pandas as pd
    _df = pd.read_csv(csv_path, nrows=1)
    FEATURE_NAMES = [c for c in _df.columns if c != "Target"]
    print(f"[OK ] Feature source : CSV header at {csv_path}")

print(f"[OK ] Feature count  : {len(FEATURE_NAMES)}")
print(f"[OK ] First 5        : {FEATURE_NAMES[:5]}")

# ── 4. Categorical column map ─────────────────────────────────────────────────
CAT_COLS = {col: list(le.classes_) for col, le in label_encoders.items()}
print(f"[OK ] Categorical    : {list(CAT_COLS.keys())}")

RISK_COLORS = {
    "No_Disease":     "#4CAF50",
    "Low_Risk":       "#8BC34A",
    "Moderate_Risk":  "#FFC107",
    "High_Risk":      "#FF5722",
    "Severe_Disease": "#B71C1C",
}

# ── 5. Web UI ────────────────────────────────────────────────────────────────
INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Kidney Disease Risk Predictor</title>
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
  <style>
    body{background:#f0f4f8}
    .header{background:linear-gradient(135deg,#1565C0,#0D47A1);color:#fff;padding:1.5rem 0}
    .card{border:none;border-radius:12px;box-shadow:0 2px 12px rgba(0,0,0,.08)}
    .prob-bar{height:16px;border-radius:8px;transition:width .4s;min-width:3px}
    label{font-size:.8rem;font-weight:600}
  </style>
</head>
<body>
<div class="header text-center mb-4">
  <h3 class="fw-bold mb-1">Kidney Disease Risk Predictor</h3>
  <small class="opacity-75">Health Informatics — Universitas Gunadarma</small>
</div>
<div class="container">
<div class="row justify-content-center">
<div class="col-xl-10">

  <div class="card p-4 mb-4">
    <h5 class="text-primary mb-3">Patient Clinical Parameters</h5>
    <div id="errBox" class="alert alert-danger d-none"></div>
    <form id="frm">
      <div class="row g-2" id="inputs"></div>
      <button class="btn btn-primary w-100 mt-3 py-2 fw-bold" type="submit">
        Predict Kidney Disease Risk
      </button>
    </form>
  </div>

  <div id="resCard" class="d-none card p-4 mb-4">
    <h5 class="text-primary mb-3">Prediction Result</h5>
    <div class="text-center mb-3">
      <span id="resBadge" class="fs-5 fw-bold text-white px-4 py-2 rounded-pill"></span>
    </div>
    <h6 class="text-muted">Class Probability Distribution</h6>
    <div id="probBars"></div>
  </div>

</div></div></div>

<script>
const FEATURES = {{ features | tojson }};

const cont = document.getElementById("inputs");
FEATURES.forEach(f => {
  let inp = "";
  if (f.type === "cat") {
    inp = `<select class="form-select form-select-sm" name="${f.name}" required>` +
          f.opts.map(o => `<option value="${o}">${o}</option>`).join("") +
          `</select>`;
  } else {
    inp = `<input type="number" step="any" class="form-control form-control-sm"
                  name="${f.name}" value="${f.def}" required>`;
  }
  cont.innerHTML += `<div class="col-md-4 col-sm-6">
    <label class="form-label text-truncate d-block" title="${f.name}">${f.name}</label>
    ${inp}</div>`;
});

document.getElementById("frm").addEventListener("submit", async e => {
  e.preventDefault();
  document.getElementById("errBox").classList.add("d-none");
  document.getElementById("resCard").classList.add("d-none");

  const payload = {};
  new FormData(e.target).forEach((v, k) => {
    const n = parseFloat(v);
    payload[k] = isNaN(n) ? v : n;
  });

  try {
    const r = await fetch("/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload)
    });
    const d = await r.json();
    if (!r.ok || d.error) {
      document.getElementById("errBox").textContent = d.error || "Server error";
      document.getElementById("errBox").classList.remove("d-none");
      return;
    }
    document.getElementById("resCard").classList.remove("d-none");
    const b = document.getElementById("resBadge");
    b.textContent = (d.prediction || "").replace(/_/g, " ");
    b.style.backgroundColor = d.color || "#888";

    const bars = document.getElementById("probBars");
    bars.innerHTML = "";
    Object.entries(d.probabilities || {}).forEach(([cls, prob]) => {
      const pct = Math.round(prob * 100);
      bars.innerHTML += `<div class="mb-2">
        <div class="d-flex justify-content-between small">
          <span>${cls.replace(/_/g, " ")}</span><span>${pct}%</span></div>
        <div class="bg-light rounded">
          <div class="prob-bar bg-primary" style="width:${pct}%"></div>
        </div></div>`;
    });
  } catch (err) {
    document.getElementById("errBox").textContent = "Request failed: " + err.message;
    document.getElementById("errBox").classList.remove("d-none");
  }
});
</script>
</body></html>
"""

# ── 6. Feature metadata for UI ───────────────────────────────────────────────
DEFAULTS = {
    "Age of the patient": 50,
    "Blood pressure (mm/Hg)": 80,
    "Specific gravity of urine": 1.020,
    "Albumin in urine": 0,
    "Sugar in urine": 0,
    "Random blood glucose level (mg/dl)": 121,
    "Blood urea (mg/dl)": 36,
    "Serum creatinine (mg/dl)": 1.2,
    "Sodium level (mEq/L)": 137,
    "Potassium level (mEq/L)": 4.5,
    "Hemoglobin level (gms)": 13.5,
    "Packed cell volume (%)": 40,
    "White blood cell count (cells/cumm)": 8000,
    "Red blood cell count (millions/cumm)": 4.5,
    "Estimated Glomerular Filtration Rate (eGFR)": 75,
    "Urine protein-to-creatinine ratio": 0.15,
    "Urine output (ml/day)": 1500,
    "Serum albumin level": 4.0,
    "Cholesterol level": 180,
    "Parathyroid hormone (PTH) level": 30,
    "Serum calcium level": 9.5,
    "Serum phosphate level": 3.5,
    "Body Mass Index (BMI)": 23.0,
    "Duration of diabetes mellitus (years)": 0,
    "Duration of hypertension (years)": 0,
    "Cystatin C level": 0.9,
    "C-reactive protein (CRP) level": 2.0,
    "Interleukin-6 (IL-6) level": 5.0,
}

def build_feature_meta():
    meta = []
    for name in FEATURE_NAMES:
        if name in CAT_COLS:
            meta.append({"name": name, "type": "cat", "opts": CAT_COLS[name]})
        else:
            meta.append({"name": name, "type": "num", "def": DEFAULTS.get(name, 0)})
    return meta

FEATURE_META = build_feature_meta()

# ── 7. Routes ────────────────────────────────────────────────────────────────
@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "model": type(best_model).__name__,
        "n_features": len(FEATURE_NAMES),
        "classes": list(target_encoder.classes_),
    })


@app.route("/", strict_slashes=False)
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"error": "Empty JSON body"}), 400

        print(f"\n[REQ] Incoming keys ({len(data)}): {list(data.keys())[:5]} ...")

        features = []
        errors   = []

        for col in FEATURE_NAMES:
            val = data.get(col)

            # missing key
            if val is None:
                errors.append(f"Missing feature: '{col}'")
                features.append(0.0)
                continue

            # categorical → label encode
            if col in CAT_COLS:
                val_str = str(val).strip()
                le      = label_encoders[col]
                # case-insensitive fallback
                if val_str not in le.classes_:
                    low_map = {c.lower(): c for c in le.classes_}
                    val_str = low_map.get(val_str.lower(), val_str)
                try:
                    val = int(le.transform([val_str])[0])
                except ValueError:
                    errors.append(
                        f"Invalid category for '{col}': '{val_str}' "
                        f"(valid: {list(le.classes_)})"
                    )
                    val = 0

            # numeric cast
            try:
                features.append(float(val))
            except (TypeError, ValueError) as exc:
                errors.append(f"Non-numeric value for '{col}': {val} — {exc}")
                features.append(0.0)

        if errors:
            msg = " | ".join(errors)
            print(f"[ERR] {msg}")
            return jsonify({"error": msg}), 400

        # scale
        X        = np.array([features])
        X_scaled = scaler.transform(X)
        print(f"[DBG] X shape={X.shape}, first 5 raw={X[0,:5]}, scaled={X_scaled[0,:5].round(3)}")

        # predict
        pred_idx   = int(best_model.predict(X_scaled)[0])
        pred_label = target_encoder.inverse_transform([pred_idx])[0]
        print(f"[OK ] Prediction: {pred_label}")

        # probabilities
        proba = {}
        if hasattr(best_model, "predict_proba"):
            proba_arr = best_model.predict_proba(X_scaled)[0]
            classes   = target_encoder.inverse_transform(range(len(proba_arr)))
            proba     = {c: round(float(p), 4) for c, p in zip(classes, proba_arr)}

        return jsonify({
            "prediction":    pred_label,
            "color":         RISK_COLORS.get(pred_label, "#888"),
            "probabilities": proba,
            "model":         type(best_model).__name__,
        })

    except Exception:
        print("\n[FATAL] Unhandled exception in /predict:")
        traceback.print_exc()
        return jsonify({"error": "Internal server error — check the Flask console for the full traceback"}), 500


@app.route("/debug/payload", methods=["POST"])
def debug_payload():
    """Diagnostic endpoint — POST any JSON to see what the server expects vs receives."""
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


# ── 8. Run ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  Kidney Disease Risk Prediction API")
    print("  Web UI  : http://127.0.0.1:5000")
    print("  Health  : http://127.0.0.1:5000/health")
    print("  Debug   : http://127.0.0.1:5000/debug/payload")
    print("=" * 55 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)
