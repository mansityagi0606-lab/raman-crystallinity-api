from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os
from pipeline import run_pipeline

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ✅ Serve frontend (index.html)
@app.route("/")
def home():
    return render_template("index.html")


# ✅ Prediction API
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    if not file.filename.endswith(".csv"):
        return jsonify({"error": "Only CSV allowed"}), 400

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    try:
        preds = run_pipeline(path)

        return jsonify({
            "num_spectra": int(len(preds)),
            "predictions": [float(p) for p in preds],
            "mean_crystallinity": float(preds.mean())
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ✅ Run app (for local testing only)
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)