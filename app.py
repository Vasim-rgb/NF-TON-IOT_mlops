from flask import Flask, render_template, request
import pandas as pd
from src.datascience.pipeline.prediction_pipeline import AttackPredictionPipeline

app = Flask(__name__)
pipeline = AttackPredictionPipeline()

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Directly collect form values (pipeline will clean & convert)
    form_values = {
        "IPV4_SRC_ADDR": request.form.get("IPV4_SRC_ADDR", ""),
        "L4_SRC_PORT": request.form.get("L4_SRC_PORT", ""),
        "IPV4_DST_ADDR": request.form.get("IPV4_DST_ADDR", ""),
        "L4_DST_PORT": request.form.get("L4_DST_PORT", ""),
        "PROTOCOL": request.form.get("PROTOCOL", ""),
        "L7_PROTO": request.form.get("L7_PROTO", ""),
        "IN_BYTES": request.form.get("IN_BYTES", ""),
        "OUT_BYTES": request.form.get("OUT_BYTES", ""),
        "IN_PKTS": request.form.get("IN_PKTS", ""),
        "OUT_PKTS": request.form.get("OUT_PKTS", ""),
        "TCP_FLAGS": request.form.get("TCP_FLAGS", ""),
        "FLOW_DURATION_MILLISECONDS": request.form.get("FLOW_DURATION_MILLISECONDS", "")
    }

    input_df = pd.DataFrame([form_values])

    # Predict class index
    preds, _ = pipeline.predict(input_df)
    predicted_class_idx = int(preds[0])

    # Decode class index to name using pipeline's label encoder
    predicted_class_name = pipeline.le.inverse_transform([predicted_class_idx])[0]

    return render_template("index.html", prediction=predicted_class_name)

if __name__ == "__main__":
    app.run(debug=True)