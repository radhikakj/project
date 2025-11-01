# ---------------------------------------------------
# FLASK DEPLOYMENT — BiLSTM + MLP (LEO Optimized) + EXPLAINABILITY (KernelExplainer)
# ---------------------------------------------------
from flask import Flask, render_template_string, request
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import shap
import matplotlib.pyplot as plt
import os

# ---------------- LOAD SAVED ASSETS -----------------
model = tf.keras.models.load_model('saved_models/bilstm_mlp_leo_model.keras')
scaler = joblib.load('saved_models/scaler.pkl')
feature_info = joblib.load('saved_models/feature_info.pkl')

test_df = pd.read_csv('Datasets/nasa_dataset/nasa-software-defect-prediction-sdp-challenge/Test_data.csv')

app = Flask(__name__)

# Create folder for plots
os.makedirs("static/explain", exist_ok=True)

# ---------------- HTML TEMPLATE -----------------
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>NASA Software Defect Prediction</title>
    <style>
        body {
            font-family: 'Segoe UI', sans-serif;
            background: linear-gradient(to right, #e6f0ff, #ffffff);
            color: #333;
            padding: 30px;
        }
        h2 { text-align: center; color: #004aad; }
        form { text-align: center; }
        select {
            padding: 8px;
            margin-bottom: 20px;
            border: 1px solid #ccc;
            border-radius: 6px;
        }
        table {
            margin: 0 auto;
            border-collapse: collapse;
            width: 90%;
        }
        th, td {
            padding: 8px 12px;
            border: 1px solid #bbb;
        }
        th {
            background-color: #004aad;
            color: white;
        }
        input {
            width: 100%;
            padding: 5px;
            border: 1px solid #ccc;
            border-radius: 4px;
        }
        .btn {
            background-color: #004aad;
            color: white;
            border: none;
            padding: 10px 25px;
            border-radius: 8px;
            font-size: 16px;
            cursor: pointer;
            display: block;
            margin: 20px auto;
        }
        .btn:hover { background-color: #003080; }
        .result {
            text-align: center;
            margin-top: 30px;
            font-size: 18px;
            font-weight: bold;
        }
        .defect { color: red; }
        .nondefect { color: green; }
        .explain {
            text-align: center;
            margin-top: 40px;
        }
        img {
            max-width: 80%;
            border-radius: 10px;
            box-shadow: 0 0 10px #aaa;
        }
    </style>
</head>
<body>
    <h2>🌸 NASA Software Defect Prediction (BiLSTM + LEO Optimized) 🌸</h2>

    <form method="POST" action="/">
        <label for="row_id"><b>Select Test Row:</b></label>
        <select name="row_id" onchange="this.form.submit()">
            {% for i in range(total_rows) %}
                <option value="{{ i }}" {% if selected_row == i %}selected{% endif %}>Row {{ i+1 }}</option>
            {% endfor %}
        </select>
    </form>

    <form method="POST" action="/predict">
        <input type="hidden" name="row_id" value="{{ selected_row }}">
        <table>
            <tr><th>Feature Name</th><th>Value</th></tr>
            {% for feature, value in sample_row.items() %}
            <tr>
                <td>{{ feature }}</td>
                <td><input type="text" name="{{ feature }}" value="{{ value }}"></td>
            </tr>
            {% endfor %}
        </table>
        <button type="submit" class="btn">Predict</button>
    </form>

    {% if result %}
    <div class="result">
        Prediction: <span class="{{ 'defect' if result == 'Defect' else 'nondefect' }}">{{ result }}</span><br>
        Confidence: {{ confidence }}%
    </div>
    {% if shap_plot %}
    <div class="explain">
        <h3>Explainability (Feature Impact)</h3>
        <img src="{{ shap_plot }}" alt="SHAP Explanation">
    </div>
    {% endif %}
    {% endif %}
</body>
</html>
"""

# ---------------- ROUTES -----------------
@app.route("/", methods=["GET", "POST"])
def home():
    selected_row = 0
    if request.method == "POST":
        selected_row = int(request.form.get("row_id", 0))
    sample_row = test_df.iloc[selected_row].to_dict()

    return render_template_string(
        HTML_TEMPLATE,
        sample_row=sample_row,
        total_rows=len(test_df),
        selected_row=selected_row,
        result=None,
        shap_plot=None,
        confidence=None
    )


@app.route("/predict", methods=["POST"])
def predict():
    selected_row = int(request.form.get("row_id", 0))
    input_data = [float(request.form[feature]) for feature in feature_info["feature_names"]]
    X = np.array([input_data], dtype=np.float32)

    # Scale + reshape for BiLSTM
    X_scaled = scaler.transform(X)
    X_scaled = np.expand_dims(X_scaled, axis=1).astype(np.float32)

    # Predict
    pred = model.predict(X_scaled)
    result = "Defect" if pred[0][0] > 0.5 else "Non-Defect"

    # ---------------- SHAP EXPLAINABILITY ----------------
    background = test_df.sample(10, random_state=42)
    background_scaled = scaler.transform(background).astype(np.float32)
    background_scaled = np.expand_dims(background_scaled, axis=1)

    # Wrapper function that enforces shape
    def predict_fn(X):
        """Ensure correct shape for LSTM input"""
        X = np.array(X, dtype=np.float32)
        if X.ndim == 2:  # (samples, features)
            X = np.expand_dims(X, axis=1)
        elif X.ndim == 3 and X.shape[1] != 1:
            # if mistakenly reversed, fix it
            X = np.transpose(X, (0, 2, 1))
        return model.predict(X).flatten()

    # Create SHAP explainer (KernelExplainer)
    explainer = shap.KernelExplainer(predict_fn, background_scaled.reshape(10, -1))
    shap_values = explainer.shap_values(X_scaled.reshape(1, -1), nsamples=100)

    # ---------------- PLOTTING PARAMETERS ----------------
    plt.rcParams.update({
        'font.family': 'Times New Roman',
        'font.size': 14,
        'figure.figsize': (10, 8),
        'axes.labelcolor': '#222222',
        'axes.edgecolor': '#444444',
        'axes.titlesize': 16
    })

    shap.summary_plot(
        shap_values,
        X_scaled.reshape(1, -1),
        feature_names=feature_info["feature_names"],
        plot_type="bar",
        color_bar=False,
        show=False
    )

    # Save figure
    plot_path = f"static/explain/shap_row_{selected_row}.png"
    plt.tight_layout()
    plt.savefig(plot_path, bbox_inches='tight', dpi=600, transparent=False)
    plt.close()

    # Keep same row displayed
    sample_row = {feature: request.form[feature] for feature in feature_info["feature_names"]}

    return render_template_string(
        HTML_TEMPLATE,
        sample_row=sample_row,
        total_rows=len(test_df),
        selected_row=selected_row,
        result=result,
        shap_plot="/" + plot_path
    )

    # ---------------- MATPLOTLIB PLOTTING PARAMETERS ----------------
    plt.rcParams['font.family'] = "Times New Roman"
    plt.rcParams['font.size'] = 40
    plt.rcParams['font.weight'] = 'bold'
    plt.rcParams['axes.linewidth'] = 1.5
    plt.rcParams['axes.labelsize'] = 35
    plt.rcParams['axes.labelweight'] = 'bold'
    plt.rcParams['xtick.labelsize'] = 35
    plt.rcParams['ytick.labelsize'] = 35
    plt.rcParams['xtick.major.width'] = 1.5
    plt.rcParams['ytick.major.width'] = 1.5
    plt.rcParams['xtick.minor.width'] = 1
    plt.rcParams['ytick.minor.width'] = 1
    plt.rcParams['xtick.major.size'] = 10
    plt.rcParams['ytick.major.size'] = 10
    plt.rcParams['xtick.minor.size'] = 5
    plt.rcParams['ytick.minor.size'] = 5
    plt.rcParams['xtick.direction'] = 'in'
    plt.rcParams['ytick.direction'] = 'in'
    plt.rcParams['xtick.top'] = True
    plt.rcParams['ytick.right'] = True
    plt.rcParams['xtick.minor.visible'] = True
    plt.rcParams['ytick.minor.visible'] = True
    plt.rcParams['axes.edgecolor'] = 'black'
    plt.rcParams['axes.labelcolor'] = 'black'
    plt.rcParams['xtick.color'] = 'black'
    plt.rcParams['ytick.color'] = 'black'

    # ---- SHAP BAR PLOT ----
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_scaled, feature_names=feature_info["feature_names"], plot_type="bar", show=False)
    plot_path = f"static/explain/shap_row_{selected_row}.png"
    plt.tight_layout()
    plt.savefig(plot_path, bbox_inches='tight', dpi=600)
    plt.close()

    # Keep same row displayed
    sample_row = {feature: request.form[feature] for feature in feature_info["feature_names"]}

    return render_template_string(
        HTML_TEMPLATE,
        sample_row=sample_row,
        total_rows=len(test_df),
        selected_row=selected_row,
        result=result,
        shap_plot="/" + plot_path,
        confidence=confidence
    )

# ---------------- RUN APP -----------------
if __name__ == "__main__":
    app.run(debug=True)
