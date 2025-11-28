from flask import Flask, request, render_template_string
import numpy as np
import joblib
import pandas as pd

app = Flask(__name__)

# ---------------------------------------------------------
# LOAD MODEL + LOAD FEATURES FROM CSV
# ---------------------------------------------------------
df = pd.read_csv("parkinsons.csv")
feature_names = df.drop(columns=["name", "status"]).columns.tolist()

model = joblib.load("model.pkl")
EXPECTED_FEATURES = len(feature_names)

# ---------------------------------------------------------
# FEATURE DESCRIPTIONS (ACCURATE)
# ---------------------------------------------------------
feature_desc = {
    "MDVP:Fo(Hz)": "(Average vocal fundamental frequency)",
    "MDVP:Fhi(Hz)": "(Maximum vocal F0)",
    "MDVP:Flo(Hz)": "(Minimum vocal F0)",
    "MDVP:Jitter(%)": "(Frequency variation – jitter %)",
    "MDVP:Jitter(Abs)": "(Absolute jitter variation)",
    "MDVP:RAP": "(Relative average perturbation)",
    "MDVP:PPQ": "(Pitch period perturbation quotient)",
    "Jitter:DDP": "(Difference of jitter cycles)",
    "MDVP:Shimmer": "(Amplitude variation – shimmer)",
    "MDVP:Shimmer(dB)": "(Shimmer in decibels)",
    "Shimmer:APQ3": "(Amplitude perturbation over 3 cycles)",
    "Shimmer:APQ5": "(Amplitude perturbation over 5 cycles)",
    "MDVP:APQ": "(General amplitude perturbation quotient)",
    "Shimmer:DDA": "(Difference of amplitudes)",
    "NHR": "(Noise-to-harmonics ratio)",
    "HNR": "(Harmonics-to-noise ratio)",
    "RPDE": "(Signal recurrence entropy)",
    "DFA": "(Fractal scaling exponent)",
    "spread1": "(Nonlinear frequency spread 1)",
    "spread2": "(Nonlinear frequency spread 2)",
    "D2": "(Correlation dimension – complexity)",
    "PPE": "(Pitch period entropy)",
}

# ---------------------------------------------------------
# HTML TEMPLATE WITH DESCRIPTIONS
# ---------------------------------------------------------
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Parkinson's Prediction</title>
    <link rel="stylesheet"
          href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css">
</head>

<body class="bg-light">
    <div class="container py-5">
        <div class="card shadow p-4 mx-auto" style="max-width: 780px;">

            <h2 class="text-center mb-4">
                Parkinson's Disease Predictor
            </h2>

            <form action="/predict" method="post">

                <div class="row">
                {% for f in features %}
                    <div class="col-md-6 mb-3">
                        <label class="form-label fw-bold">
                            {{ f }} <small class="text-muted">{{ desc[f] }}</small>
                        </label>
                        <input type="number" step="any" class="form-control"
                               name="{{ f }}" required>
                    </div>
                {% endfor %}
                </div>

                <button class="btn btn-primary w-100 mt-3">
                    Predict
                </button>
            </form>

        </div>
    </div>
</body>
</html>
"""

# ---------------------------------------------------------
# ROUTES
# ---------------------------------------------------------
@app.route("/")
def index():
    return render_template_string(
        HTML_TEMPLATE, features=feature_names, desc=feature_desc
    )


@app.route("/predict", methods=["POST"])
def predict():
    inputs = []

    for f in feature_names:
        try:
            value = float(request.form.get(f))
            inputs.append(value)
        except:
            return f"Invalid input for feature: {f}"

    np_data = np.array(inputs).reshape(1, -1)

    prediction = model.predict(np_data)[0]
    proba = model.predict_proba(np_data)[0]

    msg = (
        "<h3 class='text-danger'>🧪 Parkinson's Detected</h3>"
        if prediction == 1 else
        "<h3 class='text-success'>✔️ No Parkinson's Detected</h3>"
    )

    result_page = f"""
    <div style="padding: 30px; font-family: Arial;">
        {msg}
        <h4>Confidence:</h4>
        <p>Healthy: {proba[0]:.3f}</p>
        <p>Parkinson's: {proba[1]:.3f}</p>
        <a href="/" class="btn btn-secondary mt-3">Back</a>
    </div>
    """

    return result_page


if __name__ == "__main__":
    app.run(debug=True)
