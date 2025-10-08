from flask import Flask, render_template, request
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = Flask(__name__, template_folder='templates')

# Load trained model + preprocessing tools
model = joblib.load("exoplanet_model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("encoder.pkl")

FEATURES = [
    'koi_fpflag_nt','koi_fpflag_ss','koi_fpflag_co','koi_fpflag_ec',
    'koi_period','koi_duration','koi_depth','koi_prad','koi_teq',
    'koi_insol','koi_model_snr','koi_steff','koi_slogg','koi_srad',
    'ra','dec','koi_kepmag'
]

@app.route('/', methods=['GET', 'POST'])
def home():
    # Load and clean data
    df = pd.read_csv("keplerdata.csv")
    df = df.dropna(subset=["koi_depth", "koi_prad", "koi_teq", "koi_insol"])
    # df["koi_kepmag"].fillna(df["koi_kepmag"].mean(), inplace=True)
    df.fillna({"koi_kepmag": df["koi_kepmag"].mean()}, inplace=True)
    # df[col].method(value, inplace=True)', try using 'df.method({col: value}, inplace=True)

    # Clean + align
    clean_df = df[FEATURES + ["koi_disposition"]].dropna()
    X = clean_df[FEATURES]
    y = clean_df["koi_disposition"]

    # Encode and scale
    y = encoder.fit_transform(y)
    X = scaler.transform(X)

    # Performance graph
    accuracies = []
    trees = [50, 100, 200, 400, 600]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    for n in trees:
        clf = RandomForestClassifier(n_estimators=n, max_depth=16, random_state=42)
        clf.fit(X_train, y_train)
        accuracies.append(accuracy_score(y_test, clf.predict(X_test)))

    plt.figure()
    plt.plot(trees, accuracies, marker='o')
    plt.xlabel("Number of Trees (n_estimators)")
    plt.ylabel("Accuracy")
    plt.title("Random Forest Accuracy vs n_estimators")
    plt.savefig("static/accuracy_plot.png")

    # Dataset stats
    total_samples = df.shape[0]
    feature_count = df.shape[1]
    classes = df["koi_disposition"].unique().tolist()

    # If user submitted form:
    prediction_label = None
    if request.method == 'POST':
        try:
            user_input = [float(request.form.get(f)) for f in FEATURES]
            df_input = pd.DataFrame([user_input], columns=FEATURES)
            scaled = scaler.transform(df_input)
            pred = model.predict(scaled)
            prediction_label = encoder.inverse_transform(pred)[0]
        except Exception as e:
            prediction_label = f"Error: {e}"

    return render_template(
        "home.html",
        total_samples=total_samples,
        feature_count=feature_count,
        classes=classes,
        features=FEATURES,
        prediction=prediction_label
    )

if __name__ == '__main__':
    app.run(debug=True)
