from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app)  # Mengizinkan request dari frontend HTML/Vue

# 1. Muat file .pth hasil dari Part 2
artifact = joblib.load("random_forest_premier_league.pth")
model = artifact["model"]
classes = artifact["classes"]
feature_columns = artifact["feature_columns"]

# Ambil daftar tim unik dari OneHotEncoder di dalam pipeline
ohe = model.named_steps["prep"].named_transformers_["cat"]
teams = sorted(list(ohe.categories_[0]))
seasons = sorted(list(ohe.categories_[2])) if len(ohe.categories_) > 2 else ["2017-2018"]


@app.route("/options", methods=["GET"])
def get_options():
    return jsonify({
        "teams": teams,
        "seasons": seasons,
        "features": feature_columns
    })


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    # Siapkan baris input sesuai urutan feature_columns saat training
    row = {col: 0.0 for col in feature_columns}
    row["HomeTeam"] = data.get("HomeTeam", "")
    row["AwayTeam"] = data.get("AwayTeam", "")
    if "Season" in row:
        row["Season"] = data.get("Season", seasons[-1])

    # Isi fitur numerik (rata-rata 5 laga terakhir) jika dikirim dari form
    for key in [
        "home_roll5_gf", "home_roll5_ga", "home_roll5_pts",
        "away_roll5_gf", "away_roll5_ga", "away_roll5_pts"
    ]:
        if key in row and key in data:
            row[key] = float(data[key])

    if "diff_roll5_gf" in row:
        row["diff_roll5_gf"] = row["home_roll5_gf"] - row["away_roll5_gf"]
    if "diff_roll5_ga" in row:
        row["diff_roll5_ga"] = row["home_roll5_ga"] - row["away_roll5_ga"]
    if "diff_roll5_pts" in row:
        row["diff_roll5_pts"] = row["home_roll5_pts"] - row["away_roll5_pts"]

    df_input = pd.DataFrame([row])[feature_columns]

    pred_idx = model.predict(df_input)[0]
    pred_label = classes[pred_idx]
    probs = model.predict_proba(df_input)[0]

    return jsonify({
        "prediction": pred_label,
        "probabilities": {
            cls: round(float(p) * 100, 2) for cls, p in zip(classes, probs)
        }
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)