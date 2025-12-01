from flask import Flask, request, jsonify
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import torch
import joblib
import re
from flask_cors import CORS
from difflib import SequenceMatcher

# === FIREBASE ===
import firebase_admin
from firebase_admin import credentials, db

# === INISIALISASI FLASK APP ===
app = Flask(__name__)
CORS(app)

# === LOAD MODEL & TOKENIZER ===
model = DistilBertForSequenceClassification.from_pretrained("distilbert_job_classifier")
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert_job_classifier")

# === LOAD LABEL ENCODER ===
label_encoder = joblib.load("label_encoder.joblib")

# === FIREBASE SETUP ===
cred = credentials.Certificate("serviceAccountKey.json")  # file JSON dari Firebase
firebase_admin.initialize_app(cred, {
    "databaseURL": "https://dihole-2239f-default-rtdb.firebaseio.com/"  # ganti dengan link RTDB lo
})

# === FUNGSI PEMBERSIHAN TEKS ===
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# === GET ALL JOBS FROM RTDB ===
def get_jobs():
    ref = db.reference("/")   # root RTDB
    jobs = ref.get()

    if jobs:  
        # kalau jobs structured seperti { "0": {...}, "1": {...}, ... }
        if isinstance(jobs, dict):
            return list(jobs.values())   # ambil jadi list of dict
        elif isinstance(jobs, list):
            return jobs
    return []


# === ENDPOINT: GET ALL JOBS ===
@app.route("/jobs", methods=["GET"])
def jobs_endpoint():
    jobs = get_jobs()
    return jsonify(jobs)

# === SIMILARITY FUNCTION ===
def similar(a, b):
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


# === ENDPOINT UNTUK PREDIKSI ===
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")
    text = clean_text(text)

    # Tokenisasi input
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

    # Prediksi
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        prediction = torch.argmax(logits, dim=1).item()
        label = label_encoder.inverse_transform([prediction])[0]

    return jsonify({"predicted_label": label})

@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.get_json()
    skills = data.get("skills", "")
    text = clean_text(skills)

    # 1. Prediksi pakai model
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]

    ranked_jobs = [
    {
        "job": label_encoder.classes_[i],
        "score": round(float(probs[i]) * 100, 2)  # 2 decimal places
    }
    for i in range(len(probs))
    ]

    ranked_jobs = sorted(ranked_jobs, key=lambda x: x["score"], reverse=True)

    # Debug model output
    print("🔥 Ranked jobs:", ranked_jobs[:5])  # hanya tampilkan 5 besar

    # 2. Ambil jobs dari Firebase
    jobs = get_jobs()


    # 3. Matching hasil model dengan database
    recommended = []
    for r in ranked_jobs:
        for job in jobs:
            title = job.get("Title", "")
            # cek similarity minimal 0.6 (60%)
            if similar(r["job"], title) > 0.6:
                job_copy = job.copy()     # copy biar data asli ga ketimpa
                job_copy["score"] = r["score"]
                recommended.append(job_copy)

    print("\n🔥 Final recommended:", recommended[:5])  # debug

    return jsonify({"recommendations": recommended})






# === JALANKAN SERVER ===
if __name__ == "__main__":
    app.run(debug=True)
