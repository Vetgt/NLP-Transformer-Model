from flask import Flask, request, jsonify
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import torch
import joblib
import re
from flask_cors import CORS
from difflib import SequenceMatcher

import firebase_admin
from firebase_admin import credentials, db

app = Flask(__name__)
CORS(app)

model = DistilBertForSequenceClassification.from_pretrained("distilbert_job_classifier")
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert_job_classifier")

label_encoder = joblib.load("label_encoder.joblib")

cred = credentials.Certificate("serviceAccountKey.json")  # take this json file from ur database
firebase_admin.initialize_app(cred, {
    "databaseURL": "change ur rtdb link"  
})


def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_jobs():
    ref = db.reference("/")   
    jobs = ref.get()

    if jobs:  
        if isinstance(jobs, dict):
            return list(jobs.values())   
        elif isinstance(jobs, list):
            return jobs
    return []

@app.route("/jobs", methods=["GET"])
def jobs_endpoint():
    jobs = get_jobs()
    return jsonify(jobs)

def similar(a, b):
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()
    
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")
    text = clean_text(text)

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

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

    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]

    ranked_jobs = [
    {
        "job": label_encoder.classes_[i],
        "score": round(float(probs[i]) * 100, 2)  
    }
    for i in range(len(probs))
    ]

    ranked_jobs = sorted(ranked_jobs, key=lambda x: x["score"], reverse=True)

    print("Ranked jobs:", ranked_jobs[:5])  

    jobs = get_jobs()

    recommended = []
    for r in ranked_jobs:
        for job in jobs:
            title = job.get("Title", "")
            if similar(r["job"], title) > 0.6:
                job_copy = job.copy()   
                job_copy["score"] = r["score"]
                recommended.append(job_copy)

    print("\nFinal recommended:", recommended[:5])  #

    return jsonify({"recommendations": recommended})


if __name__ == "__main__":
    app.run(debug=True)

