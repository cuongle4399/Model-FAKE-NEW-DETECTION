import os
import pickle
import torch
from flask import Flask, render_template, request
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

app = Flask(__name__)

# Configuration
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models/distilbert")
LOGISTIC_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models/logistic_regression.pkl")
TFIDF_PATH = os.path.join(os.path.dirname(__file__), "models/tfidf_vectorizer.pkl")
LABEL_MAP = {0: "FAKE NEWS", 1: "REAL NEWS"}

# Global instances for caching
tokenizer = None
model = None
logistic_model = None
tfidf_vectorizer = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_models():
    """Load all models if they are not already in memory."""
    global tokenizer, model, logistic_model, tfidf_vectorizer
    
    # Load DistilBERT
    if (tokenizer is None or model is None) and os.path.isdir(MODEL_DIR):
        try:
            tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
            model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
            model.to(device)
            model.eval()
        except Exception as e:
            print(f"Error loading DistilBERT: {e}")

    # Load Logistic Regression
    if (logistic_model is None or tfidf_vectorizer is None) and os.path.exists(LOGISTIC_MODEL_PATH):
        try:
            with open(LOGISTIC_MODEL_PATH, "rb") as f:
                logistic_model = pickle.load(f)
            with open(TFIDF_PATH, "rb") as f:
                tfidf_vectorizer = pickle.load(f)
        except Exception as e:
            print(f"Error loading Logistic Model: {e}")

def predict_distilbert(text):
    if tokenizer is None or model is None:
        return "Not Loaded", 0.0
    
    inputs = tokenizer(text, truncation=True, padding=True, max_length=256, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items() if k in ["input_ids", "attention_mask"]}
    
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)[0]
        pred = int(torch.argmax(probs).item())
        confidence = float(probs[pred].item()) * 100
        
    return LABEL_MAP[pred], confidence

def predict_logistic(text):
    if logistic_model is None or tfidf_vectorizer is None:
        return "Not Loaded", 0.0
    
    features = tfidf_vectorizer.transform([text])
    pred = int(logistic_model.predict(features)[0])
    confidence = float(logistic_model.predict_proba(features)[0][pred]) * 100
    return LABEL_MAP[pred], confidence

@app.route("/", methods=["GET", "POST"])
def index():
    load_models()
    result = None
    input_text = ""
    
    if request.method == "POST":
        input_text = request.form.get("news_text", "").strip()
        if input_text:
            lr_label, lr_conf = predict_logistic(input_text)
            db_label, db_conf = predict_distilbert(input_text)
            
            result = {
                "logistic": {"label": lr_label, "confidence": lr_conf},
                "distilbert": {"label": db_label, "confidence": db_conf}
            }
            
    return render_template("index.html", result=result, input_text=input_text)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
