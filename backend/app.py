import os
import json
import random
import time
from datetime import datetime
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

# Import NLP components
from backend.nlp.preprocessor import TextPreprocessor
from backend.nlp.baseline import RuleBasedBaseline
from backend.nlp.intent_model import IntentClassifier
from backend.nlp.evaluator import ChatbotEvaluator

app = FastAPI(title="NLP Chatbot API", version="1.0.0")

# Enable CORS for frontend flexibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INTENTS_PATH = os.path.join(BASE_DIR, "nlp", "intents.json")
MODEL_PATH = os.path.join(BASE_DIR, "nlp", "trained_model.pkl")
FRONTEND_DIR = os.path.join(os.path.dirname(BASE_DIR), "frontend")

# In-memory session logging
chat_logs = []

# Global instances loaded at startup
intents_data = {}
baseline_model = None
ml_model = None

def load_intents():
    global intents_data
    if not os.path.exists(INTENTS_PATH):
        raise FileNotFoundError(f"Intents file not found at {INTENTS_PATH}")
    with open(INTENTS_PATH, "r") as f:
        intents_data = json.load(f)
    return intents_data

@app.on_event("startup")
def startup_event():
    global intents_data, baseline_model, ml_model
    print("[Server Startup] Initializing NLP Chatbot models...")
    
    # Load raw intents
    load_intents()
    
    # Instantiate models
    baseline_model = RuleBasedBaseline(intents_data)
    ml_model = IntentClassifier()
    
    # Attempt to load trained model, or train on the fly
    if os.path.exists(MODEL_PATH):
        try:
            ml_model.load(MODEL_PATH)
            print("[Server Startup] Pre-trained ML model loaded successfully.")
        except Exception as e:
            print(f"[Server Startup] Failed to load model ({e}). Retraining...")
            ml_model.train(intents_data)
            ml_model.save(MODEL_PATH)
    else:
        print("[Server Startup] Model file not found. Training model...")
        ml_model.train(intents_data)
        ml_model.save(MODEL_PATH)

# Models for request validation
class ChatQuery(BaseModel):
    message: str
    model_type: str = "ml"  # "ml" or "baseline"

@app.post("/api/chat")
async def chat_endpoint(query: ChatQuery):
    global intents_data, baseline_model, ml_model
    
    message = query.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")
        
    start_time = time.perf_counter()
    
    # Select prediction model
    if query.model_type == "baseline":
        prediction = baseline_model.predict(message)
    else:
        prediction = ml_model.predict(message)
        
    end_time = time.perf_counter()
    latency_ms = (end_time - start_time) * 1000
    
    tag = prediction.get("tag", "fallback")
    confidence = prediction.get("confidence", 0.0)
    
    # Find matching response from intent JSON
    response_text = ""
    if tag == "fallback":
        response_text = "I'm sorry, I didn't quite catch that. Could you rephrase your question or explain what you need?"
    else:
        # Find the tag's responses
        found = False
        for intent in intents_data.get("intents", []):
            if intent["tag"] == tag:
                response_text = random.choice(intent["responses"])
                found = True
                break
        if not found:
            response_text = "I'm sorry, I'm having trouble retrieving details on that topic."
            
    # Log in memory
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "query": message,
        "model": query.model_type,
        "intent": tag,
        "confidence": round(confidence, 4),
        "response": response_text,
        "latency_ms": round(latency_ms, 2)
    }
    chat_logs.append(log_entry)
    
    return log_entry

@app.get("/api/metrics")
async def metrics_endpoint():
    global intents_data
    try:
        evaluator = ChatbotEvaluator(intents_data)
        metrics = evaluator.run_comparison()
        return metrics
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to calculate metrics: {str(e)}")

@app.post("/api/train")
async def train_endpoint():
    global intents_data, ml_model
    try:
        # Reload intents database in case of updates
        load_intents()
        
        # Train and save ML classifier
        ml_model.train(intents_data)
        ml_model.save(MODEL_PATH)
        
        # Recalculate metrics
        evaluator = ChatbotEvaluator(intents_data)
        metrics = evaluator.run_comparison()
        return {
            "status": "success",
            "message": "Model retrained and saved successfully.",
            "metrics": metrics
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retraining failed: {str(e)}")

@app.get("/api/logs")
async def logs_endpoint():
    return {"logs": chat_logs}

@app.post("/api/logs/clear")
async def clear_logs_endpoint():
    global chat_logs
    chat_logs.clear()
    return {"status": "success", "message": "Logs cleared."}

# Static file endpoints for Frontend serving
@app.get("/")
async def serve_index():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return HTMLResponse("Frontend index.html not found.", status_code=404)

@app.get("/style.css")
async def serve_css():
    css_path = os.path.join(FRONTEND_DIR, "style.css")
    if os.path.exists(css_path):
        return FileResponse(css_path, media_type="text/css")
    return HTMLResponse("style.css not found.", status_code=404)

@app.get("/app.js")
async def serve_js():
    js_path = os.path.join(FRONTEND_DIR, "app.js")
    if os.path.exists(js_path):
        return FileResponse(js_path, media_type="application/javascript")
    return HTMLResponse("app.js not found.", status_code=404)
