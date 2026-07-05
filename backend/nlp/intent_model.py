import pickle
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from backend.nlp.preprocessor import TextPreprocessor

class IntentClassifier:
    def __init__(self, confidence_threshold: float = 0.25):
        self.preprocessor = TextPreprocessor()
        self.confidence_threshold = confidence_threshold
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        # LogisticRegression with balanced class weights is great for small/unbalanced datasets
        self.model = LogisticRegression(class_weight="balanced", max_iter=500)
        self.classes = []
        self.is_trained = False

    def train(self, intents_data: dict):
        """Train the TF-IDF Vectorizer and Logistic Regression model on intent patterns."""
        X_raw = []
        y_labels = []
        
        for intent in intents_data.get("intents", []):
            tag = intent["tag"]
            for pattern in intent["patterns"]:
                # Preprocess pattern text
                preprocessed = self.preprocessor.preprocess(pattern)
                # Avoid empty training texts
                if preprocessed.strip():
                    X_raw.append(preprocessed)
                    y_labels.append(tag)

        if not X_raw:
            raise ValueError("[IntentClassifier] No training patterns found in intents data!")

        # Fit Vectorizer and transform
        X_tfidf = self.vectorizer.fit_transform(X_raw)
        
        # Fit Classifier
        self.model.fit(X_tfidf, y_labels)
        self.classes = list(self.model.classes_)
        self.is_trained = True
        print(f"[IntentClassifier] Successfully trained on {len(X_raw)} patterns with {len(self.classes)} intents.")

    def predict(self, text: str) -> dict:
        """
        Predicts the intent tag and confidence level for a given query.
        Uses softmax temperature scaling on decision function outputs for better calibration.
        Falls back to 'fallback' if confidence is below the threshold.
        """
        if not self.is_trained:
            return {"tag": "fallback", "confidence": 0.0}

        # Preprocess input text
        preprocessed = self.preprocessor.preprocess(text)
        if not preprocessed.strip():
            return {"tag": "fallback", "confidence": 0.0}

        # Vectorize
        features = self.vectorizer.transform([preprocessed])
        
        # Get raw decision boundary distances (logits)
        logits = self.model.decision_function(features)[0]
        
        # Apply temperature scaling to softmax (temperature = 0.25)
        # This makes probabilities more peaked and realistic for small training sets
        temperature = 0.25
        
        if len(self.classes) == 2:
            # Handle binary case logits transformation if decision_function is a single float
            logits = np.array([-logits[0], logits[0]])
            
        exp_logits = np.exp((logits - np.max(logits)) / temperature)
        probabilities = exp_logits / np.sum(exp_logits)
        
        max_idx = np.argmax(probabilities)
        best_tag = self.classes[max_idx]
        confidence = float(probabilities[max_idx])

        # Apply confidence thresholding
        if confidence < self.confidence_threshold:
            return {
                "tag": "fallback",
                "confidence": confidence,
                "original_tag": best_tag
            }

        return {
            "tag": best_tag,
            "confidence": confidence
        }

    def save(self, filepath: str):
        """Serialize and save vectorizer, model, and classes to disk."""
        data = {
            "vectorizer": self.vectorizer,
            "model": self.model,
            "classes": self.classes,
            "is_trained": self.is_trained,
            "confidence_threshold": self.confidence_threshold
        }
        with open(filepath, "wb") as f:
            pickle.dump(data, f)
        print(f"[IntentClassifier] Model saved to '{filepath}'.")

    def load(self, filepath: str):
        """Load serialized model from disk."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"[IntentClassifier] Saved model file not found at '{filepath}'.")
            
        with open(filepath, "rb") as f:
            data = pickle.load(f)
            
        self.vectorizer = data["vectorizer"]
        self.model = data["model"]
        self.classes = data["classes"]
        self.is_trained = data["is_trained"]
        self.confidence_threshold = data.get("confidence_threshold", self.confidence_threshold)
        print(f"[IntentClassifier] Model loaded from '{filepath}'.")
