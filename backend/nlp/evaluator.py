import json
import os
import time
from backend.nlp.preprocessor import TextPreprocessor
from backend.nlp.baseline import RuleBasedBaseline
from backend.nlp.intent_model import IntentClassifier

# Unseen, paraphrased test queries representing a real validation set
# We intentionally phrase these differently from training patterns to test generalization
TEST_DATA = [
    # Greetings
    ("what's up chatbot!", "greeting"),
    ("yo support team", "greeting"),
    ("hello, is anyone active here?", "greeting"),
    
    # Goodbye
    ("i am closing this tab now", "goodbye"),
    ("see ya", "goodbye"),
    ("have a great weekend, bye!", "goodbye"),
    
    # Pricing
    ("how costly is the pro plan?", "pricing"),
    ("what will I pay monthly?", "pricing"),
    ("can I test it without paying?", "pricing"),
    
    # Shipping
    ("where is my package right now?", "shipping"),
    ("expected arrival date of parcel?", "shipping"),
    ("can you ship to europe?", "shipping"),
    
    # Refund
    ("i need my cash back for this broken order", "refund"),
    ("send a return label", "refund"),
    ("cancel the transaction and send money back", "refund"),
    
    # Account Help
    ("locked out of the system, help!", "account_help"),
    ("i forgot where to sign in", "account_help"),
    ("need to change profile details", "account_help"),
    
    # Contact Human
    ("transfer me to a human representative", "contact_human"),
    ("i need to speak to someone on the phone", "contact_human"),
    ("is there an actual person here?", "contact_human"),
    
    # Features
    ("what benefits does this platform offer?", "features"),
    ("tell me about the software capabilities", "features"),
    ("does it have developer integrations?", "features"),
    
    # Discounts
    ("any special coupons today?", "discounts"),
    ("student reduction codes?", "discounts"),
    ("give me a checkout discount code", "discounts"),
    
    # Hours
    ("when do your support offices open?", "hours"),
    ("are you active on Sunday?", "hours")
]

class ChatbotEvaluator:
    def __init__(self, intents_data: dict, model_path: str = None):
        self.intents_data = intents_data
        
        # Instantiate models
        self.baseline = RuleBasedBaseline(intents_data)
        self.ml_model = IntentClassifier()
        
        # Train ML model
        self.ml_model.train(intents_data)
        if model_path:
            self.ml_model.save(model_path)

    def evaluate_model(self, model) -> dict:
        """Evaluate a model on TEST_DATA and calculate metrics."""
        correct = 0
        total = len(TEST_DATA)
        predictions = []
        latency_sum = 0
        
        for query, true_intent in TEST_DATA:
            start_time = time.perf_counter()
            prediction = model.predict(query)
            end_time = time.perf_counter()
            
            latency_sum += (end_time - start_time) * 1000  # in ms
            predicted_intent = prediction.get("tag", "fallback")
            
            is_correct = (predicted_intent == true_intent)
            if is_correct:
                correct += 1
                
            predictions.append({
                "query": query,
                "true": true_intent,
                "predicted": predicted_intent,
                "confidence": prediction.get("confidence", 0.0),
                "correct": is_correct
            })
            
        accuracy = correct / total
        avg_latency = latency_sum / total
        
        # Calculate precision, recall, and f1 (macro-averaged)
        unique_tags = list(set([item[1] for item in TEST_DATA]))
        precision_list, recall_list, f1_list = [], [], []
        
        for tag in unique_tags:
            tp = sum(1 for p in predictions if p["true"] == tag and p["predicted"] == tag)
            fp = sum(1 for p in predictions if p["true"] != tag and p["predicted"] == tag)
            fn = sum(1 for p in predictions if p["true"] == tag and p["predicted"] != tag)
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            precision_list.append(precision)
            recall_list.append(recall)
            f1_list.append(f1)
            
        return {
            "accuracy": accuracy,
            "precision": sum(precision_list) / len(unique_tags),
            "recall": sum(recall_list) / len(unique_tags),
            "f1_score": sum(f1_list) / len(unique_tags),
            "avg_latency_ms": avg_latency,
            "predictions": predictions
        }

    def run_comparison(self) -> dict:
        """Compare baseline and ML models and return comparative metrics."""
        baseline_metrics = self.evaluate_model(self.baseline)
        ml_metrics = self.evaluate_model(self.ml_model)
        
        accuracy_diff = ml_metrics["accuracy"] - baseline_metrics["accuracy"]
        
        return {
            "baseline": {
                "accuracy": baseline_metrics["accuracy"],
                "precision": baseline_metrics["precision"],
                "recall": baseline_metrics["recall"],
                "f1_score": baseline_metrics["f1_score"],
                "avg_latency_ms": baseline_metrics["avg_latency_ms"]
            },
            "ml_model": {
                "accuracy": ml_metrics["accuracy"],
                "precision": ml_metrics["precision"],
                "recall": ml_metrics["recall"],
                "f1_score": ml_metrics["f1_score"],
                "avg_latency_ms": ml_metrics["avg_latency_ms"]
            },
            "accuracy_improvement_pct": accuracy_diff * 100,
            "predictions_comparison": {
                "baseline": baseline_metrics["predictions"],
                "ml_model": ml_metrics["predictions"]
            }
        }

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    intents_path = os.path.join(current_dir, "intents.json")
    
    with open(intents_path, "r") as f:
        intents = json.load(f)
        
    evaluator = ChatbotEvaluator(intents)
    results = evaluator.run_comparison()
    
    print("\n" + "="*40)
    print("        NLP CHATBOT COMPARATIVE EVALUATION")
    print("="*40)
    print(f"Baseline Rule-Based Accuracy : {results['baseline']['accuracy']*100:.1f}%")
    print(f"ML Intent Model Accuracy     : {results['ml_model']['accuracy']*100:.1f}%")
    print(f"Conversational Accuracy Gain : {results['accuracy_improvement_pct']:.1f}%")
    print("-"*40)
    print(f"Baseline Avg Response Latency: {results['baseline']['avg_latency_ms']:.3f} ms")
    print(f"ML Model Avg Response Latency: {results['ml_model']['avg_latency_ms']:.3f} ms")
    print("="*40 + "\n")
