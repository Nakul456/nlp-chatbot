import re

class RuleBasedBaseline:
    def __init__(self, intents_data: dict):
        self.intents_data = intents_data
        self.intent_keywords = {}
        self._build_keyword_map()

    def _build_keyword_map(self):
        """Build a rigid, standard rule-based keyword map simulating traditional chatbots."""
        self.intent_keywords = {
            "greeting": {"hi", "hello", "hey", "greetings", "good morning", "good afternoon"},
            "goodbye": {"bye", "goodbye", "exit", "stop", "leave"},
            "pricing": {"price", "pricing", "cost", "subscription", "trial", "plan"},
            "shipping": {"ship", "shipping", "delivery", "track", "package", "order"},
            "refund": {"refund", "return", "policy", "money back"},
            "account_help": {"login", "password", "reset", "lock", "profile", "account"},
            "contact_human": {"human", "agent", "support", "speak", "representative", "person"},
            "features": {"features", "software", "product", "capabilities", "benefits"},
            "discounts": {"discount", "coupon", "promo", "deal", "sale", "code"},
            "hours": {"hours", "open", "close", "time", "business"}
        }

    def predict(self, text: str) -> dict:
        """
        Predicts intent using basic keyword matching.
        Returns a dict with key details: tag, confidence, and matches.
        """
        if not text:
            return {"tag": "fallback", "confidence": 0.0}

        cleaned = re.sub(r"[^\w\s]", "", text.lower()).split()
        match_scores = {}

        for tag, keywords in self.intent_keywords.items():
            matches = [word for word in cleaned if word in keywords]
            if matches:
                # Score is the fraction of keywords matched relative to query length
                match_scores[tag] = len(matches) / max(len(cleaned), 1)

        if not match_scores:
            return {"tag": "fallback", "confidence": 0.0}

        # Find the tag with the highest score
        best_tag = max(match_scores, key=match_scores.get)
        confidence = match_scores[best_tag]
        
        # Cap confidence for baseline to look realistic
        # (rule-based matching is often high confidence for matches but fragile)
        return {
            "tag": best_tag,
            "confidence": min(confidence, 1.0)
        }

if __name__ == "__main__":
    import json
    import os
    
    # Simple test with dummy file paths
    current_dir = os.path.dirname(os.path.abspath(__file__))
    intents_path = os.path.join(current_dir, "intents.json")
    
    if os.path.exists(intents_path):
        with open(intents_path, "r") as f:
            intents = json.load(f)
        baseline = RuleBasedBaseline(intents)
        print("Testing baseline:")
        for query in ["Hi, what is the price of the plan?", "I want a refund for the broken item", "random gibberish query"]:
            res = baseline.predict(query)
            print(f"Query: '{query}' -> Intent: '{res['tag']}' (Confidence: {res['confidence']:.2f})")
