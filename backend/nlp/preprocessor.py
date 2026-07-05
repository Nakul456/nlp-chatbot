import re
import string

# Global fallback stopwords list in case NLTK fails to load/download
FALLBACK_STOPWORDS = {
    "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", 
    "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves", 
    "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are", 
    "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", 
    "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", 
    "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", 
    "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", 
    "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here", 
    "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", 
    "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", 
    "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"
}

class TextPreprocessor:
    def __init__(self):
        self.nltk_active = False
        self.lemmatizer = None
        self.stopwords = FALLBACK_STOPWORDS
        
        # Try to initialize NLTK. Download required corpora safely.
        try:
            import nltk
            # Try loading without downloading first to avoid slow startups if already cached
            try:
                from nltk.stem import WordNetLemmatizer
                from nltk.corpus import stopwords
                nltk.data.find("corpora/wordnet")
                nltk.data.find("corpora/stopwords")
            except LookupError:
                # If not found, download them
                nltk.download("wordnet", quiet=True)
                nltk.download("stopwords", quiet=True)
                from nltk.stem import WordNetLemmatizer
                from nltk.corpus import stopwords

            self.lemmatizer = WordNetLemmatizer()
            self.stopwords = set(stopwords.words("english"))
            self.nltk_active = True
            print("[NLP Preprocessor] NLTK resources initialized successfully.")
        except Exception as e:
            print(f"[NLP Preprocessor] Warning: NLTK initialization failed ({e}). Using robust fallback stemmer.")

    def clean_text(self, text: str) -> str:
        """Lowercases text and strips punctuation."""
        if not text:
            return ""
        text = text.lower()
        # Remove punctuation
        text = text.translate(str.maketrans("", "", string.punctuation))
        # Remove excess whitespace
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize(self, text: str) -> list:
        """Splits text into words/tokens."""
        cleaned = self.clean_text(text)
        if not cleaned:
            return []
        return cleaned.split()

    def fallback_stem(self, word: str) -> str:
        """A simple Porter-stemmer-like fallback that handles common suffixes."""
        if len(word) <= 3:
            return word
        
        # Plural words
        if word.endswith("sses"):
            word = word[:-2]
        elif word.endswith("ies"):
            word = word[:-3] + "i"
        elif word.endswith("ss"):
            pass
        elif word.endswith("s") and not word.endswith("us") and not word.endswith("as") and not word.endswith("is"):
            word = word[:-1]
            
        # Common verb suffixes
        if word.endswith("eed"):
            if word.endswith("eed"):
                word = word[:-1]  # agreed -> agree
        elif word.endswith("ing"):
            word = word[:-3]
            if word.endswith("at") or word.endswith("bl") or word.endswith("iz"):
                word = word + "e"  # creating -> create
        elif word.endswith("ed"):
            word = word[:-2]
            if word.endswith("at") or word.endswith("bl") or word.endswith("iz"):
                word = word + "e"
                
        return word

    def lemmatize_word(self, word: str) -> str:
        """Lemmatizes or stems a single word depending on whether NLTK is active."""
        if self.nltk_active and self.lemmatizer:
            try:
                # Try lemmatizing as noun and verb
                lemma = self.lemmatizer.lemmatize(word, pos="v")
                if lemma == word:
                    lemma = self.lemmatizer.lemmatize(word, pos="n")
                return lemma
            except Exception:
                return self.fallback_stem(word)
        else:
            return self.fallback_stem(word)

    def preprocess(self, text: str) -> str:
        """Full pipeline: clean -> tokenize -> remove stopwords -> lemmatize -> join."""
        tokens = self.tokenize(text)
        # Filter stopwords and short tokens
        filtered_tokens = [w for w in tokens if w not in self.stopwords]
        # Lemmatize
        lemmatized_tokens = [self.lemmatize_word(w) for w in filtered_tokens]
        # If result is empty, fall back to simple tokenized text without stop-word filtering
        if not lemmatized_tokens and tokens:
            lemmatized_tokens = [self.lemmatize_word(w) for w in tokens]
        
        return " ".join(lemmatized_tokens)

# Simple self-test
if __name__ == "__main__":
    preprocessor = TextPreprocessor()
    test_queries = [
        "How much does it cost?",
        "I am locking my profile and forgot passwords!",
        "Shipping a package internationally in 2026."
    ]
    for query in test_queries:
        print(f"Original: '{query}' -> Preprocessed: '{preprocessor.preprocess(query)}'")
