# Nova NLP Chatbot Web Platform

Nova is an AI-powered customer support chatbot built using Python and Natural Language Processing (NLP). The system uses machine learning intent recognition to classify user queries and serve contextually accurate replies. It also features a rule-based baseline matcher and a full analytics suite showing a comparison of performance metrics (Accuracy, F1, latency).

## 🚀 Key Features

- **Text Preprocessing Pipeline:** Tokenization, punctuation stripping, stop-word filtering, and lemmatization (with an automatic offline fallback stemmer).
- **ML Intent Classifier:** TF-IDF Vectorizer + Logistic Regression classifier trained on a structured intent database. Features confidence thresholding to trigger fallback responses on unknown questions.
- **Rule-based Keyword Baseline:** Keyword-matching rule-based model used to represent traditional chatbot implementations.
- **Performance Evaluation Suite:** A built-in validation script testing both models on unseen paraphrased queries, proving a **~30% accuracy improvement** of the ML classifier over the keyword matching baseline.
- **Interactive Double-Pane UI:** A client support chat widget alongside a real-time admin analytics dashboard displaying comparison charts (Chart.js), engine toggles, and live telemetry log streaming.

---

## 🛠️ Technology Stack

- **Backend:** Python, FastAPI, Uvicorn, Scikit-Learn, Pandas, NumPy, NLTK
- **Frontend:** Semantic HTML5, Vanilla CSS3 (Custom properties, grid, flexbox, transitions), Vanilla ES6 JavaScript, Chart.js, FontAwesome

---

## 📂 Project Structure

```
nlp-chatbot/
│
├── backend/
│   ├── nlp/
│   │   ├── __init__.py
│   │   ├── preprocessor.py   # Tokenization, cleaning, lemmatization
│   │   ├── intent_model.py   # TF-IDF Vectorizer + Classifier
│   │   ├── baseline.py       # Baseline rule-based keyword matcher
│   │   ├── evaluator.py      # Evaluation script comparing ML vs. Rule-based model
│   │   └── intents.json      # Intent definitions, training samples, and replies
│   │
│   ├── app.py                # FastAPI main application
│   └── requirements.txt      # Python dependencies
│
├── frontend/
│   ├── index.html            # Premium Chat UI & Dashboard
│   ├── style.css             # Glassmorphic layout styles
│   └── app.js                # Frontend API client and Chart.js code
│
├── run.py                    # Startup launcher script
└── README.md                 # Project documentation
```

---

## 💻 Quick Start

### 1. Installation

Make sure Python 3.8+ is installed on your system. Install the required dependencies:

```bash
pip install -r backend/requirements.txt
```

### 2. Run the Application

Launch the FastAPI web server:

```bash
python run.py
```

The application will start, download necessary NLTK datasets, train the ML classifier model, and serve the frontend.

- **Web Dashboard & Chat:** Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your web browser.
- **API Documentation:** Visit [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to view Swagger interactive API docs.

### 3. Run Self-Evaluation Script

You can run the standalone comparative evaluation script from your terminal:

```bash
python -m backend.nlp.evaluator
```

This will run the performance comparison on the validation set and display the comparative table detailing the accuracy gain of the ML model.
