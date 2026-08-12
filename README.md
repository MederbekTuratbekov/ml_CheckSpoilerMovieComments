# 🎬 Spoiler Detector — Movie Comment Classifier

> Automatically flags spoilers in movie comments before publication,
> using a Naive Bayes text classifier served via FastAPI.

[![Python](https://img.shields.io/badge/Python-3.12-blue)]()
[![scikit-learn](https://img.shields.io/badge/scikit--learn-blue)]()
[![FastAPI](https://img.shields.io/badge/FastAPI-teal)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green)]()

---

## Problem

Users post comments containing spoilers, which ruins the viewing
experience for others. This system flags spoiler content automatically
at submission or moderation time, before it's visible to other users.

---

## Demo

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "В конце фильма главный герой умирает"}'
```

**Response:**
```json
{
  "prediction": "spoiler",
  "message": "Комментарий содержит спойлер",
  "probability": 94.21
}
```

---

## Dataset

- **Size:** 5,000 labeled Russian-language movie comments
  (`no_spoiler` / `spoiler`, perfectly balanced — 2,500 each)
- **Cleaning:** deduplicated twice — once on raw `text`, once on a
  lowercased/stripped `text_clean` column to catch near-duplicates that
  differ only by casing or whitespace
- **Split:** 80/20 train/test, `random_state=42`

---

## Approach

1. **Deduplication** — `drop_duplicates` on raw text, then again on a
   normalized (`.str.lower().str.strip()`) copy to remove near-duplicate
   entries that differ only in case or spacing
2. **Vectorization** — `CountVectorizer` with Russian stop words from
   NLTK (`nltk.corpus.stopwords`)
3. **Model** — `MultinomialNB` (scikit-learn)
4. **Serialization** — model and vectorizer both saved via `joblib`
5. **Serving** — FastAPI app loads both artifacts once at startup
   (`lifespan` context manager), exposes a single `/predict` endpoint

---

## Results (test split)

| Metric    | Score |
|-----------|-------|
| Accuracy  | 1.00  |
| Precision | 1.00  |
| Recall    | 1.00  |
| F1-score  | 1.00  |

*(from `classification_report`, both classes; train score also 1.00)*

---

## Known Limitations

**Accuracy of 1.00 on both train and test is a red flag, not a
success — and it's worth naming rather than hiding.** Perfect scores
on a real-world NLP task almost always point to one of two things:

- The dataset is easily separable by surface-level lexical cues
  (e.g. spoiler comments containing plot-resolution words like
  "умирает", "в конце", "оказывается") — meaning the model may be
  learning simple keyword triggers rather than generalizing
- The train/test split, despite `random_state=42`, may not fully
  prevent near-duplicate leakage between splits, even after the
  deduplication step above

**Before using this in production**, the next steps would be:
manual review of the dataset for near-duplicate comments across the
train/test boundary, testing on out-of-distribution comments (different
genre, different source than the training set), and checking whether
performance holds on comments that don't contain obvious spoiler
keywords.

---

## Tech Stack

| Category      | Tools                              |
|---------------|-------------------------------------|
| Language      | Python 3.12                        |
| ML            | scikit-learn (`MultinomialNB`, `CountVectorizer`) |
| NLP           | NLTK (Russian stop words)          |
| API           | FastAPI, Uvicorn, Pydantic         |
| Serialization | joblib                             |

---

## Project Structure
```
ml_CheckSpoilerMovieComments/
├── .gitignore
├── README.md
├── requirements.txt
└── CheckSpoilerMovieComments/
    ├── MovieComments.ipynb
    ├── Test.txt
    ├── main.py
    ├── model_nb_MovieComments.pkl
    └── vector_MovieComments.pkl
```

---

## How to Run

```bash
git clone https://github.com/your-username/spoiler-detector.git
cd spoiler-detector
pip install scikit-learn nltk fastapi uvicorn pydantic joblib pandas

python main.py
```

Server: `http://127.0.0.1:8000`
Interactive docs: `http://127.0.0.1:8000/docs`

---

## API Reference

**`POST /predict`**

| Field | Type | Notes                              |
|-------|------|-------------------------------------|
| `text`| str  | required, non-empty after strip     |

**Response:**

| Field         | Type   | Notes                                        |
|---------------|--------|-----------------------------------------------|
| `prediction`  | str    | `"spoiler"` or `"no_spoiler"`                |
| `message`     | str    | human-readable Russian message               |
| `probability` | float  | model's confidence the text is a spoiler (%) |

---
