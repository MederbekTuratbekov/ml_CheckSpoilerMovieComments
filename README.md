# 🎬 Spoiler Detector — Movie Comment Classifier

ML-система автоматического обнаружения спойлеров в комментариях к фильмам.

## Problem
Пользователи публикуют комментарии со спойлерами — это портит впечатление
от фильма другим зрителям. Система автоматически определяет наличие спойлера
до публикации или при модерации.

## Approach
- Модель: Multinomial Naive Bayes
- Векторизация: CountVectorizer с русскоязычными стоп-словами (NLTK)
- Разбивка: 80/20 train/test, random_state=42
- Деплой: REST API на FastAPI + Uvicorn

## Results
| Метрика    | Значение |
|------------|----------|
| Accuracy   | —        |
| F1-score   | —        |

> Вставь свои метрики из classification_report

## API Usage

**POST** `/predict/`

Request:
```json
{
  "text": "В конце фильма главный герой умирает"
}
```

Response:
```json
{
  "prediction": "Комментарий содержит спойлер",
  "probability": "Вероятность спойлера: 94.21%"
}
```

## How to Run

```bash
git clone https://github.com/your-username/spoiler-detector
cd spoiler-detector
pip install -r requirements.txt
python main.py
```

Сервер запустится на `http://127.0.0.1:8000`  
Документация: `http://127.0.0.1:8000/docs`

## Stack
`Python` · `scikit-learn` · `NLTK` · `FastAPI` · `Pydantic` · `joblib` · `pandas`