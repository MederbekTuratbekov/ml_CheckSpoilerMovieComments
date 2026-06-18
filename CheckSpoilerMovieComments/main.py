import joblib
import uvicorn
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel


BASE_DIR = Path(__file__).parent

model = joblib.load(BASE_DIR / 'model_nb_MovieComments.pkl')
vector = joblib.load(BASE_DIR / 'vector_MovieComments.pkl')

app = FastAPI()


class CommentSchema(BaseModel):
    text: str


@app.post('/predict/')
async def predict(comment: CommentSchema):
    text_vec = vector.transform([comment.text])
    prediction = model.predict(text_vec)[0]
    proba = model.predict_proba(text_vec)[0]

    is_spoiler = prediction == 'spoiler'
    result = 'Комментарий содержит спойлер' if is_spoiler else 'Комментарий не содержит спойлера'
    probability = f'Вероятность спойлера: {round(proba[list(model.classes_).index("spoiler")] * 100, 2)}%'

    return {
        'prediction': result,
        'probability': probability
    }


if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000)
