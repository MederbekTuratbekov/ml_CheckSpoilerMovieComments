# CheckSpoilerMovieComments/main.py

import joblib
import uvicorn
import numpy as np
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator


BASE_DIR = Path(__file__).parent


# ── Lifespan ───────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model  = joblib.load(BASE_DIR / "model_nb_MovieComments.pkl")
    app.state.vector = joblib.load(BASE_DIR / "vector_MovieComments.pkl")
    app.state.spoiler_idx = list(app.state.model.classes_).index("spoiler")
    yield


app = FastAPI(title="Movie Spoiler Detector", lifespan=lifespan)


# ── Schema ─────────────────────────────────────────────────────────────────────
class CommentSchema(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Текст комментария не может быть пустым")
        return v.strip()


# ── Endpoint ───────────────────────────────────────────────────────────────────
@app.post("/predict")
def predict(comment: CommentSchema):
    text_vec   = app.state.vector.transform([comment.text])
    prediction = app.state.model.predict(text_vec)[0]
    proba      = app.state.model.predict_proba(text_vec)[0]

    is_spoiler  = prediction == "spoiler"
    spoiler_pct = round(float(proba[app.state.spoiler_idx]) * 100, 2)

    return {
        "prediction":  "spoiler" if is_spoiler else "no_spoiler",
        "message":     "Комментарий содержит спойлер" if is_spoiler else "Комментарий не содержит спойлера",
        "probability": spoiler_pct
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)