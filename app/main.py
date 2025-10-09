from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class Item(BaseModel):
    x: list[float]


@app.post("/predict")
def predict(item: Item):
    # placeholder: identity "inference"
    return {"y": 1 if sum(item.x) > 0 else 0}