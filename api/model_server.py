"""
FastAPI microservice that wraps the GNN model so the Node/Express backend
can call it over HTTP without needing a Python runtime.

Run: python api/model_server.py
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from inference import predict

app = FastAPI(title="DDI GNN Model Server")


class PredictRequest(BaseModel):
    smiles_a: str
    smiles_b: str


@app.post("/predict")
def predict_endpoint(req: PredictRequest):
    return predict(req.smiles_a, req.smiles_b)


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
