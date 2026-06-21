from fastapi import FastAPI, UploadFile, File
from models import  predict_emotion
import uvicorn

app = FastAPI()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    results = predict_emotion(image_bytes)
    return results



if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
