from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import tensorflow as tf
import numpy as np
import pickle

app = FastAPI(title="Классификатор ирисов Фишера")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

CLASS_NAMES = ['setosa', 'versicolor', 'virginica']

@app.post("/display_name")  
async def display_name(
    request: Request,
    first_name: str = Form(...)
): 
    return templates.TemplateResponse("name.html", {
        "request": request,
        "first_name": first_name
    })

try:
    model = tf.keras.models.load_model('models/iris_model.h5')
    print("Модель успешно загружена")
    
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print("StandardScaler успешно загружен")
    
    print("OneHotEncoder не используется для предсказания")
    
except Exception as e:
    print(f"Ошибка при загрузке модели: {e}")
    model = None
    scaler = None

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Главная страница с формой"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    sepal_length: float = Form(...),
    sepal_width: float = Form(...),
    petal_length: float = Form(...),
    petal_width: float = Form(...)
):
    """Обработка предсказания"""
    if model is None or scaler is None:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "error": "Модель не загружена. Проверьте наличие файлов."
        })
    
    try:
        input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        
        input_scaled = scaler.transform(input_data)
        
        prediction = model.predict(input_scaled, verbose=0)
        
        predicted_class_idx = np.argmax(prediction, axis=1)[0]
        
        probabilities = prediction[0]
        
        predicted_name = CLASS_NAMES[predicted_class_idx]
        
        prob_dict = {}
        for i, class_name in enumerate(CLASS_NAMES):
            prob_dict[class_name] = f"{probabilities[i] * 100:.2f}%"
        
        print(f"Входные данные: {input_data}")
        print(f"Масштабированные данные: {input_scaled}")
        print(f"Предсказание: {prediction}")
        print(f"Индекс класса: {predicted_class_idx}")
        print(f"Имя класса: {predicted_name}")
        print(f"Вероятности: {prob_dict}")
        
        return templates.TemplateResponse("index.html", {
            "request": request,
            "sepal_length": sepal_length,
            "sepal_width": sepal_width,
            "petal_length": petal_length,
            "petal_width": petal_width,
            "prediction": predicted_name,
            "probabilities": prob_dict
        })
    
    except Exception as e:
        print(f"Ошибка при предсказании: {str(e)}")
        return templates.TemplateResponse("index.html", {
            "request": request,
            "error": f"Ошибка при предсказании: {str(e)}"
        })
    

@app.get("/api/predict")
async def api_predict(
    sepal_length: float,
    sepal_width: float,
    petal_length: float,
    petal_width: float
):
    """API endpoint для предсказания"""
    if model is None or scaler is None:
        return {"error": "Модель не загружена"}
    
    try:
        input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled, verbose=0)
        predicted_class_idx = np.argmax(prediction, axis=1)[0]
        
        return {
            "parameters": {
                "sepal_length": sepal_length,
                "sepal_width": sepal_width,
                "petal_length": petal_length,
                "petal_width": petal_width
            },
            "prediction": CLASS_NAMES[predicted_class_idx],
            "probabilities": {
                CLASS_NAMES[0]: float(prediction[0][0]),
                CLASS_NAMES[1]: float(prediction[0][1]),
                CLASS_NAMES[2]: float(prediction[0][2])
            }
        }
    
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)