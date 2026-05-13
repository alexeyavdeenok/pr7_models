import os
from .efficient_model import EfficientNetFoodModel
from .mobilenet_model import MobileNetFoodModel
from .convnext_tflite_model import TFLiteConvNextModel


class FoodModelFactory:
    _MODELS = {
        "EfficientNet B0 (Full)": {
            "class": EfficientNetFoodModel,
            "path": "models_data/final_EfficientNetB0.keras"
        },
        "ConvNeXt Tiny (INT8)": {
            "class": TFLiteConvNextModel,
            "path": "models_data/food_model_final_int8.tflite"
        },
        "MobileNet V2": {
            "class": MobileNetFoodModel,
            "path": "models_data/final_MobileNetV2.keras"
        }
    }

    @classmethod
    def get_model(cls, model_name: str):
        """Возвращает готовый объект модели по имени из интерфейса"""
        if model_name not in cls._MODELS:
            raise ValueError(f"Модель '{model_name}' не поддерживается фабрикой.")
        
        config = cls._MODELS[model_name]
        model_class = config["class"]
        model_path = config["path"]

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Файл модели не найден по пути: {model_path}")

        return model_class(model_path)

    @classmethod
    def get_available_models(cls):
        """Возвращает список названий для selectbox в Streamlit"""
        return list(cls._MODELS.keys())