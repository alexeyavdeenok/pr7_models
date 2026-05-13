from abc import ABC, abstractmethod
import numpy as np
from PIL import Image

class BaseFoodModel(ABC):
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model = self._load_model()

    @abstractmethod
    def _load_model(self):
        """Метод для загрузки модели (Keras или TFLite)"""
        pass

    @abstractmethod
    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Метод для специфической предобработки изображения"""
        pass

    @abstractmethod
    def predict(self, image: Image.Image):
        """Метод для получения предсказания"""
        pass

    def get_readable_result(self, pred):
        """
        Универсальный метод интерпретации бинарной сигмоиды.
        Возвращает: label, confidence, color
        """
        prob = float(pred)
        
        # В твоем обучении: 0 - еда, 1 - не еда
        if prob <= 0.5:
            label = "Еда"
            confidence = 1 - prob
            color = "#22c55e" # Зеленый
        else:
            label = "Не Еда"
            confidence = prob
            color = "#ef4444" # Красный
            
        return label, confidence, color