import tensorflow as tf
import numpy as np
from PIL import Image
from keras.applications.mobilenet_v2 import preprocess_input
from .base_model import BaseFoodModel

class MobileNetFoodModel(BaseFoodModel):
    def _load_model(self):
        return tf.keras.models.load_model(self.model_path)

    def preprocess(self, image: Image.Image) -> np.ndarray:
        img = image.resize((224, 224))
        x = np.array(img, dtype=np.float32)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)
        return x

    def predict(self, image: Image.Image):
        processed_img = self.preprocess(image)
        raw_pred = self.model.predict(processed_img, verbose=0)
        return self.get_readable_result(raw_pred[0][0])