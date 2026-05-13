import tensorflow as tf
import numpy as np
from PIL import Image
from .base_model import BaseFoodModel

class TFLiteConvNextModel(BaseFoodModel):
    def _load_model(self):
        interpreter = tf.lite.Interpreter(model_path=self.model_path)
        interpreter.allocate_tensors()
        
        self.input_details = interpreter.get_input_details()
        self.output_details = interpreter.get_output_details()
        
        return interpreter

    def preprocess(self, image: Image.Image) -> np.ndarray:
        img = image.resize((224, 224))
        x = np.array(img, dtype=np.float32)
        x = np.expand_dims(x, axis=0)
        return x

    def predict(self, image: Image.Image):
        input_data = self.preprocess(image)
        self.model.set_tensor(self.input_details[0]['index'], input_data)
        self.model.invoke()
        raw_pred = self.model.get_tensor(self.output_details[0]['index'])
        return self.get_readable_result(raw_pred[0][0])