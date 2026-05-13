import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from models.model_factory import FoodModelFactory

st.sidebar.header("Настройка системы")
available_models = FoodModelFactory.get_available_models()

selected_name = st.sidebar.selectbox(
    "Выберите нейросеть:",
    options=available_models
)

@st.cache_resource
def get_cached_model(name):
    return FoodModelFactory.get_model(name)

try:
    food_classifier = get_cached_model(selected_name)
except Exception as e:
    st.error(f"Ошибка при инициализации модели: {e}")
    st.stop()

def load_image():
    uploaded_file = st.sidebar.file_uploader("Выберите изображение", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, width='stretch')
            return image
        except Exception as e:
            st.error(f"Ошибка загрузки изображения: {e}")
            return None
    return None


st.title("Еда / не еда")
image = load_image()

if st.sidebar.button("Анализировать изображение"):
    if image is None:
        st.warning("Пожалуйста, загрузите изображение перед анализом.")
    else:
        label, confidence, color = food_classifier.predict(image)
        st.markdown(f"### Результат: **{label}**")
        st.markdown(f"""
        <style>
            div[data-testid="stProgress"] > div > div > div > div {{
                background-color: {color} !important;
            }}
        </style>
        """, unsafe_allow_html=True)
        st.progress(confidence)
        st.markdown(f"**Уверенность:** <span style='color:{color}; font-size:1.4em'>**{confidence:.2%}**</span>", 
                    unsafe_allow_html=True)
        st.sidebar.success(f"Анализ завершён: {label} ({confidence:.2%})")
        
        
        