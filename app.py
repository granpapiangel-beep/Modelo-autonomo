import streamlit as st

# 1. Configuración de la página principal
st.set_page_config(
    page_title="Panel Stephy AI",
    page_icon="🤖",
    layout="centered"
)

# 2. Título y diseño de la portada
st.title("🤖 Centro de Predicciones Stephy")
st.markdown("---")

st.markdown("""
### ¡Bienvenido a tu panel de análisis predictivo!

Este es tu centro de control de inteligencia artificial para apuestas deportivas. El sistema está conectado a las APIs en tiempo real para procesar simulaciones de Monte Carlo.

👈 **Abre el menú lateral a la izquierda para seleccionar tu modelo:**

*   🏀 **NBA AI Stephy:** Proyecciones de baloncesto, hándicaps, puntajes totales y cruce de lesiones.
*   🏈 **NFL AI Stephy:** Simulador de fútbol americano con análisis de viento, estadios techados y números clave (3 y 7).

""")

# 3. Mensaje de estado
st.info("Sistemas en línea y listos para ejecutar simulaciones.")
