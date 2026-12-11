import streamlit as st
from pathlib import Path

# 1. Configuración de la página (Ocultamos el menú lateral al inicio)
st.set_page_config(
    page_title="Centro IA Deportiva",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="collapsed" 
)

# 2. CSS para darle estilo moderno y centrado
st.markdown(
    """
    <style>
    .titulo-principal { text-align: center; font-size: 2.8rem; font-weight: 800; margin-bottom: 0.2rem; }
    .subtitulo { text-align: center; color: #94A3B8; margin-bottom: 3rem; font-size: 1.1rem; }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<div class="titulo-principal">🤖 Modelos Predictivos</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitulo">Selecciona tu asistente de Inteligencia Artificial.</div>', unsafe_allow_html=True)

# 3. Creación de las "Tarjetas" (Columnas con borde)
col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        # Muestra la imagen si existe, si no muestra un emoji gigante
        if Path("Logo de stephy.png").is_file():
            st.image("Logo de stephy.png", use_container_width=True)
        else:
            st.markdown("<h1 style='text-align: center; font-size: 4rem;'>🏀</h1>", unsafe_allow_html=True)
        
        st.markdown("### NBA AI Stephy")
        st.caption("Proyecciones de baloncesto, hándicaps, puntajes totales y bajas médicas.")
        st.write("") # Espacio
        # Botón dinámico que te lleva directo a la página de la NBA
        st.page_link("pages/1_NBA.py", label="Abrir Stephy", icon="🏀", use_container_width=True)

with col2:
    with st.container(border=True):
        if Path("Logo de cristina.png").is_file():
            st.image("Logo de cristina.png", use_container_width=True)
        else:
            st.markdown("<h1 style='text-align: center; font-size: 4rem;'>🏈</h1>", unsafe_allow_html=True)
            
        st.markdown("### NFL AI Cristina")
        st.caption("Simulador con análisis de clima, techo y ausencias críticas de Quarterbacks.")
        st.write("") # Espacio
        # Botón dinámico que te lleva directo a la página de la NFL
        st.page_link("pages/2_NFL.py", label="Abrir Cristina", icon="🏈", use_container_width=True)

st.divider()
st.info("💡 Sistemas en línea y listos para ejecutar simulaciones.")
