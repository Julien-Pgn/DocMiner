"""
Main entry point for the OCR application with multi-page navigation.
This module handles navigation between:
- Classification Module
- OCR Module
- Display Module
- Download Module
"""
import streamlit as st
from Classification import show_classification
from OCR import show_ocr
from Display import show_display
from Download import show_download

# Set page configuration
st.set_page_config(
    page_title="Application d'OCR",
    page_icon="🔤",
    layout="wide"
)

# Initialize session state for page tracking
if "current_page" not in st.session_state:
    st.session_state.current_page = "Home"

def show_homepage():
    st.title("🔤 Application d'OCR")
    st.write("Bienvenue dans l'application d'OCR. Veuillez charger une image pour commencer.")
    uploaded_image = st.file_uploader(
        "Choisissez une image avec du texte...",
        type=["jpg", "jpeg", "png", "gif", "tif", "bmp"],
        key="home_uploader"
    )
    if uploaded_image is not None:
        st.session_state.uploaded_image = uploaded_image
        st.success("Image chargée avec succès! Allez au module OCR pour extraire le texte.")


def main():
    # Sidebar navigation
    st.sidebar.title("Navigation")
    if st.sidebar.button('🏠 Home', key='btn_home', on_click=lambda: st.session_state.update(current_page="Home")):
        st.rerun()
    if st.sidebar.button('📋 Classification', key='btn_classification', on_click=lambda: st.session_state.update(current_page="Classification")):
        st.rerun()
    if st.sidebar.button('📖 OCR', key='btn_ocr', on_click=lambda: st.session_state.update(current_page="OCR")):
        st.rerun()
    if st.sidebar.button('🖼️ Display', key='btn_display', on_click=lambda: st.session_state.update(current_page="Display")):
        st.rerun()
    if st.sidebar.button('⬇️ Download', key='btn_download', on_click=lambda: st.session_state.update(current_page="Download")):
        st.rerun()
    if st.session_state.current_page == "Home":
        show_homepage()
    elif st.session_state.current_page == "Classification":
        show_classification()
    elif st.session_state.current_page == "OCR":
        show_ocr()
    elif st.session_state.current_page == "Display":
        show_display()
    elif st.session_state.current_page == "Download":
        show_download()


if __name__ == "__main__":
    main()