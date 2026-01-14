import streamlit as st

from src import BB_OCR

@st.cache_resource
def get_ocr_model():
    """Cache the OCR model."""
    return BB_OCR.BB_OCR()

def show_ocr():
    st.title("📖 OCR Module")
    st.write("Extraction du texte à partir de l'image.")
    
    # File uploader
    uploaded_file = st.session_state.uploaded_image if "uploaded_image" in st.session_state else None
    if uploaded_file is not None:
        file_path = uploaded_file.name
        st.text("Fichier : " + file_path)
        st.image(uploaded_file, caption="Image", use_container_width=True)
        
        if st.button("Extraire le texte", key="ocr_button"):
            ocr_model = get_ocr_model()
            with st.spinner("Extracting text..."):
                full_text, indexed_text, annotated_image = ocr_model.detect_and_ocr(image=uploaded_file)
                st.session_state.ocr_results = {
                    "full_text": full_text,
                    "indexed_text": indexed_text,
                    "annotated_image": annotated_image
                }
                st.session_state.ocr_image = annotated_image
                st.success("Extraction du texte terminée !")

    else:
        st.info("👆 Téléchargez une image pour en extraire le texte.")