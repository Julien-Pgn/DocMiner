import streamlit as st

import pandas as pd
from pathlib import Path
import io
from PIL import Image
import tempfile

def show_download():
    st.title("⬇️ Module de téléchargement")
    st.write("Téléchargez vos résultats traités et les données extraites.")
    
    st.subheader("Téléchargements disponibles")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        raw_text = st.session_state.get("ocr_results", None)
        st.download_button(
            label="Télécharger le texte extrait brut",
            data="\n".join(raw_text["full_text"]) if raw_text and "full_text" in raw_text else "",
            file_name="texte_extrait_brut.txt",
            mime="text/plain"
        )
    
    with col2:
        annotated_image = st.session_state.get("ocr_image")
        if annotated_image:
            buf = io.BytesIO()
            annotated_image.save(buf, format="PNG")  # or "JPEG"
            buf.seek(0)
            st.download_button(
                label="Télécharger l'image annotée",
                data=buf,
                file_name="image_annotée.png",
                mime="image/png",
            )
    
    with col3:
        ocr_results = st.session_state.get("ocr_results", None)
        df = pd.DataFrame()
        if ocr_results and "indexed_text" in ocr_results:
            indexed_text = ocr_results["indexed_text"]
            zone_data = []
            for zone, details in indexed_text.items():
                zone_entry = {
                    "Étiquette Prédite": details.get("predicted_label", ""),
                    # "ID Prédit": details.get("predicted_id", ""),
                    "Texte Extrait": " | ".join(details.get("text", [])), 
                    "Zone": zone,
                }
                zone_data.append(zone_entry)
            df = pd.DataFrame(zone_data)
        csv_data = df.to_csv().encode('utf-8')
        st.download_button(
            label="Télécharger le texte formaté en CSV",
            data=csv_data,
            file_name="texte_formaté_extrait.csv",
            mime="text/csv"
        )
    

