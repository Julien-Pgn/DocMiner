import streamlit as st

import pandas as pd

def show_display():
    st.title("🖼️ Visualisation")
    st.write("Visualisez vos résultats d'OCR et de classification.")
    
    # Display options
    st.subheader("Options d'affichage")
    
    col1, col2 = st.columns(2)
    
    with col1:
        view_type = st.radio(
            "Sélectionnez le type d'affichage :",
            ["Images", "Détails des zones", "Texte brut"]
        )
    
    with col2:
        st.info("Sélectionnez une option pour afficher les résultats")
    
    # Display based on selection
    if view_type == "Images":
        st.subheader("📸 Images traitées")
        if st.session_state.get("ocr_image", None) is None:
            st.write("Aucune image à afficher pour le moment. Exécutez d'abord l'OCR.")
        else:
            st.image(
                st.session_state.get("ocr_image", None),
                caption="Image annotée de l'OCR",
                use_container_width=True
            )
    
    elif view_type == "Texte brut":
        st.subheader("📝 Texte extrait")
        ocr_results = st.session_state.get("ocr_results", None)
        if ocr_results and "full_text" in ocr_results:
            st.text_area(
                "Texte extrait :",
                value="\n".join(ocr_results["full_text"]),
                height=200,
                disabled=True
            )
        else:
            st.write("Aucun résultat de texte à afficher pour le moment. Exécutez d'abord l'OCR.")
    
    elif view_type == "Détails des zones":
        st.subheader("📊 Détails des zones de texte")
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
            st.dataframe(df)
