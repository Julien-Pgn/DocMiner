Extraction et classification de documents
==============================

Ce dépôt contient les outils et notebooks pour l'extraction et la classification de documents. Ce projet a été developpé par Thomas Selliez-Vandernotte, Jules Robin, Nicolas Blimmond et Julien Pigeon lors de leur formation Data Scientist chez Data Scientest x PSL-Mines



## Téléchargement des données

**Lien de téléchargement des données** : [rvl-cdip sur Hugging Face](https://huggingface.co/datasets/aharley/rvl_cdip/tree/main/data)

- Télécharger le dossier nommé `rvl-cdip.tar.gz`
- Déziper et transférer le dossier nommé `rvl-cdip` dans le dossier `data` du dépôt.

## Téléchargement des modèles

Les modèles et leurs poids après entrainemenrs étant supérieurs à 25 Mb nous les avons stockés dans un dossier Google drive pour etre téléchargés. 
**Lien de téléchargement des modèles (VGG16 + CRNN from scratch)** : [modèles](https://drive.google.com/drive/folders/1DGULIfB77Shh8x0PMs5fRNzB0-vb4K1n)

Project Organization
------------

    ├── LICENSE
    ├── README.md                <- Description générale du projet.
    │
    ├── data                     <- Télécharger les données comme décrit plus haut (trop lourd pour etre stocké sur GitHub)
    │   ├── rvl-cdip             <- Sous dossier contenant toutes les images de Harley et al., 2015
    │   ├── ocr                  <- Sous dossier contenant toutes les images et leur crop pour le notebook 04_OCR.ipynb
    │
    ├── notebooks                <- Notebooks Jupyter pour l'analyse et le développement.
    │   ├── 01_preprocessing.ipynb          <- Création du dataset RVL-CDIP et visualisation des données.
    │   ├── 02_training_CNN_VGG16.ipynb     <- Création des datasets train/val/test et entraînement VGG16 pour la classification.
    │   ├── 03_evaluation.ipynb             <- Évaluation des modèles VGG16 sur le jeu de test avec métriques de performance.
    │   └── 04_OCR.ipynb                    <- Branchement au dataset OCR, dataframes filtrés, visualisation, extraction et encodage des caractères, assemblage CRNN + wrapper CTC, générateur Keras, entraînements avec callbacks puis fine-tuning, évaluation CER/WER avec graphiques.
    │
    ├── Opensource               <- Modules et application Streamlit.
    │   ├── README.md            <- Synthèse des modules Streamlit, TrOCR, Donut, EasyOCR et composants prêts à l’emploi.
    │   │
    │   ├── Application           <- Code source de l'application Streamlit.
    │   │   ├── accueil.py        <- Point d’entrée Streamlit gérant la navigation et l’upload.
    │   │   ├── Classification.py <- Interface de classification de documents.
    │   │   ├── OCR.py            <- Interface d’extraction de texte via le pipeline OCR interne.
    │   │   ├── Display.py        <- Visualisation des images, annotations et résultats.
    │   │   └── Download.py       <- Export du texte extrait et des images annotées.
    │   │
    │   ├── Context              <- Scripts de parsing et traitement du contexte textuel.
    │   │   ├── parse_regions_with_text.py <- Parsing des annotations XML et extraction des régions avec texte.
    │   │   └── textCNN.py                <- Préparation des données, entraînement et évaluation du modèle TextCNN sur le contexte textuel.
    │   │
    │   ├── Evaluation                    <- Évaluation globale des pipelines.
    │   │   └── Global_evaluation.py      <- Évaluation globale des pipelines OCR et classification (EasyOCR, YOLO, TrOCR, Donut).
    │   │
    │   ├── TrOCR                         <- Scripts liés à TrOCR.
    │   │   ├── TROCR.py                  <- Script d’inférence TrOCR sur les lignes de texte.
    │   │   │
    │   │   └── Bounding Boxes            <- Détection et reconnaissance de lignes de texte.
    │   │       ├── model.py              <- Gestion et entraînement du détecteur de lignes YOLO.
    │   │       ├── pipeline.py           <- Pipeline de détection de lignes et reconnaissance TrOCR avec visualisation.
    │   │       │
    │   │       └── Group                 <- Variante groupée du détecteur de lignes YOLO.
    │   │           ├── model.py
    │   │           └── pipeline.py
    │   │
    │   └── src                          <- Code source utilitaire.
    │       └── Utils
    │           ├── model.py             <- Wrapper du détecteur de lignes basé sur YOLO.
    │           ├── textCNN.py           <- Architecture TextCNN utilisée pour la classification des lignes.
    │           ├── BB_OCR.py            <- Pipeline OCR complet combinant détection de lignes et reconnaissance TrOCR.
    │           └── Categorie.py         <- Gestion des catégories et scoring du classifieur texte.
    │
    ├── output                           <- Dossiers de sortie ou fichiers générés.
    │
    └── requirements.txt                 <- Dépendances nécessaires aux notebooks et scripts.

--------
