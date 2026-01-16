Extraction et classification de documents.

Principaux fichiers et dossiers :
- [notebooks/01_preprocessing.ipynb](notebooks/01_preprocessing.ipynb) : création du dataset RVL-CDIP et visualisation des données.
- [notebooks/02_training_CNN_VGG16.ipynb](notebooks/02_training_CNN_VGG16.ipynb) : création des datasets train/val/test et entraînement VGG16 pour la classification.
- [notebooks/03_evaluation.ipynb](notebooks/03_evaluation.ipynb) : évaluation des modèles VGG16 sur le jeu de test avec métriques de performance.
- [notebooks/04_OCR.ipynb](notebooks/04_OCR.ipynb) : branchement au dataset OCR, dataframes filtrés, visualisation, extraction et encodage des caractères, assemblage CRNN + wrapper CTC, générateur Keras, entraînements avec callbacks puis fine-tuning, évaluation CER/WER avec graphiques.
- [Opensource/README.md](Opensource/README.md) : synthèse des modules Streamlit, TrOCR, Donut, EasyOCR et composants prêts à l’emploi.
- [Opensource/Application/accueuil.py](Opensource/Application/accueuil.py) : point d’entrée Streamlit gérant la navigation et l’upload.
- [Opensource/Application/Classification.py](Opensource/Application/Classification.py) : interface de classification de documents.
- [Opensource/Application/OCR.py](Opensource/Application/OCR.py) : interface d’extraction de texte via le pipeline OCR interne.
- [Opensource/Application/Display.py](Opensource/Application/Display.py) : visualisation des images, annotations et résultats.
- [Opensource/Application/Download.py](Opensource/Application/Download.py) : export du texte extrait et des images annotées.
- [Opensource/Application/src/BB_OCR.py](Opensource/Application/src/BB_OCR.py) : pipeline OCR complet combinant détection de lignes et reconnaissance TrOCR.
- [Opensource/Application/src/Categorie.py](Opensource/Application/src/Categorie.py) : gestion des catégories et scoring du classifieur texte.
- [Opensource/Application/src/Utils/model.py](Opensource/Application/src/Utils/model.py) : wrapper du détecteur de lignes basé sur YOLO.
- [Opensource/Application/src/Utils/textCNN.py](Opensource/Application/src/Utils/textCNN.py) : architecture TextCNN utilisée pour la classification des lignes.
- [Opensource/Context/parse_regions_with_text.py](Opensource/Context/parse_regions_with_text.py) : parsing des annotations XML et extraction des régions avec texte.
- [Opensource/Context/textCNN.py](Opensource/Context/textCNN.py) : préparation des données, entraînement et évaluation du modèle TextCNN sur le contexte textuel.
- [Opensource/Evaluation/Global_evaluation.py](Opensource/Evaluation/Global_evaluation.py) : évaluation globale des pipelines OCR et classification (EasyOCR, YOLO, TrOCR, Donut).
- [Opensource/TrOCR/TROCR.py](Opensource/TrOCR/TROCR.py) : script d’inférence TrOCR sur les lignes de texte.
- [Opensource/TrOCR/Bounding Boxes/model.py](Opensource/TrOCR/Bounding%20Boxes/model.py) : gestion et entraînement du détecteur de lignes YOLO.
- [Opensource/TrOCR/Bounding Boxes/pipeline.py](Opensource/TrOCR/Bounding%20Boxes/pipeline.py) : pipeline de détection de lignes et reconnaissance TrOCR avec visualisation.
- [Opensource/TrOCR/Bounding Boxes/Group/model.py](Opensource/TrOCR/Bounding%20Boxes/Group/model.py) : variante groupée du détecteur de lignes YOLO.
- [Opensource/TrOCR/Bounding Boxes/Group/pipeline.py](Opensource/TrOCR/Bounding%20Boxes/Group/pipeline.py) : pipeline groupé de détection et OCR pour traitement par lots.
- [output](output) : dossiers de sortie ou fichiers générés.
- [requirements.txt](requirements.txt) : dépendances nécessaires aux notebooks et scripts.
- [LICENSE](LICENSE) : licence du projet.
