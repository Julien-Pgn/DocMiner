# Application OCR & Classification de Documents

Système complet de reconnaissance optique de caractères (OCR) et de classification de documents qui combine la détection de texte, la reconnaissance de texte et l'analyse de documents.

---

## 📁 Structure du Projet

### **Application/** - Application Web Streamlit
Interface utilisateur pour l'OCR et la classification de documents.

- **`accueuil.py`** - Point d'entrée principal. Gère la navigation entre les modules et l'upload d'images.
- **`Classification.py`** - Module de classification. Classe les documents dans des catégories prédéfinies.
- **`OCR.py`** - Module d'extraction de texte. Détecte et reconnaît le texte dans les images.
- **`Display.py`** - Module de visualisation. Affiche les résultats d'OCR et les images traitées.
- **`Download.py`** - Module de téléchargement. Exporte le texte extrait et les images annotées.

**Fichiers de support :**
- **`src/BB_OCR.py`** - Pipeline OCR complet combinant détection et reconnaissance de texte.
- **`src/Categorie.py`** - Gestion des catégories de documents et logique de classification.
- **`src/Utils/model.py`** & **`textCNN.py`** - Wrapper du détecteur de lignes de texte et modèle CNN.

---

### **TrOCR/** - Moteur de Reconnaissance de Texte
Reconnaissance de texte manuscrit et imprimé via le modèle TrOCR de Hugging Face.

- **`TROCR.py`** - Script d'inférence TrOCR. Extrait le texte des lignes de texte individuelles.

**Ressources de modèle :**
- `trocr-base-printed/` - Modèle TrOCR optimisé pour documents imprimés
- `trocr-base-handwritten/` - Modèle TrOCR pour texte manuscrit
- **`Bounding Boxes/`** - Modèles de détection de lignes de texte basés sur YOLOv8

---

### **Donut/** - Modèle de Compréhension de Documents
Approche alternative utilisant Donut (Document Understanding Transformer).

- **`donut_infer.py`** - Script d'inférence du modèle Donut. Effectue l'OCR et l'analyse de documents avec sortie structurée en JSON.

**Ressources de modèle :**
- `donut-base/` - Modèle Donut pré-entraîné avec configuration du tokenizer

---

### **EasyOCR/** - Moteur OCR Alternatif
Implémentation OCR alternative utilisant la bibliothèque EasyOCR.

- **`EasyOCR.py`** - Interface OCR simplifiée pour extraction rapide de texte.

---

### **Finished_product/** - Composants Prêts pour la Production
Versions optimisées des composants principaux.

- **`BB_OCR.py`** - Pipeline OCR optimisé
- **`Categorie.py`** - Logique de classification finale
- **`Utils/`** - Utilitaires et modèle CNN

---

### **Context/** - Préparation des Données et Entraînement
Utilitaires pour la préparation des données et l'entraînement des modèles.

- **`textCNN.py`** - Architecture CNN pour classification de texte
- **`parse_regions_with_text.py`** - Parse les régions de documents avec texte pour l'entraînement
- **`Results/`** - Modèles TextCNN entraînés avec vocabulaire et étiquettes

---

### **Evaluation/** - Framework d'Évaluation
Outils d'évaluation et de benchmarking des modèles.

- **`Global_evaluation.py`** - Évalue la précision de l'OCR et de la classification avec métriques détaillées.