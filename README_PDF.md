# Documentation Technique : Système OCR par Machines à Vecteurs de Support (SVM)

## 1. Introduction
Ce projet implémente un système de Reconnaissance Optique de Caractères (OCR) performant, spécialisé dans la détection de caractères alphanumériques (0-9, A-Z). L'architecture repose sur une approche de **Machine Learning supervisé**, utilisant l'algorithme des **Machines à Vecteurs de Support (SVM)** pour la classification multi-classes. Contrairement aux approches classiques utilisant des datasets pré-existants (comme MNIST), ce projet met l'accent sur une **collecte de données manuelle et interactive**, permettant un apprentissage sur-mesure.

## 2. Fondements Théoriques : Le Modèle SVM
L'algorithme choisi pour ce projet est le **SVM (Support Vector Machine)**, un classifieur linéaire robuste dont le but est de trouver l'hyperplan optimal séparant les données de différentes classes avec une marge maximale.

### 2.1 Noyau RBF (Radial Basis Function)
Étant donné que les images de caractères sont rarement séparables de manière linéaire dans l'espace d'origine, nous utilisons une fonction de noyau (**Kernel Trick**). Le noyau **RBF (Gaussien)** est appliqué pour projeter les données dans un espace de dimension supérieure :
$$K(x, x') = \exp(-\gamma ||x - x'||^2)$$
Cela permet de capturer les relations non-linéaires complexes entre les pixels des caractères manuscrits.

### 2.2 Stratégie Multi-classes : One-vs-One
Le SVM étant nativement binaire, nous utilisons la stratégie **One-vs-One (OvO)** pour gérer les 36 classes (0-9 et A-Z). Le système entraîne $k(k-1)/2$ classifieurs (soit 630 paires pour 36 classes) et utilise un système de vote majoritaire pour déterminer la classe finale.

---

## 3. Pipeline de Traitement de l'Image (OCR)
Avant qu'un caractère ne soit classé par le SVM, il passe par une chaîne de prétraitement rigoureuse pour garantir l'homogénéité des données d'entrée.

### Étape 1 : Segmentation (Multi-caractères)
Si l'image contient un mot ou une phrase, elle est segmentée en caractères individuels en détectant les boîtes de délimitation (**Bounding Boxes**) autour des zones de pixels noirs.

### Étape 2 : Normalisation et Redimensionnement
Chaque caractère est redimensionné en une grille de **28x28 pixels**. Ce format a été choisi par souci de cohérence avec les standards de l'état de l'art, tout en étant alimenté par nos propres échantillons capturés via l'interface.

### Étape 3 : Binarisation et Vectorisation
L'image est convertie en niveaux de gris, puis binarisée (noir et blanc). Chaque pixel est ensuite normalisé (valeur entre 0.0 et 1.0). Le vecteur de caractéristiques final est un tableau de **784 dimensions** ($28 \times 28$).

---

## 4. Architecture de l'Implémentation

### 4.1 Collecte de Données Manuelle
L'une des forces de cette implémentation est la **gestion interactive du dataset**. L'utilisateur peut :
- Dessiner ou importer des caractères.
- Étiqueter manuellement chaque image (Labeling).
- Enrichir le dataset en temps réel pour corriger les erreurs de prédiction du modèle.

### 4.2 Backend (Java / Spring Boot)
Le cœur logique est structuré en services modulaires :
- **`SVMClassifier.java`** : Interface avec la bibliothèque `libsvm`. Gère l'entraînement et la sauvegarde binaire du modèle.
- **`OcrService.java`** : Orchestrateur principal. Il stocke dynamiquement les échantillons manuels et coordonne les prédictions.
- **`ImagePreprocessingService.java`** : Utilise `java.awt` pour transformer l'image brute en vecteur de caractéristiques.

### 4.3 Frontend (React / Analytique)
L'interface utilisateur permet de superviser le cycle de vie du modèle de manière intuitive, de l'ajout d'échantillons à l'audit final.

---

## 5. Évaluation des Performances
La qualité du modèle est mesurée sur le jeu de données collecté manuellement. Le système génère :
1.  **Précision (Accuracy)** : Taux de réussite global.
2.  **Rappel (Recall)** : Capacité du modèle à ne pas oublier une classe spécifique.
3.  **Matrice de Confusion** : Un outil crucial pour identifier les ambiguïtés entre caractères (ex: 'S' et '5' ou 'B' et '8').

---

## 6. Conclusion
Cette implémentation démontre qu'un système OCR peut être construit efficacement sans dépendre exclusivement de datasets externes massifs. En utilisant des **SVM avec noyau RBF** et une approche centrée sur l'utilisateur pour la collecte de données, nous obtenons un outil d'apprentissage automatique agile et performant.

---
*Ce document a été généré pour servir de base académique à l'explication du projet OCR SVM dans le cadre d'un cours de Machine Learning.*
