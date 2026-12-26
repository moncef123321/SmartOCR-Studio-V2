# SmartOCR Studio V2 | Computer Vision — sujet 17
Projet Windows 64 bits / Python 3.11, CPU par défaut. Ce ZIP contient le code, les convertisseurs de données, un jeu synthétique annoté, les résultats Tesseract mesurés, le rapport de six pages et le PowerPoint. Il ne contient pas les logiciels, les poids IA ni les archives officielles protégées par leurs conditions d'accès. Les moteurs optionnels et MATLAB n'ont pas été exécutés dans l'environnement de création du ZIP.

## 1 — Installation minimale (Windows)
1. Extraire le ZIP dans un chemin simple, par exemple `C:\Projets\SmartOCR_V2`. Ouvrir ce dossier dans VS Code.
2. Installer Python 3.11 x64 (https://www.python.org/downloads/), VS Code (https://code.visualstudio.com/) et Tesseract (https://github.com/UB-Mannheim/tesseract/wiki). Cocher les langues `fra`, `eng`, `ara` dans Tesseract. Dans VS Code, choisir Terminal > New Terminal > Command Prompt (cmd, pas PowerShell).
3. Exécuter dans le dossier du projet :
```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m streamlit run app.py
```
Ouvrir http://localhost:8501. `Ctrl+C` arrête le serveur. Le fichier `LANCER.bat` relance l'application après installation. Si Tesseract est ailleurs : `set TESSERACT_CMD=C:\chemin\tesseract.exe` (adapter), puis relancer.

## 2 — Installer les moteurs additionnels
Dans le même environnement activé, installer progressivement :
```bat
python -m pip install -r requirements-ai.txt
python -m pip install paddlepaddle==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
python -m pip install -r requirements-paddle.txt
python -m pip check
```
EasyOCR, TrOCR et FLAN-T5 téléchargent des poids au premier appel; PaddleOCR/PP-StructureV3 également. Prévoir plusieurs Go, une connexion et un PC 64 bits avec RAM suffisante. CPU lent. Si conflit OpenCV (plusieurs distributions installent cv2), réinstaller la version headless 4.11 après désinstallation des variantes concurrentes si nécessaire et vérifier `import cv2`. Les versions sont des cibles de compatibilité, pas un verrouillage validé sur Windows. Si Paddle provoque un conflit avec PyTorch, isoler les deux piles dans des environnements distincts et exécuter les benchmarks séparément; importer les CSV dans le dashboard. Pour vérifier Paddle : `python -c "import paddle; paddle.utils.run_check()"`.

## 3 — MATLAB
Installer MATLAB R2024b ou ultérieur recommandé avec Image Processing Toolbox, Computer Vision Toolbox, Deep Learning Toolbox et l'add-on **Computer Vision Toolbox Model for Text Detection**. Dans CMD (adapter le chemin à ta version) :
```bat
set MATLAB_CMD=C:\Program Files\MATLAB\R2025b\bin\matlab.exe
```
Le scanner appelle `matlab/ocr_file.m` en mode batch, utilise `imrotate`, `imbinarize`, `detectTextCRAFT`, `ocr`. Tester aussi dans MATLAB, depuis la racine du projet :
```matlab
addpath('matlab'); ocr_file('dataset/doc3_4.png','results/matlab_demo.json','Complet');
```
MATLAB et TrOCR sont configurés pour l'anglais dans cette version. Le JSON contient texte, boîtes OCR, boîtes CRAFT et temps. L'appel batch est lent; le temps interne exclut le démarrage MATLAB, le temps mur l'inclut.

## 4 — Utilisation de l'application
- Accueil : présentation et exemple. Scanner : sélectionner « Exemple synthétique », `doc0_4.png` (français incliné), Tesseract, Original et Complet. Coller la référence `dataset/ref0.txt`, sélectionner Inclinée, lancer. Comparer texte et boîtes, télécharger TXT.
- Prétraitement : choisir le pipeline, contraste CLAHE, agrandissement, exporter PNG. Une hauteur de caractère d'environ 30 px est indicative; zoomer pour vérifier. L'agrandissement ne restaure pas des détails perdus.
- Scanner : tester EasyOCR/PaddleOCR après installation; pour MATLAB choisir English et `doc3_4.png`. Tesseract PSM 3 pour mise en page complexe, 7 pour une ligne. Le dictionnaire facultatif `docs/user_words.txt` peut être adapté.
- Manuscrits : importer une ligne IAM en anglais, ajuster le recadrage, lancer TrOCR, coller sa transcription exacte. TrOCR imprimé est également accessible dans Scanner (ligne anglaise unique, PSM 7).
- Tableaux : importer `dataset/table_demo.png` ou une facture non sensible; lancer PP-StructureV3, examiner les cellules, exporter CSV. Les tableaux ne sont pas garantis sur toutes les mises en page.
- Correction : reprendre un texte reconnu, demander la correction locale FLAN-T5 et vérifier manuellement le sens et les chiffres. Comparer CER/WER si référence disponible; privilégier l'anglais. Ne jamais remplacer le texte original sans validation.
- Dashboard : choisir le benchmark livré, filtrer source/condition, comparer CER/WER/F1/temps, exporter CSV. L'historique des scans est en mémoire; sauvegarder avant fermeture.

## 5 — Datasets officiels et réels (obligatoire pour finaliser)
Lire les licences et télécharger depuis les sites officiels. Décompresser les archives dans les dossiers ci-dessous. Aucun fichier officiel n'est redistribué ici.
- ICDAR 2015 Challenge 4 : https://rrc.cvc.uab.es/?ch=4 — images et GT de localisation/transcription (p. ex. test images + Challenge4_Test_Task4_GT). Placer images et `gt_img_*.txt` sous `external/ICDAR/`. Le convertisseur ignore les pages contenant `###` pour éviter de compter des régions non évaluables.
- IAM : https://fki.tic.heia-fr.ch/databases/download-the-iam-handwriting-database — `lines.tgz` et `ascii.tgz`/`lines.txt`, extraits sous `external/IAM/`. Le convertisseur conserve les lignes `ok`. Utiliser un sous-ensemble de test documenté; pas d'entraînement dans ce projet.
- FUNSD : https://guillaumejaume.github.io/FUNSD/download/ — archive `dataset.zip`, extraire sous `external/FUNSD/`, utiliser idéalement `testing_data` comme racine (dossiers `images`, `annotations`).
- Personnel : dans `external/Personal/`, mettre 20–30 photos non confidentielles et pour chaque `photo.jpg` créer `photo.txt` (transcription exacte), éventuellement `photo.json` contenant les rectangles de mots `[x1,y1,x2,y2]` en pixels. Inclure flou, faible éclairage, inclinaison, tableaux, colonnes et texte petit.
```bat
python prepare_datasets.py icdar external/ICDAR --limit 30
python prepare_datasets.py iam external/IAM --limit 30
python prepare_datasets.py funsd external/FUNSD/dataset/testing_data --limit 30
python prepare_datasets.py personal external/Personal --limit 30 --language Français
```
Adapter le chemin FUNSD à l'arborescence extraite. Les manifests sont créés dans `dataset/icdar`, `dataset/iam`, etc. Les références ICDAR/FUNSD suivent l'ordre des annotations; le CER/WER page peut aussi pénaliser l'ordre de lecture. Les boîtes ICDAR sont ramenées à des rectangles englobants; le F1 obtenu n'est pas le score officiel polygonal ICDAR.

## 6 — Expériences
Les 25 images synthétiques (5 documents × 5 qualités) et leurs annotations sont déjà incluses. Régénérer avec `python generate_dataset.py`. Les conditions : normale, floue, sombre, bruitée, inclinée. Rejouer :
```bat
python benchmark.py --engines Tesseract --output results/benchmark_tesseract_local.csv
python benchmark.py --manifest dataset/icdar/manifest.csv --engines Tesseract EasyOCR PaddleOCR MATLAB --output results/icdar.csv
python benchmark.py --manifest dataset/iam/manifest.csv --engines Tesseract EasyOCR PaddleOCR TrOCR MATLAB --output results/iam.csv
python benchmark.py --manifest dataset/funsd/manifest.csv --engines Tesseract EasyOCR PaddleOCR MATLAB --output results/funsd.csv
python benchmark.py --manifest dataset/personal/manifest.csv --engines Tesseract EasyOCR PaddleOCR --output results/personal.csv
python benchmark.py --manifest dataset/iam/manifest.csv --engines TrOCR --modes Original --limit 5 --correction --output results/correction.csv
```
Pour un premier essai, ajouter `--limit 1 --modes Original`. Les lignes `error` et `skipped` ne sont jamais présentées comme des résultats. F1 calculé à IoU≥0,5 seulement si annotations et sorties sont de même granularité (mots). EasyOCR/PaddleOCR produisent des régions parfois de plusieurs mots; TrOCR ne détecte pas; F1 non comparable laissé vide. MATLAB fournit les boîtes CRAFT et OCR, seules les boîtes OCR mot sont utilisées pour F1; vérifier l'alignement réel. CER/WER sont sensibles à l'ordre de lecture; normalisation Unicode NFC et espaces seulement. S/D/I et temps sont enregistrés. Comparer les quatre modes sur les mêmes images. Ne pas mélanger des résultats de datasets différents pour classer les moteurs. Le temps interne exclut le chargement initial des modèles; le temps mur l'inclut.

## 7 — Livrables et soutenance
`docs/Rapport_SmartOCR.pdf` (6 pages) et `docs/Presentation_SmartOCR.pptx` (15 diapositives) sont des versions de travail avec résultats synthétiques mesurés. Avant dépôt, ajouter les résultats des datasets réels, des captures de l'interface exécutée sur ton PC, ton nom et l'encadrant; remplacer les limites par les constats réellement testés. `docs/methodologie.md` donne les références et la matrice de couverture. La validation complète dépend des installations externes.
