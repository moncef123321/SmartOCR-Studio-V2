# SmartOCR Studio V2 — Projet Computer Vision, sujet 17
SUPMTI • Année universitaire 2026–2027
Ayoub Benyane et Moncef El Madi — Encadrant : Omari Mounir

## Livrables
- `docs/Rapport_SmartOCR_Studio_V2.pdf` : rapport détaillé, résultats et annexes techniques.
- `docs/Presentation_SmartOCR_17_slides.pptx` : présentation de 17 slides avec commentaires.
- `app.py`, `core.py`, `engines.py` : application et traitements Python d’origine.
- `demo_ocr_R2018a.m` : démonstration MATLAB compatible R2018a, angle manuel.
- `dataset/` : 25 images synthétiques annotées et six documents personnels avec références.
- `results/benchmark_{funsd,icdar,iam,personal}.csv` : les 536 essais historiques (360 + 60 + 80 + 36).
- `tests/`, `benchmark.py`, `prepare_datasets.py` et `generate_dataset.py` : tests et reproductibilité.

## Installation Windows — démarrage par double clic
1. Extraire **tout** le ZIP. Installer Python 3.12 64 bits si absent ([Python pour Windows](https://www.python.org/downloads/windows/)).
2. Installer également Tesseract OCR si absent ([guide officiel](https://tesseract-ocr.github.io/tessdoc/Installation.html)), avec les langues `eng`, `fra`, `ara`. Le code recherche Tesseract dans PATH ou `C:\Program Files\Tesseract-OCR\tesseract.exe` ; sinon définir `TESSERACT_CMD` avec le chemin complet de l'exécutable.
3. Double-cliquer sur **INSTALLER.bat** : création de `.venv`, installation des dépendances principales, EasyOCR, TrOCR, PaddlePaddle CPU et PaddleOCR avec `doc-parser`, puis vérifications des imports et tests unitaires. Connexion Internet nécessaire. Ce script ne réinstalle pas Python ni MATLAB.
4. Double-cliquer sur **LANCER.bat** : ouverture de Streamlit dans le navigateur. Si nécessaire, ouvrir http://localhost:8501. Garder la console ouverte ; Ctrl+C arrête le serveur.

### Compatibilité et dépannage
Le fichier `constraints-windows.txt` fixe NumPy 1.26.4, PyArrow 20.0.0 et PaddlePaddle 3.2.0 ; les variantes OpenCV restent sous 4.12. Ces choix visent les incompatibilités rencontrées lors du transfert du projet. Voir la [documentation PyArrow 20](https://arrow.apache.org/docs/20.0/python/install.html) et la [documentation PaddleOCR 3.3](https://www.paddleocr.ai/v3.3.0/en/quick_start.html).
Si le script échoue, conserver le message d'erreur affiché ; ne pas mettre NumPy à jour indépendamment. Si `.venv` contient une autre version de Python, le renommer avant de relancer l'installation. Le script ne supprime pas les données.

Les poids EasyOCR, PaddleOCR, TrOCR, PPStructureV3 et FLAN-T5 sont téléchargés à leur première utilisation ; l'installation ne garantit pas leur disponibilité hors connexion. Prévoir de l'espace disque et une connexion Internet. TrOCR traite une seule ligne anglaise, et non une page entière. Le Dashboard lit directement les CSV fournis.

Les scripts Windows ont été préparés à partir des versions utilisées sur le second PC ; leur exécution intégrale sur un PC vierge n'a pas été testée ici. Les imports sont vérifiés par l'installateur, mais il reste nécessaire de tester chaque moteur et modèle sur la machine du destinataire. Les logiciels externes, licences MATLAB et poids IA ne sont pas inclus.

## Démonstration MATLAB R2018a
Ouvrir la racine du projet dans MATLAB R2018a avec Image Processing Toolbox et Computer Vision Toolbox. Exécuter `demo_ocr_R2018a`, choisir `dataset/doc3_4.png`, saisir `-9` et valider. Montrer les quatre configurations, puis le texte dans Command Window. Les temps varient selon la machine. Le fichier `matlab/ocr_file.m` est une intégration optionnelle distincte pour MATLAB récent avec detectTextCRAFT ; il n'est pas compatible R2018a. Ne pas choisir le moteur MATLAB dans Streamlit avec R2018a ; utiliser le script autonome.

## Démonstration de l'application
1. Prétraitement > Exemple synthétique > doc3_4.png > Complet, agrandissement 1, CLAHE désactivé.
2. Scanner & comparaison > même image, English, Tesseract (et PaddleOCR si installé), modes Original/Complet, PSM 6, texte exact de `dataset/ref3.txt`. Lancer la reconnaissance.
3. Dashboard > Benchmark fourni > `benchmark_iam.csv` ou `benchmark_personal.csv`. Les CSV historiques sont consultables sans recalculer les 536 essais.

## Rejouer les essais
```powershell
.\.venv\Scripts\python.exe benchmark.py --engines Tesseract --limit 1 --output results/test_local.csv
.\.venv\Scripts\python.exe benchmark.py --manifest dataset/personal/manifest.csv --engines Tesseract EasyOCR PaddleOCR --modes Original Complet --output results/personal_local.csv
```
Les images et annotations officielles FUNSD, ICDAR et IAM ne sont pas présentes dans les fichiers récupérés et ne sont pas redistribuées. Pour rejouer leurs essais, obtenir les archives officielles selon leurs conditions d'accès et utiliser `prepare_datasets.py` : voir `docs/README_version_initiale.md`, sections 5 et 6. Le rapport et les CSV fournis permettent l'analyse des essais historiques sans ces archives. La liste des identifiants d'origine des sous-échantillons officiels n'a pas été conservée dans les CSV (noms locaux 0000.png, etc.) ; une reproduction exacte de ces sous-échantillons doit être vérifiée avec les données du PC initial. Le manifest personnel livré reprend les six langues/types des CSV, plutôt que le paramètre de langue unique du convertisseur initial.

## Contrôles du dossier de dépôt
Cinq tests unitaires de core.py exécutés avec succès lors de l'assemblage. Les CSV ont été contrôlés (536 lignes, statut ok), les six transcriptions personnelles concordent avec les références CSV et la présentation contient 17 diapositives. Les installations complètes de tous les moteurs IA et MATLAB ne sont pas retestées dans l'environnement d'assemblage. Les résultats MATLAB du rapport proviennent de la démonstration sur le PC des étudiants. Voir le rapport pour les limites de l'étude.

Test complémentaire lors de l’assemblage : benchmark Tesseract sur doc0_0.png, Original et Complet, deux lignes de statut ok et CER/WER de 0 pour cette image. Streamlit et les moteurs IA optionnels n’ont pas été exécutés dans cet environnement.
