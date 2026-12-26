## Cahier des charges — sujet 17
Le sujet demande prétraitement, détection, reconnaissance, CER, WER, F-mesure et temps par page; étude avec/sans redressement et binarisation, analyse des erreurs, rapport de six pages. Les extensions demandées par l'étudiant sont intégrées au code : tableaux, manuscrits, post-correction.

| Composant | Implémentation | État |
|---|---|---|
| OpenCV / Tesseract | core.py / engines.py | 100 essais synthétiques réalisés |
| EasyOCR, PaddleOCR, TrOCR | engines.py | intégrés, à exécuter |
| MATLAB : ocr, detectTextCRAFT, imbinarize, imrotate | matlab/ocr_file.m | intégré, à exécuter |
| ICDAR, IAM, FUNSD, personnel | prepare_datasets.py | importateurs; données externes à récupérer |
| CER/WER, S/D/I, F1, temps | core.py / benchmark.py | testé sur Tesseract |
| Tableaux, correction, manuscrits | engines.py / app.py | intégrés, à valider |
| Interface et dashboard | app.py | code écrit, exécution à valider |

### Protocole
Comparer les quatre variantes sur les mêmes images, avec paramètres fixes. Les CER/WER sont des distances d'édition normalisées par la longueur du texte de référence en caractères/mots. Le F1 utilise un appariement unique des rectangles avec IoU ≥ 0,5. Ne pas comparer mots et lignes. Le temps mur inclut les coûts de démarrage; le temps interne ne les inclut pas systématiquement. Observer les erreurs liées au flou, à l'inclinaison et à l'ordre de lecture. Conserver les échecs dans le CSV, sans inventer de mesures.

### Références
- [Sujet 17 — document de cours fourni, pages 14–15](../README.md)
- [Tesseract](https://github.com/tesseract-ocr/tesseract), [EasyOCR](https://github.com/JaidedAI/EasyOCR), [OpenCV](https://docs.opencv.org/)
- [PaddleOCR 3.3](https://www.paddleocr.ai/v3.3.0/en/quick_start.html), [PP-StructureV3](https://www.paddleocr.ai/v3.3.0/en/version3.x/pipeline_usage/PP-StructureV3.html)
- [TrOCR](https://huggingface.co/microsoft/trocr-base-handwritten), [FLAN-T5](https://huggingface.co/google/flan-t5-base)
- [MATLAB CRAFT + OCR](https://www.mathworks.com/help/vision/ug/recognize-text-using-craft-model-and-ocr.html)
- [ICDAR 2015](https://rrc.cvc.uab.es/?ch=4), [IAM](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database), [FUNSD](https://guillaumejaume.github.io/FUNSD/)
