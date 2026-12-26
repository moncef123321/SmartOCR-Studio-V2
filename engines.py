"""Lazy loading: optional engines do not block the Tesseract baseline."""
import json, os, shutil, subprocess, tempfile, time
from pathlib import Path
from functools import lru_cache
import cv2,numpy as np,pytesseract
from PIL import Image
from core import LANG,rect
ROOT=Path(__file__).resolve().parent

def rgb(img): return cv2.cvtColor(img,cv2.COLOR_GRAY2RGB) if img.ndim==2 else img
@lru_cache(maxsize=3)
def easy(langs):
    import easyocr
    return easyocr.Reader(list(langs),gpu=False)
@lru_cache(maxsize=3)
def paddle(lang):
    from paddleocr import PaddleOCR
    return PaddleOCR(lang=lang,device='cpu',use_doc_orientation_classify=False,use_doc_unwarping=False,use_textline_orientation=False)
@lru_cache(maxsize=2)
def trocr(kind):
    from transformers import TrOCRProcessor,VisionEncoderDecoderModel
    name='microsoft/trocr-base-'+kind
    return TrOCRProcessor.from_pretrained(name),VisionEncoderDecoderModel.from_pretrained(name).eval()

def recognize(img,engine,language='Français',kind='printed',psm=3,dictionary=None,matlab_mode='Original'):
    lang,langs,plang=LANG[language]; boxes=[]; texts=[]; scores=[]; gran='word'; detect_boxes=None
    if engine=='EasyOCR': model=easy(tuple(langs))
    elif engine=='PaddleOCR': model=paddle(plang)
    elif engine=='TrOCR':
        if language!='English': raise ValueError('TrOCR préentraîné : utiliser les textes anglais.')
        model=trocr(kind)
    start=time.perf_counter()
    if engine=='Tesseract':
        config=f'--psm {int(psm)}'
        if dictionary: config+=f' --user-words "{Path(dictionary).resolve()}"'
        d=pytesseract.image_to_data(img,lang=lang,config=config,output_type=pytesseract.Output.DICT)
        lines={}
        for i,t in enumerate(d['text']):
            if not t.strip(): continue
            x,y,w,h=[int(d[k][i]) for k in ('left','top','width','height')]; boxes.append([x,y,x+w,y+h]); scores.append(float(d['conf'][i])/100)
            key=tuple(d[k][i] for k in ('block_num','par_num','line_num')); lines.setdefault(key,[]).append(t.strip())
        texts=[' '.join(l) for l in lines.values()]
    elif engine=='EasyOCR':
        gran='region'
        for quad,t,c in model.readtext(img,detail=1,paragraph=False): boxes.append(rect(quad)); texts.append(t); scores.append(float(c))
    elif engine=='PaddleOCR':
        gran='region'; bgr=cv2.cvtColor(rgb(img),cv2.COLOR_RGB2BGR)
        for r in model.predict(bgr):
            d=r.json; d=d.get('res',d)
            for q,t,c in zip(d['rec_polys'],d['rec_texts'],d['rec_scores']): boxes.append(rect(q)); texts.append(t); scores.append(float(c))
    elif engine=='TrOCR':
        import torch
        # TrOCR expects a single line: caller supplies a line crop (IAM or manual crop).
        proc,net=model; pixels=proc(images=Image.fromarray(rgb(img)),return_tensors='pt').pixel_values
        with torch.inference_mode(): ids=net.generate(pixels,max_new_tokens=128)
        texts=proc.batch_decode(ids,skip_special_tokens=True); gran='none'
    elif engine=='MATLAB':
        if language!='English': raise ValueError('Script MATLAB configuré pour le modèle anglais.')
        exe=os.environ.get('MATLAB_CMD') or shutil.which('matlab')
        if not exe: raise RuntimeError('MATLAB introuvable. Configurer MATLAB_CMD dans le terminal.')
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'input.png'; dst=Path(tmp)/'out.json'; Image.fromarray(rgb(img)).save(src)
            esc=lambda p:str(p).replace("'","''").replace('\\','/')
            cmd=f"addpath('{esc(ROOT/'matlab')}'); ocr_file('{esc(src)}','{esc(dst)}','{matlab_mode}')"
            p=subprocess.run([exe,'-batch',cmd],capture_output=True,text=True,timeout=300)
            if p.returncode or not dst.exists(): raise RuntimeError((p.stderr or p.stdout)[-2000:])
            d=json.loads(dst.read_text(encoding='utf-8')); texts=[d['text']]; boxes=d.get('boxes',[]); detect_boxes=d.get('craft_boxes',[])
            if boxes and isinstance(boxes[0],(int,float)): boxes=[boxes]
            if detect_boxes and isinstance(detect_boxes[0],(int,float)): detect_boxes=[detect_boxes]
            return dict(text='\n'.join(texts),boxes=boxes,granularity='word',seconds=float(d['seconds']),preprocess_seconds=float(d['preprocess_seconds']),craft_boxes=detect_boxes)
    else: raise ValueError(engine)
    return dict(text='\n'.join(texts),boxes=boxes,granularity=gran,seconds=time.perf_counter()-start,confidence=float(np.mean(scores)) if scores else None)

@lru_cache(maxsize=1)
def structure():
    import paddle
    from paddleocr import PPStructureV3

    paddle.set_device("cpu")

    return PPStructureV3(
        device="cpu",
        precision="fp32",
        enable_mkldnn=False,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        use_formula_recognition=False,
        use_seal_recognition=False,
        use_chart_recognition=False,
        use_table_recognition=True
    )
def extract_tables(img):
    import paddle
    paddle.set_device("cpu")

    tables = []

    image = cv2.cvtColor(rgb(img), cv2.COLOR_RGB2BGR)

    for r in structure().predict(image):
        d = r.json
        d = d.get("res", d)

        tables.extend(
            t["pred_html"]
            for t in d.get("table_res_list", [])
            if t.get("pred_html")
        )

    return tables
@lru_cache(maxsize=1)
def corrector():
    from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
    name='google/flan-t5-base'; return AutoTokenizer.from_pretrained(name),AutoModelForSeq2SeqLM.from_pretrained(name).eval()
def correct_text(text):
    import torch
    tok,net=corrector(); lines=[]
    for line in text.splitlines():
        if not line.strip(): lines.append(''); continue
        inp=tok('Correct OCR spelling errors only. Preserve numbers, names and meaning. Text: '+line,return_tensors='pt')
        if inp.input_ids.shape[1]>400: raise ValueError('Ligne trop longue; divisez le texte.')
        with torch.inference_mode(): out=net.generate(**inp,max_new_tokens=256,do_sample=False)
        lines.append(tok.decode(out[0],skip_special_tokens=True))
    return '\n'.join(lines)
