"""Convert officially obtained archives (extracted by the user) to a common manifest.
Usage: python prepare_datasets.py icdar external/ICDAR --limit 30
"""
import argparse,csv,json,os
from pathlib import Path
from PIL import Image
from core import rect
ROOT=Path(__file__).resolve().parent
FIELDS=['image','reference','condition','language','boxes','source','granularity','kind']
def convert(source,root,out,limit):
    out.mkdir(parents=True,exist_ok=True); rows=[]
    def add(img,text,boxes=None,gran='word',kind='printed',crop=None,condition='Réelle',lang='English'):
        if not text.strip(): return
        i=len(rows); name=f'{i:04d}'; target=out/(name+'.png')
        with Image.open(img) as im:
            im=im.convert('RGB'); im=im.crop(tuple(map(int,crop))) if crop is not None else im; im.save(target)
        ref=out/(name+'.txt'); ref.write_text(text,encoding='utf-8'); b=''
        if boxes is not None: b=name+'.json'; (out/b).write_text(json.dumps(boxes))
        rows.append(dict(image=target.name,reference=ref.name,boxes=b,condition=condition,language=lang,source=source,granularity=gran,kind=kind))
    if source=='icdar':
        images={p.stem:p for p in root.rglob('*') if p.suffix.lower() in ('.jpg','.png','.jpeg')}
        for gt in sorted(root.rglob('gt_*.txt')):
            img=images.get(gt.stem[3:]); entries=[]; ignored=False
            if img is None: continue
            for line in gt.read_text(encoding='utf-8-sig').splitlines():
                a=line.split(',',8)
                if len(a)!=9: continue
                if a[8]=='###': ignored=True; continue
                coords=list(map(int,a[:8])); b=rect(list(zip(coords[::2],coords[1::2]))); entries.append((b,a[8]))
            # Avoid scoring ignored regions as false positives; omit page if any ###.
            if ignored: continue
            if entries: add(img,' '.join(t for b,t in entries),[b for b,t in entries])
            if len(rows)>=limit: break
    elif source=='iam':
        labels=next(root.rglob('lines.txt'),None)
        if labels is None: raise ValueError('IAM: lines.txt introuvable')
        images={p.stem:p for p in root.rglob('*.png')}
        for line in labels.read_text(encoding='utf-8').splitlines():
            if not line or line.startswith('#'): continue
            a=line.split(maxsplit=8)
            if len(a)<9 or a[1]!='ok' or a[0] not in images: continue
            add(images[a[0]],a[8].replace('|',' '),gran='none',kind='handwritten')
            if len(rows)>=limit: break
    elif source=='funsd':
        for gt in sorted(root.rglob('annotations/*.json')):
            img=gt.parent.parent/'images'/(gt.stem+'.png')
            if not img.exists(): continue
            forms=json.loads(gt.read_text(encoding='utf-8'))['form']; words=[w for f in forms for w in f['words'] if w['text'].strip()]
            add(img,' '.join(w['text'] for w in words),[w['box'] for w in words]);
            if len(rows)>=limit: break
    elif source=='personal':
        # image.png + image.txt + optional image.json (xyxy word boxes)
        for img in sorted(root.rglob('*')):
            if img.suffix.lower() not in ('.jpg','.png','.jpeg'): continue
            ref=img.with_suffix('.txt'); b=img.with_suffix('.json')
            if not ref.exists(): continue
            add(img,ref.read_text(encoding='utf-8'),json.loads(b.read_text()) if b.exists() else None,condition='Réelle',lang=args.language)
            if len(rows)>=limit: break
    if not rows: raise ValueError('Aucune donnée convertie : vérifier les archives et annotations.')
    with (out/'manifest.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    print(f'{len(rows)} images : {out / "manifest.csv"}')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('source',choices=['icdar','iam','funsd','personal']); p.add_argument('root',type=Path); p.add_argument('--limit',type=int,default=30); p.add_argument('--language',default='Français',choices=['Français','English','Arabe']); args=p.parse_args(); convert(args.source,args.root,ROOT/'dataset'/args.source,args.limit)
