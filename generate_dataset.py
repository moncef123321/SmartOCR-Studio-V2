from pathlib import Path
import csv,json
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
root=Path('dataset'); root.mkdir(exist_ok=True)
font=ImageFont.truetype('DejaVuSans.ttf',36) if Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf').exists() else ImageFont.truetype('arial.ttf',36)
texts=['Facture de demonstration\nProduit : clavier USB\nQuantite : 12\nTotal : 2400 MAD','Rapport de maintenance\nControle du materiel informatique\nDate : 15 novembre 2026\nStatut : termine','Formulaire de livraison\nReference : DOC 2026\nService logistique\nNombre de colis : 25']
texts += ['Delivery note\nOffice supplies\nQuantity : 12\nTotal : 2400 MAD', 'Maintenance report\nComputer equipment inspection\nDate : 15 November 2026\nStatus : completed']
rng=np.random.default_rng(42); rows=[]
for i,text in enumerate(texts):
    im=Image.new('RGB',(1050,450),'white'); d=ImageDraw.Draw(im); boxes=[]
    for j,line in enumerate(text.splitlines()):
        x,y=55,55+j*80; d.text((x,y),line,font=font,fill='black')
        for word in line.split():
            box=d.textbbox((x,y),word,font=font); boxes.append(list(box)); x+=d.textlength(word+' ',font=font)
    arr=np.array(im); ref=f'ref{i}.txt'; (root/ref).write_text(text,encoding='utf-8'); boxfile=f'boxes{i}.json'; (root/boxfile).write_text(json.dumps(boxes))
    variants={'Normale':arr,'Floue':cv2.GaussianBlur(arr,(15,15),4),'Sombre':(arr*.32).astype('uint8'),'Bruitée':np.clip(arr.astype(float)+rng.normal(0,30,arr.shape),0,255).astype('uint8'),'Inclinée':cv2.warpAffine(arr,cv2.getRotationMatrix2D((525,225),9,1),(1050,450),borderValue=(255,255,255))}
    for k,(condition,v) in enumerate(variants.items()):
        name=f'doc{i}_{k}.png'; Image.fromarray(v).save(root/name); 
        b=boxes
        if condition=='Inclinée':
            m=cv2.getRotationMatrix2D((525,225),9,1); b=[]
            for x,y,X,Y in boxes:
                pts=np.array([[x,y,1],[X,y,1],[X,Y,1],[x,Y,1]])@m.T; b.append([float(pts[:,0].min()),float(pts[:,1].min()),float(pts[:,0].max()),float(pts[:,1].max())])
        bf=f'boxes{i}_{k}.json'; (root/bf).write_text(json.dumps(b)); rows.append(dict(image=name,reference=ref,condition=condition,language='Français' if i<3 else 'English',boxes=bf,source='synthetic',granularity='word',kind='printed'))
with open(root/'manifest.csv','w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
