"""Shared image pipeline; coordinates are in original image space for evaluation."""
import os, shutil, time, unicodedata
from functools import lru_cache
from pathlib import Path
import cv2, numpy as np, pytesseract
from scipy.optimize import linear_sum_assignment
win=Path(r'C:\Program Files\Tesseract-OCR\tesseract.exe')
if os.getenv('TESSERACT_CMD'): pytesseract.pytesseract.tesseract_cmd=os.environ['TESSERACT_CMD']
elif not shutil.which('tesseract') and win.exists(): pytesseract.pytesseract.tesseract_cmd=str(win)
LANG={'Français':('fra',['fr','en'],'fr'),'English':('eng',['en'],'en'),'Arabe':('ara',['ar','en'],'ar')}
MODES={'Original':(False,False,False),'Sans redressement':(False,True,True),'Sans binarisation':(True,False,True),'Complet':(True,True,True)}
ENGINES=['Tesseract','EasyOCR','PaddleOCR','TrOCR','MATLAB']

def preprocess(rgb, mode='Complet', scale=1., contrast=False):
    deskew,binary,denoise=MODES[mode]; m=np.eye(3); img=rgb.copy()
    if scale!=1:
        h,w=img.shape[:2]; img=cv2.resize(img,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_CUBIC); m=np.diag([img.shape[1]/w,img.shape[0]/h,1.])
    if mode=='Original' and not contrast: return img,m,0.
    gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY) if img.ndim==3 else img
    if contrast: gray=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(gray)
    if denoise: gray=cv2.fastNlMeansDenoising(gray,None,10,7,21)
    angle=0.
    if deskew:
        lines=cv2.HoughLinesP(cv2.Canny(gray,50,150),1,np.pi/180,45,minLineLength=max(20,gray.shape[1]//14),maxLineGap=18)
        angles=[]
        if lines is not None:
            for x,y,X,Y in lines[:,0]:
                a=(np.degrees(np.arctan2(Y-y,X-x))+90)%180-90
                if abs(a)<=20: angles.append(a)
        if angles:
            angle=float(np.median(angles)); h,w=gray.shape; a=cv2.getRotationMatrix2D((w/2,h/2),angle,1)
            gray=cv2.warpAffine(gray,a,(w,h),borderValue=255); m=np.vstack([a,[0,0,1]])@m
    if binary: gray=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,31,11)
    return gray,m,angle

def map_boxes(boxes,m):
    inv=np.linalg.inv(m); out=[]
    for x,y,X,Y in boxes:
        p=np.array([[x,y,1],[X,y,1],[X,Y,1],[x,Y,1]])@inv.T
        out.append([float(p[:,0].min()),float(p[:,1].min()),float(p[:,0].max()),float(p[:,1].max())])
    return out

def rect(poly):
    p=np.asarray(poly); return [float(p[:,0].min()),float(p[:,1].min()),float(p[:,0].max()),float(p[:,1].max())]

def overlay(img,boxes):
    out=cv2.cvtColor(img,cv2.COLOR_GRAY2RGB) if img.ndim==2 else img.copy()
    for x,y,X,Y in boxes: cv2.rectangle(out,(round(x),round(y)),(round(X),round(Y)),(0,155,105),2)
    return out

def normalize(s): return ' '.join(unicodedata.normalize('NFC',s).split())
def edit_counts(a,b):
    # Each cell stores distance and counts of substitutions, deletions, insertions.
    prev=[(j,0,0,j) for j in range(len(b)+1)]
    for i,x in enumerate(a,1):
        cur=[(i,0,i,0)]
        for j,y in enumerate(b,1):
            d,s,dl,ins=prev[j-1]; k=int(x!=y); diag=(d+k,s+k,dl,ins)
            d,s,dl,ins=prev[j]; delete=(d+1,s,dl+1,ins)
            d,s,dl,ins=cur[-1]; insert=(d+1,s,dl,ins+1)
            cur.append(min((diag,delete,insert),key=lambda z:z[0]))
        prev=cur
    return prev[-1]

def metrics(ref,pred):
    a,b=normalize(ref),normalize(pred)
    if not a: return {}
    d,s,dl,i=edit_counts(a,b); wd,ws,wdel,wi=edit_counts(a.split(),b.split())
    return dict(CER=d/len(a),WER=wd/len(a.split()),substitutions=s,deletions=dl,insertions=i,word_substitutions=ws,word_deletions=wdel,word_insertions=wi,characters=len(a),words=len(a.split()))

def detection_scores(truth,pred,threshold=.5):
    def iou(a,b):
        inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1])); union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
        return inter/union if union>0 else 0
    tp=0
    if truth and pred:
        m=np.array([[iou(a,b) for b in pred] for a in truth]); i,j=linear_sum_assignment(-(m>=threshold).astype(float)-m/(1+max(m.shape))); tp=int((m[i,j]>=threshold).sum())
    p=tp/len(pred) if pred else 0; r=tp/len(truth) if truth else 0
    return dict(precision=p,recall=r,F1=2*p*r/(p+r) if p+r else 0,TP=tp,FP=len(pred)-tp,FN=len(truth)-tp)
