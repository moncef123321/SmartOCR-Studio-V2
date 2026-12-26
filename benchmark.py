import argparse,csv,json,time
from pathlib import Path
import pandas as pd,numpy as np
from PIL import Image
from core import *
from engines import recognize,correct_text

def run(manifest,engines,modes,output,limit=None,correction=False):
    manifest=Path(manifest); rows=[]
    for n,r in enumerate(csv.DictReader(manifest.open(encoding='utf-8-sig'))):
        if limit is not None and n>=limit: break
        img=np.array(Image.open(manifest.parent/r['image']).convert('RGB')); ref=(manifest.parent/r['reference']).read_text(encoding='utf-8'); truth=json.loads((manifest.parent/r['boxes']).read_text()) if r.get('boxes') else None
        for engine in engines:
            kind=r.get('kind','printed'); source=r.get('source','synthetic'); lang=r['language']
            for mode in modes:
                base=dict(image=r['image'],source=source,condition=r['condition'],language=lang,engine=engine,mode=mode,kind=kind,status='ok')
                if (engine=='TrOCR' and (source!='iam' or lang!='English')) or (engine=='MATLAB' and lang!='English'):
                    rows.append(dict(base,status='skipped',error='Domaine/langue non compatible')); continue
                try:
                    start=time.perf_counter(); processed,m,angle=preprocess(img,mode if engine!='MATLAB' else 'Original'); prep=time.perf_counter()-start
                    result=recognize(processed,engine,lang,kind,psm=7 if source=='iam' else 3,matlab_mode=mode)
                    row=dict(base,**metrics(ref,result['text']),ocr_seconds=result['seconds'],preprocess_seconds=result.get('preprocess_seconds',prep),total_seconds=result['seconds']+result.get('preprocess_seconds',prep),wall_seconds=time.perf_counter()-start,prediction=result['text'],reference=ref,granularity=result['granularity'])
                    if truth is not None and r.get('granularity','word')==result['granularity']:
                        row.update(detection_scores(truth,map_boxes(result['boxes'],m)))
                    # CRAFT boxes are region-level; report count, do not claim word F1.
                    if 'craft_boxes' in result: row['craft_regions']=len(result['craft_boxes'])
                    if correction:
                        try:
                            c=correct_text(result['text']); row.update(corrected_text=c,corrected_CER=metrics(ref,c)['CER'],corrected_WER=metrics(ref,c)['WER'])
                        except Exception as e: row['correction_error']=str(e)
                    rows.append(row)
                except Exception as e: rows.append(dict(base,status='error',error=str(e)))
                print(f'{r["image"]} | {engine} | {mode} | {rows[-1]["status"]}',flush=True)
    df=pd.DataFrame(rows); output=Path(output); output.parent.mkdir(parents=True,exist_ok=True); df.to_csv(output,index=False,encoding='utf-8-sig'); return df
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--manifest',default='dataset/manifest.csv'); p.add_argument('--engines',nargs='+',choices=ENGINES,default=['Tesseract']); p.add_argument('--modes',nargs='+',choices=list(MODES),default=list(MODES)); p.add_argument('--output',default='results/benchmark.csv'); p.add_argument('--limit',type=int); p.add_argument('--correction',action='store_true'); a=p.parse_args(); run(a.manifest,a.engines,a.modes,a.output,a.limit,a.correction)
