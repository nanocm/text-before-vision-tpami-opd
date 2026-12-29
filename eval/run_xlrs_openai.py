#!/usr/bin/env python3
"""Run XLRS-Bench-lite against an OpenAI-compatible Qwen2.5-VL server.

The manifest and images are prepared by ``prepare_xlrs_bench.py``. Predictions
and the exact-set category score are written under the requested output path."""
from __future__ import annotations
import argparse, base64, json, mimetypes, os, re, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

def answer_letter(text: str) -> str:
    m = re.findall(r'\(([A-Ea-e])\)', text or '') or re.findall(r'(?<![A-Za-z])([A-Ea-e])(?![A-Za-z])', text or '')
    return ''.join(sorted(set(x.upper() for x in m)))

def call(api: str, model: str, row: dict, image_root: Path, timeout: int) -> dict:
    content = [{'type':'text','text':row['prompt']}]
    for name in row['local_images']:
        path=image_root/name
        mime=mimetypes.guess_type(path.name)[0] or 'image/jpeg'
        data=base64.b64encode(path.read_bytes()).decode()
        content.append({'type':'image_url','image_url':{'url':f'data:{mime};base64,{data}'}})
    payload={'model':model,'messages':[{'role':'user','content':content}],'temperature':0,'max_tokens':64}
    req=Request(api.rstrip('/')+'/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urlopen(req,timeout=timeout) as resp: result=json.loads(resp.read())
    text=result['choices'][0]['message'].get('content','')
    return {'id':row['id'],'prediction':answer_letter(text),'raw':text,'answer':row['answer'],'category':row['category']}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--questions',type=Path,default=Path(__file__).resolve().parents[1]/'outputs/xlrs_bench/questions.jsonl'); p.add_argument('--image-root',type=Path,default=Path(__file__).resolve().parents[1]/'outputs/xlrs_bench/images'); p.add_argument('--out',type=Path,required=True); p.add_argument('--api-base',default='http://127.0.0.1:8000/v1'); p.add_argument('--model',required=True); p.add_argument('--workers',type=int,default=4); p.add_argument('--limit',type=int); p.add_argument('--timeout',type=int,default=300); args=p.parse_args()
    rows=[json.loads(x) for x in args.questions.read_text().splitlines()]; rows=rows[:args.limit] if args.limit else rows; args.out.mkdir(parents=True,exist_ok=True); pred=[]; start=time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(call,args.api_base,args.model,row,args.image_root,args.timeout):row for row in rows}
        for n,f in enumerate(as_completed(futures),1):
            value=f.result(); pred.append(value)
            if n%25==0: print(json.dumps({'completed':n,'total':len(rows),'seconds':round(time.time()-start,1)}),flush=True)
    byid={x['id']:x for x in pred}; ordered=[byid[x['id']] for x in rows]; (args.out/'predictions.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in ordered))
    correct=sum(answer_letter(x['answer'])==x['prediction'] for x in ordered); groups={}
    for x in ordered: groups.setdefault(x['category'],[0,0]); groups[x['category']][0]+=int(answer_letter(x['answer'])==x['prediction']); groups[x['category']][1]+=1
    score={'questions':len(ordered),'correct':correct,'micro_accuracy':correct/len(ordered),'macro_accuracy':sum(c/n for c,n in groups.values())/len(groups),'groups':{k:{'correct':v[0],'n':v[1],'accuracy':v[0]/v[1]} for k,v in sorted(groups.items())}}
    (args.out/'score.json').write_text(json.dumps(score,indent=2,ensure_ascii=False)+'\n'); print(json.dumps(score,ensure_ascii=False))
if __name__=='__main__': main()
