import argparse
import csv
import json
from pathlib import Path
from collections import Counter
from sklearn.metrics import cohen_kappa_score, confusion_matrix
import networkx as nx
import math

ENTITIES = {'ARTIST','TEAM','PERFORMANCE','SHOW'}
ASPECTS = 'VOCAL DANCE PERFORMANCE VISUAL PERSONALITY INTERACTION CONTENT PRODUCTION GENERAL POPULARITY AWARD_RESULT'.split()
SENTIMENTS = ['NEG','NEU','POS']

def load(path, annotator, issues):
    tasks = json.loads(path.read_text(encoding='utf-8-sig'))
    out = {}
    for task in tasks:
        text = task['data']['text']
        key = task['data']['comment_id']
        anns = [a for a in task.get('annotations',[]) if not a.get('was_cancelled') and not a.get('skipped')]
        if not anns:
            continue
        if len(anns) != 1 or key in out:
            raise ValueError(f'Ambiguous annotation or duplicate text: task {task.get("id")}')
        regions = {}
        for r in anns[0]['result']:
            if r.get('type') == 'relation':
                continue
            v = r.get('value',{})
            if r.get('type') not in ('labels','choices'):
                continue
            if 'id' not in r:
                raise ValueError('Missing region ID')
            reg = regions.setdefault(r['id'], {'labels':set(), 'aspect':set(), 'sentiment':set()})
            if r['type']=='labels':
                reg['labels'].update(v.get('labels',[]))
            elif r.get('from_name') in ('aspect','sentiment'):
                reg[r['from_name']].update(v.get('choices',[]))
            if 'start' in v and 'end' in v:
                s,e = v['start'],v['end']
                if not 0 <= s < e <= len(text):
                    raise ValueError(f'Invalid offsets: task {task.get("id")}')
                if 'text' in v and text[s:e]!=v['text']:
                    norm = lambda x: ' '.join(x.replace('\\n','\n').split())
                    if norm(text[s:e]) != norm(v['text']):
                        raise ValueError(f'Invalid span text: task {task.get("id")}')
                    print(f'[WARNING] Normalized span text mismatch: task {task.get("id")}')
                if 'span' in reg and reg['span'] != (s,e):
                    raise ValueError('Conflicting region offsets')
                reg['span'] = (s,e)
        entity, opinion = [], []
        for reg in regions.values():
            labels = reg['labels']
            types = {'OPINION'} if 'OPINION' in labels else labels & ENTITIES
            if not types:
                continue
            if len(types)!=1 or 'span' not in reg:
                print(
                    f'[WARNING] Task {task.get("id")}: '
                    'Ambiguous span type or missing offsets'
                )
                continue
            kind = next(iter(types))
            s,e = reg['span']
            item = {'start':s,'end':e,'type':kind,'text':text[s:e]}
            if kind=='OPINION':
                for field, allowed in [('aspect',ASPECTS),('sentiment',SENTIMENTS)]:
                    found = reg[field] & set(allowed)
                    if len(found)!=1:
                        issues.append({'annotator':annotator,'task_id':task.get('id'),'comment':text,'comment_id':key,'start':s,'end':e,'opinion':item['text'],'field':field,'issue':'missing_or_invalid' if not found else 'ambiguous','found_labels':json.dumps(sorted(reg[field]),ensure_ascii=False)})
                        item[field]=None
                    else:
                        item[field]=next(iter(found))
                opinion.append(item)
            else:
                entity.append(item)
        for items in (entity,opinion):
            keys=[(x['start'],x['end'],x['type']) for x in items]
            if len(keys)!=len(set(keys)):
                raise ValueError('Duplicate spans')
        out[key]={'entity':entity,'opinion':opinion,'id':task.get('id'),'text':text}
    return out

def match(a,b,threshold):
    g=nx.Graph()
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            if x['type']!=y['type']: continue
            inter=max(0,min(x['end'],y['end'])-max(x['start'],y['start']))
            union=max(x['end'],y['end'])-min(x['start'],y['start'])
            iou=inter/union
            if iou>=threshold:
                g.add_edge(('a',i),('b',j),weight=iou)
    pairs=[]
    for x,y in nx.max_weight_matching(g,maxcardinality=True):
        if x[0]=='b': x,y=y,x
        pairs.append((x[1],y[1]))
    return sorted(pairs)

def scores(tp,a,b):
    return {'matched':tp,'a_spans':a,'b_spans':b,'precision_b_vs_a':tp/b if b else None,'recall_b_vs_a':tp/a if a else None,'f1':2*tp/(a+b) if a+b else None}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--file-a',type=Path,required=True)
    p.add_argument('--file-b',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,default=Path('data/evaluation/iaa'))
    args=p.parse_args()
    issues=[]
    a,b=load(args.file_a,"A",issues),load(args.file_b,"B",issues)
    common=sorted(a.keys() & b.keys())
    if any(a[k]['text'] != b[k]['text'] for k in common): raise ValueError('Different text for same comment ID')
    if not common: raise ValueError('No identical comment texts')
    report={'comments_a':len(a),'comments_b':len(b),'common_comments':len(common),'only_a':len(a)-len(common),'only_b':len(b)-len(common),'span_metrics':{},'label_metrics':{}}
    details=[]
    excluded={k:Counter() for k in ("aspect","sentiment")}
    labels={k:([],[]) for k in ('aspect','sentiment')}
    for kind in ('entity','opinion'):
        for mode,threshold in [('exact',1.0),('partial',0.5)]:
            tp=na=nb=0
            for text in common:
                aa,bb=a[text][kind],b[text][kind]
                pairs=match(aa,bb,threshold)
                tp+=len(pairs); na+=len(aa); nb+=len(bb)
                if mode!='exact': continue
                def detail(x,y):
                    details.append({'comment_id_a':a[text]['id'],'comment_id_b':b[text]['id'],'text':a[text]['text'],'task':kind,'span_a':json.dumps(x,ensure_ascii=False) if x else '', 'span_b':json.dumps(y,ensure_ascii=False) if y else '', 'agreement':x is not None and y is not None and x==y and (kind!='opinion' or all(x.get(k) is not None for k in ('aspect','sentiment')))})
                for i,j in pairs:
                    detail(aa[i],bb[j])
                    if kind=='opinion':
                        for k,(la,lb) in labels.items():
                            va,vb=aa[i][k],bb[j][k]
                            if va is None or vb is None:
                                excluded[k]['both' if va is None and vb is None else 'a_only' if va is None else 'b_only']+=1
                            else:
                                la.append(va); lb.append(vb)
                for i,x in enumerate(aa):
                    if i not in {i for i,j in pairs}: detail(x,None)
                for j,y in enumerate(bb):
                    if j not in {j for i,j in pairs}: detail(None,y)
            report['span_metrics'][kind+'_'+mode]=scores(tp,na,nb)
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=False)
    for k,(la,lb) in labels.items():
        names=ASPECTS if k=='aspect' else SENTIMENTS
        kap=float(cohen_kappa_score(la,lb,labels=names)) if la and len(set(la+lb))>1 else None
        report['label_metrics'][k]={'matched_opinions':report['span_metrics']['opinion_exact']['matched'],'valid_pairs':len(la),'excluded_pairs':sum(excluded[k].values()),'excluded_breakdown':dict(excluded[k]),'coverage':len(la)/report['span_metrics']['opinion_exact']['matched'] if report['span_metrics']['opinion_exact']['matched'] else None,'agreement':sum(x==y for x,y in zip(la,lb))/len(la) if la else None,'kappa':kap if kap is not None and math.isfinite(kap) else None}
        with (out/f'{k}_confusion_matrix.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f); w.writerow(['A / B']+names)
            matrix=confusion_matrix(la,lb,labels=names) if la else [[0]*len(names) for _ in names]
            for name,row in zip(names,matrix): w.writerow([name]+list(row))
    fields=['comment_id_a','comment_id_b','text','task','span_a','span_b','agreement']
    for name,rows in [('agreement_details',details),('disagreements',[d for d in details if not d['agreement']])]:
        with (out/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    common_issues=[i for i in issues if i['comment_id'] in common]
    report['annotation_issues']={'all_files':len(issues),'common_comments':len(common_issues),'by_annotator_and_field':dict(Counter(i['annotator']+'_'+i['field'] for i in common_issues))}
    with (out/'annotation_issues.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['annotator','task_id','comment','comment_id','start','end','opinion','field','issue','found_labels','in_common'])
        w.writeheader(); w.writerows(dict(i,in_common=i['comment_id'] in common) for i in issues)
    (out/'agreement_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print('Saved:',out)

if __name__=='__main__': main()
