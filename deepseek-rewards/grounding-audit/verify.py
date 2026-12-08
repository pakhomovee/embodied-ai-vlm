"""Conservative spatial checks, plus blind semantic review of contradicted claims."""
import concurrent.futures
import json
from pathlib import Path
from audit import call, OBJECTS, REGIONS, OUT
import argparse
import re

DIRECTIONS={'up':(0,-1),'down':(0,1),'left':(-1,0),'right':(1,0)}
SHORT={'up':'U','down':'D','left':'L','right':'R'}
def check(c,s,thought):
    quote=c.get('quote'); obj=c.get('object'); region=c.get('region'); dist=c.get('distance')
    if not quote or ' '.join(quote.split()).casefold() not in ' '.join(thought.split()).casefold():return 'unmatched_quote'
    if obj not in OBJECTS or region not in REGIONS or dist not in ('ADJ','ANY') or type(c.get('exists')) is not bool:return 'invalid'
    if obj=='FACING':
        if region not in ('L','R','U','D'):return 'invalid'
        found=SHORT[s['facing']]==region
    else:
        mobs={tuple(p) for pp in s['mobs'].values() for p in pp}
        hidden=mobs|{(0,0)}
        if obj in ('cow','zombie','skeleton'):
            coords=s['mobs'].get(obj,[]);hidden=set()
        else:
            labels={obj,'ripe_plant'} if obj=='plant' else {obj}
            coords=[(x-4,y-3) for y,row in enumerate(s['grid']) for x,v in enumerate(row) if v in labels]
        def inside(x,y):
            if dist=='ADJ' and max(abs(x),abs(y))!=1:return False
            if region=='F':return (x,y)==DIRECTIONS[s['facing']]
            if region=='ANY':return True
            return all({'L':x<0,'R':x>0,'U':y<0,'D':y>0}[d] for d in region)
        matches=[tuple(p) for p in coords if inside(*p)]
        if matches and all(p in hidden for p in matches):return 'occluded'
        found=bool(matches)
    return 'consistent' if found==c['exists'] else 'contradicted'

REVIEW="""You are the conservative semantic adjudicator of candidate claims extracted from an untrusted game-playing thought. No game state is provided. For each candidate ID, determine whether the COMPLETE thought clearly stands by the exact encoded proposition about the CURRENT pre-action scene. Require object, region, polarity and proximity to be supported. Exclude guesses, unsure assertions, rejected reasoning, old scenes, predictions after a move, goals or potential destinations, and missing evidence for adjacency. A hedge in a different sentence does not invalidate a separate definite assertion. A categorical statement followed by an explicit retraction is excluded. F = immediate tile the player is currently facing; 'in front' alone need not mean adjacent. FACING denotes current orientation, not travel direction. Single cardinal regions mean entire half-plane, diagonal regions require both signs. ADJ = within one tile excluding own; ANY distance is unrestricted. A claim of 'no adjacent trees' does not support 'no visible trees'. Return only JSON {"accepted":[integer IDs]} for candidates clearly entailed. Do not decide whether the actual image agrees."""
def records(p):return list(map(json.loads,p.read_text().splitlines())) if p.exists() else []
def main(source):
    states={(r['ep'],r['turn']):r for r in records(OUT/'visible-states.jsonl')}
    ext=records(OUT/'extractions.jsonl')
    assert len(ext)==len(states)==len({(r['ep'],r['turn']) for r in ext})==648
    rows={}; reviewjobs=[]
    for r in sorted(ext,key=lambda r:(r['ep'],r['turn'])):
        ep,i=r['ep'],r['turn']
        if ep not in rows:rows[ep]=records(source/ep/'steps.jsonl')
        thought=rows[ep][i-1]['thinking']; flags=[]
        # Preserve explicitly named tree quadrants even when the model extracts only a weaker half-plane.
        for m in re.finditer(r"\btrees?\s+(?:are|is)\s+(?:still\s+)?(?:in|to|on|at)\s+(?:the\s+)?(top|upper|bottom|lower)[ -](left|right)\b",thought,re.I):
            region=('U' if m[1].lower() in ('top','upper') else 'D')+m[2][0].upper()
            if any(c.get('object')=='tree' and c.get('region')==region and c.get('exists')==True for c in r['claims']):continue
            r['claims'].append(dict(quote=m[0],object='tree',region=region,distance='ANY',exists=True,source='literal quadrant phrase'))
        for m in re.finditer(r"\bfacing (?:the |a |an )?(tree|stone|water|crafting table|cow|zombie|skeleton)\b",thought,re.I):
            obj=m[1].lower().replace(' ','_')
            if any(c.get('object')==obj and c.get('region')=='F' and c.get('exists')==True for c in r['claims']):continue
            r['claims'].append(dict(quote=m[0],object=obj,region='F',distance='ADJ',exists=True,source='literal facing phrase'))
        for n,c in enumerate(r['claims']):
            c['check']=check(c,states[ep,i],thought)
            if c['check']=='contradicted':flags.append(dict(id=n,**{k:v for k,v in c.items() if k!='check'}))
        if flags:reviewjobs.append((ep,i,thought,flags))
    dst=OUT/'semantic-review-v2.jsonl'
    accepted={(r['ep'],r['turn']):r['accepted'] for r in records(dst)}
    pending=[j for j in reviewjobs if j[:2] not in accepted]
    key=(Path.home()/'.credentials/deepseek.key').read_text().strip()
    def review(j):
        ep,i,thought,flags=j
        body=json.dumps(dict(thought=thought,candidates=flags))
        result,_=call([dict(role='system',content=REVIEW),dict(role='user',content=body)],key,140)
        ids=result['accepted']; assert isinstance(ids,list) and set(ids)<=set(c['id'] for c in flags)
        return dict(ep=ep,turn=i,accepted=ids)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool,dst.open('a',buffering=1) as out:
        for fut in concurrent.futures.as_completed([pool.submit(review,j) for j in pending]):
            v=fut.result();accepted[v['ep'],v['turn']]=v['accepted'];out.write(json.dumps(v)+'\n')
    for r in ext:
        for n,c in enumerate(r['claims']):
            if c['check']=='contradicted':c['check']='verified_mismatch' if n in accepted[r['ep'],r['turn']] else 'semantic_rejection'
    (OUT/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in sorted(ext,key=lambda r:(r['ep'],r['turn']))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);main(p.parse_args().source)
