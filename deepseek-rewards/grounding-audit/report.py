"""Publish only mismatches with explicit lexical support for the encoded claim."""
from verify import OUT,records
from collections import Counter,defaultdict
import re,csv,json,sys
from pathlib import Path
D={'U':r'upper|top|above|up|north|northern','D':r'lower|bottom|below|down|south|southern','L':r'left|west|western','R':r'right|east|eastern'}
def explicit(c,thought):
    # Reject clipped certainties such as "facing a tree" inside "if they are facing a tree".
    quotes=list(re.finditer(re.escape(c['quote']),thought,re.I))
    def asserted(m):
        start=max(thought.rfind(x,0,m.start()) for x in ('.','!','?','\n'))+1
        context=thought[start:m.end()].lower()
        return not re.search(r"\b(if|maybe|might|could|probably|possibly|guess|seems?|perhaps|likely|should|trying|suppose|previously|towards?|assume|assuming|unsure|presumably|need to make sure|want to|to reach|to get closer)\b",context)
    if not any(asserted(m) for m in quotes):return False
    q=c['quote'].lower().replace('northwest','north-west').replace('southwest','south-west').replace('northeast','north-east').replace('southeast','south-east')
    o=c['object']; region=c['region']
    if re.search(r"\b(maybe|might|if|probably|possibly|guess|seems?|perhaps|likely|should|trying|suppose|previously|was|were|before|could|thought|towards?|assume|assuming|unsure|presumably)\b|\?",q):return False
    if not c['exists'] or re.search(r"\b(no|not|isn't|without)\b",q):return False
    obj={'FACING':'facing','crafting_table':r'(?:crafting )?(?:table|bench)','tree':'tree','stone':'stone'}.get(o,o)
    if not re.search(r'\b(?:'+obj+r')s?\b',q):return False
    if re.search(r'(left|right) of (?:the |a )(?:table|tree|water)',q) or 'on the top and right' in q:return False
    if region=='F':
        return re.search(r'\bfacing (?:the |a |an )?(?:'+obj+r')\b',q) is not None
    if c['distance']=='ADJ' and not re.search(r'next to|adjacent|one (?:tile|block|step)|immediately',q):return False
    if region=='ANY':return True
    return all(re.search(r'\b(?:'+D[d]+r')\b',q) for d in region)
def write(source):
    rows=records(OUT/'results.jsonl')
    states={(s['ep'],s['turn']):s for s in records(OUT/'visible-states.jsonl')}
    grouped=defaultdict(list); entries=[]; sources={}
    for r in rows:
        k=r['ep'],r['turn']; state=states[k]
        if k[0] not in sources:sources[k[0]]=records(source/k[0]/'steps.jsonl')
        thought=sources[k[0]][k[1]-1]['thinking']
        seen=set();verified=[]
        for c in r['claims']:
            if c['check']!='verified_mismatch' or not explicit(c,thought):continue
            sig=tuple(c[a] for a in ('object','region','distance','exists'))
            if sig in seen:continue
            seen.add(sig);verified.append(c)
            obj=c['object']
            pos=state['mobs'].get(obj) if obj in ('cow','zombie','skeleton') else [(x-4,y-3) for y,tile_row in enumerate(state['grid']) for x,v in enumerate(tile_row) if v==obj]
            front={'up':(0,-1),'down':(0,1),'left':(-1,0),'right':(1,0)}[state['facing']]
            fx,fy=front
            face_target=state['grid'][3+fy][4+fx]
            entries.append(dict(actual_object_offsets=json.dumps(pos or []),actual_facing=state['facing'],terrain_in_front=face_target,episode=k[0],turn=k[1],action=r['action'],object=c['object'],region=c['region'],distance=c['distance'],quote=c['quote']))
        grouped[k[0]].append((r,verified))
    with (OUT/'flagged-claims.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=entries[0]);w.writeheader();w.writerows(entries)
    return grouped,entries
if __name__=='__main__':
    g,e=write(Path(sys.argv[1]))
    print('claims',len(e),'turns',len(set((v['episode'],v['turn']) for v in e)),Counter(v['object'] for v in e))
    for ep,data in g.items():
        print(ep,len(data),sum(bool(cs) for _,cs in data),sum(any(c['object']=='tree' for c in cs) for _,cs in data))
