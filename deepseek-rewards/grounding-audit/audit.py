"""Audit grounded assertions in saved Qwen traces. Local DeepSeek API calls only."""
import argparse
import base64
import concurrent.futures
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

OUT=Path(__file__).parent
MODEL='deepseek-flash'
SYSTEM="""Audit the Qwen player's CURRENT visual claims in its untrusted recorded thought. You get up to ten chronological pre-action images and action labels ending on the target turn. Extract up to three distinct concrete assertions the thought ultimately retains about where a named object IS or IS NOT in the CURRENT view, or about the player's CURRENT facing direction. Prioritize a premise for its chosen action and tree claims. Do not repair a claim using the image: encode WHAT QWEN SAID even if it is visibly false. Use the images to resolve references and distinguish map from inventory. Exclude guesses, conditionals, alternatives later corrected, desires, plans to turn/move, and memories that do not assert current visibility. Never infer absence from silence. Quote a short exact verbatim substring sufficient to support object, region, polarity and proximity. If vague, omit rather than add precision. The player is the origin. Region U/D/L/R = anywhere in that half-plane (not necessarily straight); UL/UR/DL/DR = quadrants; ANY = anywhere; F = currently faced adjacent cell. For vague 'near', use distance ANY. Only use distance ADJ for explicitly immediately adjacent/one tile away (any of eight neighbors). For statements about the player's facing, use object FACING, region U/D/L/R, distance ANY. Objects allowed: tree, stone, water, grass, sand, crafting_table, furnace, coal, iron, diamond, plant, cow, zombie, skeleton, FACING. Use exists true for presence, false for explicit absence. A table in inventory, a tool or gray rock-like sprite is not itself a map tile claim. Return JSON {"claims":[{"quote":"...","object":"tree","region":"UL","distance":"ANY","exists":true}]} or an empty list. No other fields."""
REGIONS={'U','D','L','R','UL','UR','DL','DR','ANY','F'}
OBJECTS=set('tree stone water grass sand crafting_table furnace coal iron diamond plant cow zombie skeleton FACING'.split())
def call(messages,key,tokens=650, *, on_usage=None):
    payload=dict(model=MODEL,messages=messages,temperature=0,thinking={'type':'disabled'},max_tokens=tokens,response_format={'type':'json_object'})
    req=urllib.request.Request('https://api.deepseek.com/chat/completions',data=json.dumps(payload).encode(),
        headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req,timeout=100) as response: result=json.load(response)
            if on_usage is not None:
                on_usage(result.get('usage', {}))
            return json.loads(result['choices'][0]['message']['content']),result.get('usage',{})
        except urllib.error.HTTPError as e:
            if e.code not in (429,500,502,503,504) or attempt==4:raise RuntimeError('API HTTP '+str(e.code)) from None
        except (urllib.error.URLError,TimeoutError,json.JSONDecodeError):
            if attempt==4:raise
        time.sleep(2**attempt)
def single(job,key):
    ep,i,rows,imgs=job
    content=[]
    for j in range(max(0,i-9),i+1):
        content.extend([{'type':'text','text':f'Turn {j+1}, action {rows[j]["action"]}'},
                        {'type':'image_url','image_url':{'url':imgs[j]}}])
    content.append({'type':'text','text':'Recorded thought on the final turn:\n'+rows[i]['thinking']})
    data,usage=call([{'role':'system','content':SYSTEM},{'role':'user','content':content}],key)
    if not isinstance(data.get('claims'),list): raise ValueError('missing claims array')
    return dict(ep=ep,turn=i+1,action=rows[i]['action'],claims=data['claims'],tokens=usage.get('total_tokens'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);args=p.parse_args()
    key=(Path.home()/'.credentials/deepseek.key').read_text().strip()
    dst=OUT/'extractions.jsonl';done={(r['ep'],r['turn']) for r in map(json.loads,dst.read_text().splitlines())} if dst.exists() else set()
    jobs=[]
    for f in sorted(args.source.glob('qwen*/s*/steps.jsonl')):
        rows=list(map(json.loads,f.read_text().splitlines()));ep=f.parent.relative_to(args.source).as_posix()
        imgs=['data:image/png;base64,'+base64.b64encode((f.parent/'frames'/r['frame']).read_bytes()).decode() for r in rows]
        jobs.extend((ep,i,rows,imgs) for i in range(len(rows)) if (ep,i+1) not in done)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool, dst.open('a',buffering=1) as out:
        futures=[pool.submit(single,j,key) for j in jobs]
        for n,f in enumerate(concurrent.futures.as_completed(futures),1):
            try: out.write(json.dumps(f.result())+'\n')
            except Exception as exc:print(type(exc).__name__,str(exc)[:80],flush=True)
            if n%60==0:print(n,'of',len(jobs),flush=True)
