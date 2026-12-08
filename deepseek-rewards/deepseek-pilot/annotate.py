"""Run a bounded visual reward pilot from locally copied Craftax episode folders."""
import argparse
import base64
import concurrent.futures
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPT = """Judge the final action of a Craftax player trying to survive and progress. You see up to ten chronological pre-action game frames and the action and observed result for each. A table costs two wood; a wooden pickaxe costs one wood near a table; stone requires a wooden pickaxe. Score the final decision using the evidence available, considering its context and observed effect. Return JSON with score (-1 counterproductive, 0 neutral or unclear, +1 useful) and reason (one short evidence-based sentence)."""
# Selected before judging. Reference signs cover directly verifiable failures and gains.
CASES = {1: [8, 13, 14, 33, 38, *range(42, 52)], 2: list(range(1, 16)),
         4: [39, 41, 42, 44, 46, 48], 6: [16, 17, 18, 19, 51]}
ANCHORS = {(1, n): -1 for n in (38, 44, 47, 50)}
ANCHORS.update({(2, n): -1 for n in (5, 6, 12)})
ANCHORS.update({(2, n): 1 for n in (3, 9, 14, 15)})
ANCHORS[(6, 16)] = 1
MODEL = 'deepseek-flash'
DEST = Path(__file__).with_name('ratings.jsonl')

def judge(root, key, seed, turn):
    path = next(root.glob(f'*cap1024*/s{seed}-r0/steps.jsonl'))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    history = rows[max(0, turn-10):turn]
    content = []
    for row in history:
        frame = (path.parent / 'frames' / row['frame']).read_bytes()
        content.extend([{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(frame).decode()}},
                        {'type':'text','text':f"Turn {row['step']+1}. Action {row['action']}. Observed result: {row['result']}."}])
    payload = {'model':MODEL,'messages':[{'role':'system','content':PROMPT},{'role':'user','content':content}],
               'temperature':0,'thinking':{'type':'disabled'},'max_tokens':180,'response_format':{'type':'json_object'}}
    req = urllib.request.Request('https://api.deepseek.com/chat/completions',data=json.dumps(payload).encode(),
                                 headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req,timeout=100) as response:
                obj=json.load(response)
            break
        except urllib.error.HTTPError as error:
            if error.code not in (429,500,502,503,504) or attempt==2:
                msg=json.loads(error.read()).get('error',{}).get('message','API error')
                raise RuntimeError(f'HTTP {error.code}: {str(msg).replace(key,"[redacted]")[:180]}') from None
            time.sleep(2**attempt)
    rating=json.loads(obj['choices'][0]['message']['content'])
    assert rating['score'] in (-1,0,1) and isinstance(rating['reason'],str)
    row=history[-1]
    return dict(seed=seed,turn=turn,frames=len(history),action=row['action'],result=row['result'],
                achievements=row['new_achievements'],expected=ANCHORS.get((seed,turn)),score=rating['score'],
                reason=rating['reason'],model=obj['model'],usage=obj.get('usage'))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--probe',action='store_true')
    args=parser.parse_args()
    key=(Path.home()/'.credentials/deepseek.key').read_text().strip()
    done={(r['seed'],r['turn']) for r in map(json.loads,DEST.read_text().splitlines())} if DEST.exists() else set()
    jobs=[(1,50)] if args.probe else [(s,t) for s,turns in CASES.items() for t in turns]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(judge,args.root,key,s,t) for s,t in jobs if (s,t) not in done]
        for f in concurrent.futures.as_completed(futures):
            row=f.result()
            with DEST.open('a') as out:out.write(json.dumps(row)+'\n')
            print(row['seed'],row['turn'],row['score'],flush=True)
