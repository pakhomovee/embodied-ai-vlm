"""Rebuild the self-contained episode viewer and add the grounding term to the pilot view."""
import argparse
import base64
import collections
import json
import re
from score import HERE,read

def build(source):
    games={}; root=HERE.parent
    scores=collections.defaultdict(list)
    for r in read(HERE/'scores.jsonl'):scores[r['ep']].append(r)
    judges={(r['seed'],r['turn']):r for r in read(root/'deepseek-pilot/ratings.jsonl')}
    pilot={}
    for ep,labels in scores.items():
        folder=source/ep;rows=read(folder/'steps.jsonl');meta=json.loads((folder/'meta.json').read_text())
        cap,seed=re.search(r'cap(\d+).*?/s(\d+)',ep).groups(); steps=[]
        for i,(r,g) in enumerate(zip(rows,labels,strict=True),1):
            judge=judges.get((int(seed),i)) if cap=='1024' else None
            if judge:pilot[f'{seed}/{i}']={k:g[k] for k in ('thinking','bonus','penalty','combined')}
            steps.append(dict(**{k:r[k] for k in ('action','result','thinking','reward','episode_return')},judge=judge,grounding=g))
        names=[r['frame'] for r in rows]+[meta['final_frame']]
        frames=['data:image/png;base64,'+base64.b64encode((folder/'frames'/n).read_bytes()).decode() for n in names]
        games[f'cap{cap}-seed{seed}']=dict(steps=steps,frames=frames)
    html=(HERE/'viewer-template.html').read_text().replace('__DATA__',json.dumps(games,separators=(',',':')).replace('<','\\u003c'))
    (root/'replays-8b').mkdir(exist_ok=True)
    (root/'replays-8b/cap1024-seed1-viewer.html').write_text(html)
    p=root/'deepseek-pilot/reward-review.html'
    if not p.exists():return
    s=p.read_text()
    s=re.sub(r'/\*grounding-data\*/.*?/\*end-grounding-data\*/','',s,flags=re.S)
    s=s.replace("    get('reason').textContent=",'''    /*grounding-data*/const grounding='''+json.dumps(pilot,separators=(',',':'))+''';
    const g=grounding[r.seed+'/'+r.turn];
    get('scores').textContent+=' · Thinking '+signed(g.thinking)+' (bonus '+signed(g.bonus)+', penalty '+signed(g.penalty)+') · Native + thinking '+signed(g.combined);
    /*end-grounding-data*/    get('reason').textContent=''')
    p.write_text(s)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=__import__('pathlib').Path);build(p.parse_args().source)
