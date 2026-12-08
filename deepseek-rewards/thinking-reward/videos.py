"""Burn the per-turn grounding scores into all existing MP4 editions, preserving timing and chapters."""
import argparse
import concurrent.futures
import json
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from imageio_ffmpeg import get_ffmpeg_exe

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
FF=get_ffmpeg_exe()
def stamp(t):
    return f'{int(t)//3600}:{int(t)%3600//60:02}:{int(t)%60:02}.{round((t%1)*100):02}'

def overlay(path,rows,judged):
    pilot=path.parent.name=='deepseek-pilot'
    thought='thinking' in path.name
    width,height=(1080,640) if pilot else (1440,800) if thought else (1120,640)
    if path.name.endswith('seed1-thinking.mp4'):
        meta=subprocess.check_output([FF,'-v','error','-i',str(path),'-f','ffmetadata','-'],text=True)
        chapters=re.findall(r'TIMEBASE=(\d+)/(\d+)\nSTART=(\d+)\nEND=(\d+)',meta)
        times=[(int(a)*int(s)/int(b),int(a)*int(e)/int(b)) for a,b,s,e in chapters]
    else:
        times=[];start=0
        for r in rows:
            length=(4 if r['turn'] in judged else .5) if pilot else 1
            times.append((start,start+length));start+=length
    assert len(times)==len(rows)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        tmp=Path(tmp);ass=tmp/'reward.ass'
        header=f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height+72}
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Line,DejaVu Sans,23,&H00EAF7FA,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,18,8,2,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
        lines=[]
        for r,(a,b) in zip(rows,times):
            text=f"Thinking {r['thinking']:+.2f}     Bonus {r['bonus']:+.2f}     Penalty {r['penalty']:+.2f}     Native + thinking {r['combined']:+.2f}"
            evidence=next((c['evidence'] for c in r['claims'] if c['verdict']=='contradicted'),r['bonus_reason'])
            second=f"Turn {r['turn']}   ·   {evidence}"
            lines.append(f'Dialogue: 0,{stamp(a)},{stamp(b)},Line,,0,0,0,,{{\\pos(18,{height+6})}}{text}\\N{second}')
        ass.write_text(header+'\n'.join(lines)+'\n')
        dest=tmp/path.name
        vf=f'crop={width}:{height}:0:0,pad={width}:{height+72}:0:0:color=0x203743,ass={ass}'
        subprocess.run([FF,'-v','error','-xerror','-i',str(path),'-map','0:v:0','-map_chapters','0','-vf',vf,'-threads','2','-preset','veryfast','-crf','18','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],check=True)
        log=subprocess.check_output([FF,'-v','error','-xerror','-i',str(dest),'-map','0:v:0','-progress','pipe:1','-f','null','-'],text=True)
        fps=1 if thought else 12
        if int(re.findall(r'^frame=(\d+)',log,re.M)[-1])!=round(fps*times[-1][1]):raise ValueError(path)
        dest.replace(path)
    print(path.name,flush=True)
if __name__=='__main__':
    by=defaultdict(list)
    for r in map(json.loads,(HERE/'scores.jsonl').read_text().splitlines()):
        cap,seed=re.search(r'cap(\d+).*?/s(\d+)',r['ep']).groups();by[int(cap),int(seed)].append(r)
    judged=defaultdict(set)
    for r in map(json.loads,(ROOT/'deepseek-pilot/ratings.jsonl').read_text().splitlines()):judged[r['seed']].add(r['turn'])
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures=[]
        for path in sorted([*(ROOT/'replays-8b').glob('*.mp4'),*(ROOT/'deepseek-pilot').glob('*.mp4')]):
            cap=re.search(r'cap(\d+)',path.name);seed=int(re.search(r'seed(\d+)',path.name)[1])
            futures.append(pool.submit(overlay,path,by[int(cap[1]) if cap else 1024,seed],judged[seed]))
        for f in futures:f.result()
