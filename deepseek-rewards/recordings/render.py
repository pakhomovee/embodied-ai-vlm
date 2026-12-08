from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,subprocess,textwrap,re
import imageio_ffmpeg
root=Path(__file__).parent
out=Path.cwd()/'replays-8b'
out.mkdir(exist_ok=True)
ff=imageio_ffmpeg.get_ffmpeg_exe()
def font(size,bold=False):
 return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)
fonts={k:font(*v) for k,v in {'title':(29,True),'large':(24,True),'body':(19,False),'small':(16,False),'label':(15,True)}.items()}
for path in sorted(root.glob('qwen*/s*/steps.jsonl')):
 ep=path.parent
 rows=list(map(json.loads,path.read_text().splitlines()))
 m=json.loads((ep/'meta.json').read_text()); cap=int(re.search(r'cap(\d+)',ep.parent.name)[1]); seed=m['seed']
 dest=out/f'cap{cap}-seed{seed}.mp4'
 cmd=[ff,'-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1120x640','-framerate','1','-i','-','-vf','fps=12','-c:v','libx264','-threads','2','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
 proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
 unlocked=[]
 for i,r in enumerate(rows):
  assert r['step']==i
  following=rows[i+1] if i+1<len(rows) else dict(frame=m['final_frame'],stats=m['final_stats'],inventory=m['final_inventory'])
  im=Image.new('RGB',(1120,640),'#101c24'); d=ImageDraw.Draw(im)
  def write(x,y,s,style='body',color='#eaf3f3'):
   d.text((x,y),s,font=fonts[style],fill=color)
  def label(x,y,s):write(x,y,s,'label','#90b7bd')
  write(24,14,'Craftax Classic   /   Qwen3-VL-8B-Thinking','title')
  write(24,55,f'Seed {seed}     •     Thinking cap {cap:,}     •     Turn {i+1} of {len(rows)}')
  label(24,98,'BEFORE ACTION'); label(377,98,'AFTER ACTION')
  for x,n in [(24,r['frame']),(377,following['frame'])]:
   with Image.open(ep/'frames'/n) as obs: im.paste(obs.convert('RGB').resize((336,336),Image.Resampling.NEAREST),(x,126))
  label(740,100,'ACTION');write(740,126,r['action'],'large')
  label(740,179,'NATIVE REWARD   /   TOTAL RETURN')
  write(740,205,f"{r['reward']:+.1f}     /     {r['episode_return']:+.1f}",'large','#9de6c8')
  label(740,261,'VITALS   /   BEFORE → AFTER')
  for j,k in enumerate(['health','food','drink','energy']):
   write(740,289+28*j,k.capitalize());write(855,289+28*j,f"{r['stats'][k]} → {following['stats'][k]}")
  label(740,416,'COMPLETION LENGTH');write(740,441,f"{r['completion_tokens']} tokens")
  d.line((24,480,1095,480),fill='#48626a')
  label(24,491,'RECORDED OUTCOME');write(24,515,r['result'])
  unlocked+=r['new_achievements']
  label(24,556,'NEW ACHIEVEMENT');write(24,579,', '.join(a.replace('_',' ').lower() for a in r['new_achievements']) or '—','body','#9de6c8')
  label(500,556,'INVENTORY AFTER ACTION')
  inv=', '.join(f"{k.replace('_',' ')} ×{v}" for k,v in following['inventory'].items() if v) or 'Empty'
  for j,line in enumerate(textwrap.wrap(inv,56)):write(500,579+j*21,line,'small')
  if i==len(rows)-1:write(740,60,'Ended: '+{'max_steps':'step limit','died':'death'}.get(m['end_reason'],m['end_reason']),'small','#f1cd83')
  d.rectangle((0,633,int(1120*(i+1)/len(rows)),639),fill='#8ddbc2')
  proc.stdin.write(im.tobytes())
 proc.stdin.close();assert proc.wait()==0
 # Decode all frames and count them independently of the source loop.
 progress=subprocess.check_output([ff,'-v','error','-xerror','-i',str(dest),'-progress','pipe:1','-f','null','-'],text=True)
 count=int(re.findall(r'^frame=(\d+)',progress,re.M)[-1]); assert count==len(rows)*12,(dest,count)
 print(dest.name,count,flush=True)
