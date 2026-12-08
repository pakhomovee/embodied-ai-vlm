import ast, io, json, subprocess, re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from imageio_ffmpeg import get_ffmpeg_exe
out=Path('deepseek-pilot')
tree=ast.parse((out/'annotate.py').read_text())
prompt=next(n.value.value for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='PROMPT')
(out/'prompt.md').write_text('# DeepSeek Craftax reward prompt\n\n## System message used for the pilot\n\n'+prompt+'\n\n## Request format\n\nEach user message supplied up to ten consecutive pre-action images in chronological order. Each image was followed by the text `Turn {turn}. Action {action}. Observed result: {result}.` The model scored the final turn. The pilot used `deepseek-flash` with temperature 0 and thinking disabled.\n\n## Proposed addition for a future comparison\n\nThe following sentence was suggested after the pilot and was absent from the MP4 ratings.\n\n> A repeated decision that predictably wastes a turn after the player has already seen it fail deserves −1; use 0 when its usefulness is genuinely unclear.\n')
ratings={(r['seed'],r['turn']):r for r in map(json.loads,(out/'ratings.jsonl').read_text().splitlines())}
fonts={}
def font(size,bold=False):
 key=(size,bold)
 if key not in fonts:fonts[key]=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)
 return fonts[key]
ff=get_ffmpeg_exe()
for seed in sorted({s for s,t in ratings}):
 path=next(Path(__file__).parent.glob(f'*cap1024*/s{seed}-r0/steps.jsonl'))
 rows=list(map(json.loads,path.read_text().splitlines())); meta=json.loads((path.parent/'meta.json').read_text())
 dest=out/f'reward-seed{seed}.mp4'
 cmd=[ff,'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1080x640','-r','2','-i','-','-vf','fps=12','-c:v','libx264','-threads','2','-crf','20','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
 proc=subprocess.Popen(cmd,stdin=subprocess.PIPE); total=0
 for i,r in enumerate(rows):
  t=i+1;j=ratings.get((seed,t)); a=len(r['new_achievements'])
  im=Image.new('RGB',(1080,640),'#11202a');d=ImageDraw.Draw(im)
  def write(x,y,s,size=21,bold=False,c='#eef4f3'):
   d.text((x,y),s,font=font(size,bold),fill=c)
  def label(x,y,s):write(x,y,s,16,True,'#a5c4c9')
  write(24,16,'Craftax  /  DeepSeek reward review',30,True)
  write(24,61,f'Seed {seed}     •     Turn {t} of {len(rows)}     •     {r["action"]}',23)
  label(24,109,'BEFORE');label(337,109,'AFTER')
  for x,name in [(24,r['frame']),(337,rows[t]['frame'] if t<len(rows) else meta['final_frame'])]:
   with Image.open(path.parent/'frames'/name) as src:im.paste(src.convert('RGB').resize((288,288)),(x,140))
  label(665,108,'ACHIEVEMENT REWARD')
  write(665,135,f'+{a}',32,True)
  label(665,202,'DEEPSEEK SCORE')
  score=j['score'] if j else None
  write(665,229,{-1:'−1  Counterproductive',0:'0  Neutral / unclear',1:'+1  Useful',None:'Unscored'}[score],25,True,{-1:'#ffad9d',0:'#efdbac',1:'#97e8c9',None:'#b7c4c8'}[score])
  label(665,300,'ACHIEVEMENT + 0.1 × JUDGE')
  write(665,329,f'{a+.1*score:+.1f}' if j else '—',32,True)
  if j:write(665,390,f"Judge context: {j['frames']} frame"+('s' if j['frames']!=1 else ''),18)
  label(24,446,'RECORDED OUTCOME')
  write(24,471,r['result'],20)
  label(24,521,'DEEPSEEK EXPLANATION')
  words=(j['reason'] if j else 'This turn was outside the scored pilot sample.').split()
  line=''; lines=[]
  for word in words:
   add=(line+' '+word).strip()
   if d.textlength(add,font=font(22))>1028:lines.append(line);line=word
   else:line=add
  lines.append(line)
  assert len(lines)<=3
  for k,line in enumerate(lines):write(24,548+k*26,line,22)
  repeats=8 if j else 1
  proc.stdin.write(im.tobytes()*repeats);total+=repeats
 proc.stdin.close();assert proc.wait()==0
 decoded=subprocess.check_output([ff,'-v','error','-xerror','-i',str(dest),'-progress','pipe:1','-f','null','-'],text=True)
 assert int(re.findall(r'^frame=(\d+)',decoded,re.M)[-1])==total*6
 print(seed,total/2,'seconds',flush=True)
