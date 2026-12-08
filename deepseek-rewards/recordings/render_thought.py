from pathlib import Path
import tempfile,subprocess,json,math
from PIL import Image,ImageDraw,ImageFont
from imageio_ffmpeg import get_ffmpeg_exe
root=Path(__file__).parent
ep=root/'qwen3vl8b-cap1024-g0/s1-r0'
rows=list(map(json.loads,(ep/'steps.jsonl').read_text().splitlines()))
meta=json.loads((ep/'meta.json').read_text())
ratings={r['turn']:r['score'] for r in map(json.loads,Path('deepseek-pilot/ratings.jsonl').read_text().splitlines()) if r['seed']==1}
out=Path('replays-8b/cap1024-seed1-thinking.mp4').resolve()
ff=get_ffmpeg_exe(); clock=0; manifest=['ffconcat version 1.0']; chapters=[';FFMETADATA1']
fonts={}
def font(n,b=False):
 if (n,b) not in fonts:fonts[n,b]=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if b else '')+'.ttf',n)
 return fonts[n,b]
def wrap(words,width,f):
 lines=[];line=''
 for w in words:
  candidate=(line+' '+w).strip()
  if line and f.getlength(candidate)>width:lines.append(line);line=w
  else:line=candidate
 if line:lines.append(line)
 return lines
with tempfile.TemporaryDirectory(dir=root) as temp:
 d=Path(temp)
 for i,r in enumerate(rows):
  t=i+1;start=clock
  lines=wrap(r['thinking'].split(),857,font(26))
  assert ' '.join(lines)==' '.join(r['thinking'].split())
  pages=[lines[k:k+16] for k in range(0,len(lines),16)] or [['']]
  for j,page in enumerate(pages):
   im=Image.new('RGB',(1440,800),'#10212a');dr=ImageDraw.Draw(im)
   def txt(x,y,s,n=23,b=False,c='#eef5f3'):dr.text((x,y),s,font=font(n,b),fill=c)
   txt(28,20,'Craftax Classic   /   Qwen3-VL-8B-Thinking',32,True)
   txt(28,72,f'Seed 1    •    Turn {t} / 60    •    Thinking cap 1,024',22)
   txt(28,129,'BEFORE ACTION',17,True,'#a2c2bd');txt(276,129,'AFTER ACTION',17,True,'#a2c2bd')
   for x,fr in [(28,r['frame']),(276,rows[t]['frame'] if t<len(rows) else meta['final_frame'])]:
    with Image.open(ep/'frames'/fr) as img:im.paste(img.convert('RGB').resize((236,236),Image.Resampling.NEAREST),(x,162))
   txt(28,430,'ACTION',17,True,'#a2c2bd');txt(28,455,r['action'],33,True)
   txt(28,523,'GAME OUTCOME',17,True,'#a2c2bd')
   for k,line in enumerate(wrap(r['result'].split(),466,font(22))):txt(28,552+k*30,line,22)
   txt(28,666,f"Native reward  {r['reward']:+.1f}",22)
   txt(28,705,'DeepSeek judge  '+(f'{ratings[t]:+d}' if t in ratings else 'unscored'),22)
   dr.line((532,129,532,762),fill='#42616a')
   txt(554,129,f'RECORDED THINKING     {j+1} / {len(pages)}',18,True,'#9de6c8')
   for k,line in enumerate(page):txt(554,175+36*k,line,26)
   seconds=max(3,math.ceil(len(' '.join(page).split())/4.2))
   name=f't{t:02}-p{j+1:02}.png';im.save(d/name)
   manifest.extend([f"file '{name}'",'option framerate 1',f'duration {seconds}'])
   clock+=seconds
  chapters+=['[CHAPTER]','TIMEBASE=1/1',f'START={start}',f'END={clock}',f"title=Turn {t} - {r['action']}"]
  if t==42:print('loop begins',start,flush=True)
 manifest.extend([f"file '{name}'",'option framerate 1'])
 (d/'frames.txt').write_text('\n'.join(manifest)+'\n')
 (d/'chapters.txt').write_text('\n'.join(chapters)+'\n')
 subprocess.run([ff,'-v','error','-y','-safe','0','-f','concat','-i',str(d/'frames.txt'),'-f','ffmetadata','-i',str(d/'chapters.txt'),'-map','0:v','-map_chapters','1','-vf','fps=1','-t',str(clock),'-c:v','libx264','-threads','3','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],check=True)
 result=subprocess.check_output([ff,'-v','error','-xerror','-i',str(out),'-map','0:v:0','-progress','pipe:1','-f','null','-'],text=True)
 assert f'frame={clock}\n' in result
 print('verified seconds',clock,'bytes',out.stat().st_size)
