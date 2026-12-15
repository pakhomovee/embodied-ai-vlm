"""Ask Nanbeige questions about a fixed Craftax board. Run from the repository root."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen
import play

import base64
import dataclasses
import io
import jax
import numpy as np
from PIL import Image
from craftax.craftax_classic.constants import Action, BlockType
from craftax.craftax_classic.renderer import render_craftax_pixels
from craftax.craftax_env import make_craftax_env_from_name

# Fixed seeds make the ten independently generated game states reproducible.
env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", auto_reset=False)
reset = jax.jit(lambda key: env.reset(key, env.default_params)[1])
render = jax.jit(lambda state: render_craftax_pixels(state, 16))

codes = {"GRASS": "gr", "WATER": "wa", "STONE": "st", "TREE": "tr", "WOOD": "wo", "PATH": "pa", "COAL": "cl", "IRON": "ir", "DIAMOND": "di", "CRAFTING_TABLE": "ta", "FURNACE": "fu", "SAND": "sa", "LAVA": "la", "PLANT": "pn", "RIPE_PLANT": "rp", "INVALID": "??", "OUT_OF_BOUNDS": "??"}
legend = {value: key.lower().replace("_", " ") for key, value in codes.items()}
legend.update({"pu": "player facing up", "pd": "player facing down", "pl": "player facing left", "pr": "player facing right", "co": "cow", "zo": "zombie", "sk": "skeleton", "ar": "arrow", "??": "unknown"})
LEGEND = ", ".join(f"{code} = {legend[code]}" for code in sorted(legend))

def make_board(game):
    terrain = np.asarray(game.map)
    row, col = map(int, game.player_position)
    grid = []
    for dr in range(-3, 4):
        line = []
        for dc in range(-4, 5):
            y, x = row + dr, col + dc
            line.append(codes.get(BlockType(int(terrain[y, x])).name, "??") if 0 <= y < terrain.shape[0] and 0 <= x < terrain.shape[1] else "??")
        grid.append(line)
    for attr, code in (("cows", "co"), ("zombies", "zo"), ("skeletons", "sk"), ("arrows", "ar")):
        mobs = getattr(game, attr)
        for pos, active in zip(np.asarray(mobs.position), np.asarray(mobs.mask)):
            y, x = int(pos[0]) - row + 3, int(pos[1]) - col + 4
            if active and 0 <= y < 7 and 0 <= x < 9:
                grid[y][x] = code
    grid[3][4] = {"UP": "pu", "DOWN": "pd", "LEFT": "pl", "RIGHT": "pr"}[Action(int(game.player_direction)).name]
    board = "   " + " ".join(f"{chr(65 + x):>2}" for x in range(9)) + "\n" + "\n".join(f"{y + 1:>2} " + " ".join(line) for y, line in enumerate(grid))
    stats = ", ".join(f"{name} {int(getattr(game, 'player_' + name))}" for name in ("health", "food", "drink", "energy"))
    inventory = ", ".join(f"{field.name} {int(getattr(game.inventory, field.name))}" for field in dataclasses.fields(game.inventory) if int(getattr(game.inventory, field.name))) or "empty"
    direction = Action(int(game.player_direction)).name.lower()
    return f"{board}\nPLAYER DIRECTION: {direction}\nSTATS: {stats}\nINVENTORY: {inventory}"

frames, boards = [], []
for index in range(1):
    game = reset(jax.random.split(jax.random.PRNGKey(play.SEED + index))[1])
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(render(game), dtype=np.uint8)).save(buffer, format="PNG")
    frames.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
    boards.append(f"BOARD {index + 1}:\n{make_board(game)}")
STATE = f"LEGEND: {LEGEND}\n\nColumns are labeled A–I from left to right; rows are labeled 1–7 from top to bottom.\n\n" + "\n\n".join(boards)
INTRO = (play.PROMPTS / 'system.txt').read_text().split('## Output')[0] + '\nAnswer questions about the ten numbered fixed boards. Keep answers very short and concise. Do not select actions unless asked.'
PAGE = '''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Craftax board questions</title><style>
:root{color-scheme:dark;font-family:system-ui,sans-serif;background:#10141a;color:#e9edf3}body{max-width:1900px;margin:auto;padding:20px}h1{font-size:1.6rem;margin:0 0 18px}h2{font-size:1rem;margin:0 0 12px;color:#abc6df}.layout{display:grid;grid-template-columns:minmax(240px,1fr) minmax(330px,1.3fr) minmax(260px,.8fr);gap:14px;align-items:start}.panel{background:#1a222c;border:1px solid #344153;border-radius:10px;padding:16px;min-width:0}.scroll{max-height:calc(100vh - 135px);overflow:auto}.frame{margin:0 0 18px}.frame h3{font-size:.95rem;margin:0 0 8px;color:#f0c77a}img{width:100%;image-rendering:pixelated;background:#101820}.prompt{white-space:pre-wrap;overflow-wrap:anywhere;background:#121820;border:1px solid #344153;border-radius:8px;padding:12px;font:13px/1.5 ui-monospace,monospace}.intro{color:#c6d6e8}.legend{color:#f0c77a}.board{color:#a5dda5}.board-title{color:#8ed3ff;font-weight:bold}textarea{width:100%;box-sizing:border-box;background:#121820;color:#e9edf3;border:1px solid #51647c;border-radius:8px;padding:10px;font:14px/1.5 ui-monospace,monospace;resize:vertical;min-height:110px}button{border:1px solid #51647c;background:#25364a;color:#fff;padding:10px 17px;border-radius:7px;cursor:pointer;font-size:1rem;margin:12px 0}button:hover{background:#34506d}button:disabled{opacity:.5}pre{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.5;margin:0}.answer{background:#121820;border:1px solid #344153;border-radius:8px;padding:12px;min-height:3em}@media(max-width:1000px){.layout{grid-template-columns:1fr}.scroll{max-height:70vh}}
</style></head><body><h1>Craftax board questions</h1><main class="layout"><section class="panel"><h2>Game views</h2><div id="frames" class="scroll"></div></section><section class="panel"><h2>Shared prompt sent to the model</h2><div id="prompt" class="prompt scroll"></div></section><section class="panel"><h2>Ask Nanbeige</h2><textarea id="question" placeholder="What is immediately to the player's left in board 1?"></textarea><div><button id="ask" onclick="ask()">Ask</button></div><h2>Answer</h2><pre id="answer" class="answer"></pre></section></main><script>
const frames=FRAMES_JSON, intro=INTRO_JSON, legend=LEGEND_JSON, boards=BOARDS_JSON;
const frameList=document.querySelector('#frames'); frames.forEach((frame,i)=>{const item=document.createElement('div');item.className='frame';const title=document.createElement('h3');title.textContent='Board '+(i+1);const img=document.createElement('img');img.src='data:image/png;base64,'+frame;img.alt='Craftax board '+(i+1);item.append(title,img);frameList.append(item)});
const prompt=document.querySelector('#prompt');function part(text,cls){const node=document.createElement('span');node.className=cls;node.textContent=text;prompt.append(node)}part(intro+'\\n\\n','intro');part('LEGEND: '+legend+'\\n\\n','legend');part('Columns are labeled A–I from left to right; rows are labeled 1–7 from top to bottom.\\n\\n','intro');boards.forEach((board,i)=>{let split=board.indexOf('\\n');part(board.slice(0,split)+'\\n','board-title');part(board.slice(split+1)+(i<boards.length-1?'\\n\\n':''),'board')});
async function ask(){const out=document.querySelector('#answer'),button=document.querySelector('#ask');out.textContent='Thinking…';button.disabled=true;try{const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:document.querySelector('#question').value})});const data=await r.json();out.textContent=data.answer||data.error}catch(e){out.textContent=String(e)}finally{button.disabled=false}}
</script></body></html>'''.replace('FRAMES_JSON', json.dumps(frames)).replace('INTRO_JSON', json.dumps(INTRO)).replace('LEGEND_JSON', json.dumps(LEGEND)).replace('BOARDS_JSON', json.dumps(boards))

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        data = PAGE.encode()
        self.send_response(200); self.send_header('Content-Type', 'text/html; charset=utf-8'); self.end_headers(); self.wfile.write(data)

    def do_POST(self):
        try:
            data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            payload = {'model': play.MODEL, 'stream': False, 'think': False, 'keep_alive': '30m', 'messages': [{'role': 'system', 'content': INTRO + '\n\n' + STATE}, {'role': 'user', 'content': data['question']}], 'options': {'temperature': 0, 'num_ctx': play.CONTEXT}}
            request = Request(play.OLLAMA_URL, data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
            with urlopen(request, timeout=300) as response:
                result = {'answer': json.load(response)['message']['content']}
        except Exception as exc:
            result = {'error': str(exc)}
        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers(); self.wfile.write(json.dumps(result).encode())

if __name__ == '__main__':
    print('Open http://127.0.0.1:8766', flush=True)
    ThreadingHTTPServer(('127.0.0.1', 8766), Handler).serve_forever()
