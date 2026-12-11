"""Create an interactive, self-contained browser view of a generated dataset.

Edit DATA to point at a different dataset, then run `python viewer.py`.
"""
import base64
import io
import hashlib
import json
import webbrowser
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "records.jsonl"
OUTPUT = DATA.parent / "viewer.html"
STATES = DATA.parent / "states.npz"

HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Craftax branch viewer</title>
<style>
:root{font-family:system-ui,sans-serif;color:#e7edf5;background:#111827}body{max-width:1200px;margin:2rem auto;padding:0 1rem}h1{margin-bottom:.2rem}p{color:#9caec5}select,button,input{font:inherit}select,button{background:#26364b;color:#fff;border:1px solid #52657b;border-radius:5px;padding:.5rem}button{cursor:pointer}.layout{display:grid;grid-template-columns:280px 1fr;gap:1rem}.panel{background:#1b2738;padding:1rem;border-radius:8px}.branches{display:flex;flex-direction:column;gap:.5rem}.branches button{text-align:left}.branches button.active{border-color:#71d4ba;background:#284e50}.reward{color:#a9e5bd;font-weight:600}.controls{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap}input[type=range]{flex:1;min-width:120px}pre{white-space:pre-wrap;line-height:1.5;overflow:auto;color:#e0e9f6}.grid{font-size:1.2rem;letter-spacing:.08em}.meta{color:#aabbd0}#game{display:block;max-width:100%;width:576px;image-rendering:pixelated;margin:1rem 0;border-radius:4px}details{color:#aabbd0}@media(max-width:700px){.layout{grid-template-columns:1fr}}
</style></head><body><h1>Craftax branches</h1><p>Choose a start state and branch, then step through the rollout. Reward labels show the final step's environment reward.</p>
<div class="controls"><label for="goalFilter">Goal</label><select id="goalFilter"><option value="">All goals</option></select><button id="prevState">← State</button><label for="state">Start state</label><select id="state"></select><button id="nextState">State →</button><span id="summary" class="meta"></span></div><br>
<div class="layout"><aside class="panel"><strong>Branches</strong><p>Goal · final reward · length</p><div id="branches" class="branches"></div></aside><main class="panel"><h2 id="title"></h2><div id="details" class="meta"></div><hr><div class="controls"><button id="prev">← Previous</button><input id="step" type="range" min="0" value="0"><button id="next">Next →</button><button id="play">Play</button><span id="stepLabel"></span></div><p id="action"></p><img id="game" alt="Craftax game frame"><details><summary>Text observation</summary><pre id="observation"></pre></details></main></div>
<script>
const records = __DATA__;
const actions=['NOOP','LEFT','RIGHT','UP','DOWN','DO','SLEEP','PLACE_STONE','PLACE_TABLE','PLACE_FURNACE','PLACE_PLANT','MAKE_WOOD_PICKAXE','MAKE_STONE_PICKAXE','MAKE_IRON_PICKAXE','MAKE_WOOD_SWORD','MAKE_STONE_SWORD','MAKE_IRON_SWORD'];
const $=id=>document.getElementById(id); const groups=new Map();
for(const r of records){if(!groups.has(r.state_id))groups.set(r.state_id,[]);groups.get(r.state_id).push(r)}
let selected=null, timer=null;
for(const goal of [...new Set(records.map(r=>r.goal_id))].sort()){const o=document.createElement('option');o.value=goal;o.textContent=goal;$('goalFilter').append(o)}
function filterStates(){const goal=$('goalFilter').value;const previous=$('state').value;$('state').replaceChildren();for(const [id,rs] of groups){if(goal&&!rs.some(r=>r.goal_id===goal))continue;const o=document.createElement('option');o.value=id;o.textContent=`${id} (${rs.length} branches)`;$('state').append(o)}if([...$('state').options].some(o=>o.value===previous))$('state').value=previous;chooseState()}
$('summary').textContent=`${records.length} rollouts · ${groups.size} states · average length ${(records.reduce((s,r)=>s+r.num_steps,0)/records.length).toFixed(2)} steps`;
function stop(){clearInterval(timer);timer=null;$('play').textContent='Play'}
function chooseState(){stop();const rs=groups.get($('state').value);$('branches').replaceChildren();rs.forEach((r,i)=>{const b=document.createElement('button');b.textContent=`${r.goal_id} · reward ${r.rewards.at(-1).toFixed(3)} · ${r.num_steps} steps`;b.onclick=()=>chooseBranch(i);$('branches').append(b)});chooseBranch(0)}
function chooseBranch(i){stop();selected=groups.get($('state').value)[i];[...$('branches').children].forEach((b,j)=>b.classList.toggle('active',i===j));$('step').max=selected.num_steps;$('step').value=0;$('title').textContent=selected.instruction_templates.join(' / ');$('details').textContent=`Goal: ${selected.goal_id} · final reward: ${selected.rewards.at(-1).toFixed(3)} · total reward: ${selected.rewards.reduce((a,b)=>a+b,0).toFixed(3)} · base step: ${selected.base_step}`;draw()}
function draw(){const n=Number($('step').value);$('stepLabel').textContent=`Step ${n} / ${selected.num_steps}`;$('game').src=selected.frames[n];$('observation').textContent=selected.observations[n].text;$('action').textContent=n===0?'Start state':`Action: ${actions[selected.actions[n-1]] ?? selected.actions[n-1]} · reward: ${selected.rewards[n-1].toFixed(3)}`}
$('goalFilter').onchange=filterStates;$('prevState').onclick=()=>{ $('state').selectedIndex=Math.max(0,$('state').selectedIndex-1);chooseState()};$('nextState').onclick=()=>{ $('state').selectedIndex=Math.min($('state').options.length-1,$('state').selectedIndex+1);chooseState()};$('state').onchange=chooseState;$('step').oninput=()=>{stop();draw()};$('prev').onclick=()=>{stop();$('step').value=Math.max(0,Number($('step').value)-1);draw()};$('next').onclick=()=>{stop();$('step').value=Math.min(selected.num_steps,Number($('step').value)+1);draw()};$('play').onclick=()=>{if(timer){stop();return}if(Number($('step').value)>=selected.num_steps)$('step').value=0;$('play').textContent='Pause';timer=setInterval(()=>{if(Number($('step').value)>=selected.num_steps){stop();return}$('step').value=Number($('step').value)+1;draw()},500)};
filterStates();
</script></body></html>'''


def render_frames(records):
    """Replay with the recorded step keys and render Craftax's own pixel view."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from PIL import Image
    from craftax.craftax_env import make_craftax_env_from_name
    from craftax.craftax_classic.constants import BLOCK_PIXEL_SIZE_IMG
    from craftax.craftax_classic import renderer

    if not STATES.exists():
        raise SystemExit(f"State checkpoints not found: {STATES}")
    env = make_craftax_env_from_name('Craftax-Classic-Symbolic-v1', auto_reset=False)
    params = env.default_params
    _, template = env.reset(jax.random.PRNGKey(0), params)
    leaves, tree = jax.tree.flatten(template)
    step = jax.jit(lambda key, state, action: env.step(key, state, action, params))
    if hasattr(renderer, 'make_craftax_pixel_renderer'):
        render = jax.jit(renderer.make_craftax_pixel_renderer(BLOCK_PIXEL_SIZE_IMG))
    else:
        render = jax.jit(lambda state: renderer.render_craftax_pixels(state, BLOCK_PIXEL_SIZE_IMG))
    with np.load(STATES, allow_pickle=False) as checkpoints:
        for number, record in enumerate(records, 1):
            state = jax.tree.unflatten(tree, [jnp.asarray(checkpoints[f"{record['state_id']}_{i}"]) for i in range(len(leaves))])
            frames = []
            for index in range(record['num_steps'] + 1):
                pixels = np.asarray(render(state), dtype=np.uint8)
                buffer = io.BytesIO()
                Image.fromarray(pixels).save(buffer, format='PNG')
                frames.append('data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii'))
                if index < record['num_steps']:
                    key = jnp.asarray(record['rng_info']['step_keys'][index], dtype=jnp.uint32)
                    _, state, _, _, _ = step(key, state, record['actions'][index])
            digest = hashlib.sha256()
            for leaf in jax.tree.leaves(state):
                array = np.asarray(leaf)
                digest.update(str(array.dtype).encode())
                digest.update(str(array.shape).encode())
                digest.update(array.tobytes())
            if digest.hexdigest() != record['final_state_hash']:
                raise SystemExit('Replay differs from the saved rollout. Use the Craftax/JAX environment that generated the dataset; see README.md.')
            record['frames'] = frames
            print(f"Rendered {number}/{len(records)} rollouts", flush=True)


def main():
    if not DATA.exists():
        raise SystemExit(f"Dataset not found: {DATA}. Generate data first or edit DATA in viewer.py.")
    with DATA.open() as file:
        records = [json.loads(line) for line in file if line.strip()]
    if not records:
        raise SystemExit(f"No branch records in {DATA}.")
    render_frames(records)
    # Escape '<' so a string in a record cannot terminate the script element.
    payload = json.dumps(records, ensure_ascii=True).replace('<', r'\u003c')
    OUTPUT.write_text(HTML.replace('__DATA__', payload), encoding='utf-8')
    print(f"Saved {OUTPUT} ({len(records)} rollouts).")
    if not webbrowser.open(OUTPUT.as_uri()):
        print("Open this HTML file in your browser.")


if __name__ == '__main__':
    main()
