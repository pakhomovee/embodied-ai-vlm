"""Reproduce the two-sided reward locally from the cached model labels and simulator grids."""
import argparse
import collections
import json
import re
from pathlib import Path
from extract import HERE, read
from hud import verify_hud

DIRECTIONS={'up':(0,-1),'down':(0,1),'left':(-1,0),'right':(1,0)}
from terrain import MOBS, MAP_OBJECTS, SYNONYMS, observable_names
QUALIFIER=re.compile(r'\b(left|right|above|below|north\w*|south\w*|east\w*|west\w*|top|bottom|upper|lower|near\w*|next|adjacent|surround\w*|ahead|front|behind|corner|cluster|several|many|multiple|both|only|all|scattered|spread|side[s]?|clusters?|gray|grey|one|[0-9]+|two|three|four|five|somewhere else)\b',re.I)
UNCERTAIN=re.compile(r"\b(if|might|maybe|suggests?|may|perhaps|probably|possibly|could|seems?|assuming|guess|should be|need to|trying to)\b",re.I)
def norm(text):
    return ' '.join(text.lower().split())

def quadrant_check(quote, obj, tiles, hidden, state, thought):
    """Recognize simple map-relative diagonals, without borrowing another object's direction."""
    noun = SYNONYMS.get(obj, obj + 's?')
    location = (r'(?P<vertical>top|upper|bottom|lower)[ -]+(?P<horizontal>left|right)'
                r'(?: (?P<extent>corner|area|quadrant))?')
    place = r'(?:in|on|at|to) (?:the )?' + location
    pattern = (r"(?:(?:there is|there are|there's|i see) )?(?:(?:the|a|an|some) )?"
               r'(?:' + noun + r')(?: tiles?)? (?:' +
               r'(?:(?:is|are) )?(?:still )?(?:(?:visible|located) )?' + place + r')[.!]?')
    match = re.fullmatch(pattern, norm(quote))
    if not match:
        return None
    # A model-extracted fragment can end immediately before an alternate location or anchor.
    if re.search(re.escape(norm(quote).rstrip('.!')) +
                 r'\s+(?:of|or|relative to|from|and)\b', norm(thought)):
        return 'abstain', 'location qualifier continues beyond quote', None
    dx = -1 if match['horizontal'] == 'left' else 1
    dy = -1 if match['vertical'] in ('top', 'upper') else 1
    region = ('top' if dy < 0 else 'bottom') + '-' + match['horizontal']
    hits = {p for p in tiles if dx*p[0] > 0 and dy*p[1] > 0}
    visible = hits - hidden
    detail = f'{region}: {len(visible)} visible {obj} tile(s); map offsets {sorted(tiles-hidden)}'
    if not hits:
        return 'contradicted', detail, None
    if not visible:
        return 'abstain', 'matching quadrant terrain obscured', None
    # A quadrant witness proves a simple existential. It may not prove identity,
    # plurality, or a more precise corner claim.
    if match['extent'] == 'corner' or not re.match(r"(?:there is |there's |i see )?(?:a|an) ", norm(quote)):
        return 'abstain', 'quadrant occupied; stronger reading unresolved', None
    return 'supported', detail, ('quadrant', obj, region)


def verify(c,accepted,thought,state):
    """Return verdict, reason and a repeat-credit key independent of wording."""
    quote=c.get('quote',''); obj=c.get('object'); scope=c.get('scope'); pos=c.get('positive')
    def skip(why):return 'abstain',why,None
    if not isinstance(quote,str) or not quote or norm(quote) not in norm(thought):return skip('quote not found')
    if not accepted or c.get('status')!='retained':return skip('unconfirmed, hypothetical or corrected')
    if type(pos)!=bool or obj not in MAP_OBJECTS|MOBS:return skip('outside detector vocabulary')
    if not re.search(r'\b(?:'+SYNONYMS.get(obj,obj+'s?')+r')\b',quote,re.I):return skip('object not explicit in quote')
    if obj=='plant' and re.search(r'\b(?:unripe|ripe) plants?\b',quote,re.I):
        return skip('plant maturity omitted from predicate')
    if UNCERTAIN.search(quote):return skip('conditional or uncertain wording')
    text=norm(thought)
    contexts=[]
    for match in re.finditer(re.escape(norm(quote)),text):
        start=max(text.rfind(mark,0,match.start()) for mark in '.!?')+1
        contexts.append(text[start:match.end()])
    if not any(not UNCERTAIN.search(ctx) for ctx in contexts):return skip('conditional context')
    if re.search(r"\b(was|were|been|had|previous steps?|previously|earlier|last turn|interacted|obtained|collected|placed|icon|sapling|in step|pickaxe|sword|don.t have|doesn.t have|stats?|hud|they have|player has|i have|just collected|tried to|just tried|ended up|used do|want to|need a|need some|inventory)\b",quote,re.I):return skip('past, goal or inventory reading')
    negative=bool(re.search(r"\b(no|not|never|without|cannot|can.t|isn.t|aren.t|don.t|doesn.t)\b",quote,re.I))
    if negative==pos:return skip('polarity not explicit')
    if scope=='view' and not re.search(r"\b(visible|see|shows?|in view|there(?:'s| is| are)|around|can.t see)\b",quote,re.I):
        return skip('current visibility not explicit')
    grid=state['grid']; direction=state['facing']
    mobs={tuple(p):k for k,tiles in state['mobs'].items() for p in tiles}
    hidden=set(mobs)|{(0,0)}
    labels={'plant': {'plant','ripe_plant'}, 'unripe_plant': {'plant'}}.get(obj, {obj})
    if scope=='faced':
        noun=SYNONYMS.get(obj,obj+'s?')
        linked=rf"\bfacing\s+(?:(?:a|an|the|some|another)\s+)?(?:{noun})\b"
        if not re.search(linked,quote,re.I):return skip('faced object not explicit')
        dx,dy=DIRECTIONS[direction];cell=(dx,dy)
        tile=grid[3+dy][4+dx];entity=mobs.get(cell)
        if entity and obj not in MOBS:return skip('terrain obscured by entity')
        actual=entity or tile
        found=actual in labels
        detail=f'Faced tile {direction}: {actual}'
        key=('faced',obj) if pos else None
    elif scope in ('view','qualified') and obj in MAP_OBJECTS:
        tiles={(x-4,y-3) for y,row in enumerate(grid) for x,v in enumerate(row) if v in labels}
        if pos and scope=='qualified':
            regional=quadrant_check(quote,obj,tiles,hidden,state,thought)
            if regional is not None:return regional
        if tiles and not (tiles-hidden):return skip('matching terrain obscured')
        found=bool(tiles)
        specific=bool(re.search(r'\b(?:the|that|same) (?:'+SYNONYMS.get(obj,obj+'s?')+r') (?:is|are) (?:still )?there\b',quote,re.I))
        qualified=scope=='qualified' or specific or bool(QUALIFIER.search(quote))
        if qualified and (found or not pos):return skip('qualification outside validated detectors')
        detail=f'Visible map: {len(tiles-hidden)} {obj} tile(s)'
        key=('view',obj) if pos else None
    else:return skip('outside detector scope')
    return ('supported' if found==pos else 'contradicted'),detail,key

class ObservationHistory:
    """Track facts exposed by every pre-action snapshot, including unmentioned facts."""
    def __init__(self):
        self.observed = set()
        self.visible_tiles = set()

    def update(self, state, row, prior):
        x, y = state['x'], state['y']
        mobs = {tuple(p):kind for kind,coords in state['mobs'].items() for p in coords}
        hidden = set(mobs) | {(0,0)}
        facts = set()
        tiles = set()
        located = set()
        for iy,line in enumerate(state['grid']):
            for ix,block in enumerate(line):
                dx,dy = ix-4,iy-3
                if (dx,dy) in hidden or block not in MAP_OBJECTS:
                    continue
                for obj in observable_names(block):
                    absolute = (x+dx,y+dy,obj)
                    tiles.add(absolute)
                    facts.add(('view',obj))
                    if dx and dy:
                        region = ('top' if dy<0 else 'bottom') + ('-left' if dx<0 else '-right')
                        fact = ('quadrant',obj,region)
                        facts.add(fact)
                        if absolute not in self.visible_tiles:
                            located.add(fact)
        dx,dy = DIRECTIONS[state['facing']]
        faced = mobs.get((dx,dy),state['grid'][3+dy][4+dx])
        facts.update(('faced',name) for name in observable_names(faced))
        hud_changes = set()
        for section in ('inventory','stats'):
            for field,value in row[section].items():
                if type(value) is not int:
                    continue
                fact = ('hud',field,value)
                facts.add(fact)
                if section=='inventory' and value>0:
                    possession = ('possession',field)
                    facts.add(possession)
                    if prior is not None and prior[section].get(field)==0:
                        hud_changes.add(possession)
                if prior is not None and prior[section].get(field) != value:
                    hud_changes.add(fact)
        fresh = facts-self.observed
        self.observed.update(facts)
        self.visible_tiles.update(tiles)
        return {key for key in fresh if
                (key[0] not in ('hud','possession') or key in hud_changes) and
                (key[0]!='quadrant' or key in located)}


def payout(facts, fresh, bonus_turns):
    supported = {key for verdict,_,key in facts if verdict=='supported'}
    eligible = supported & fresh
    bonus = 5 if eligible and bonus_turns<10 else 0
    penalty = -10 if any(verdict=='contradicted' for verdict,_,_ in facts) else 0
    why = 'new observable fact' if bonus else 'episode cap' if eligible else 'no new observable fact' if supported else 'no verified fact'
    return bonus,penalty,why

def build(source, spatial_labels=None, *, hud_labels=None, state_file=None):
    states={(s['ep'],s['turn']):s for s in read(state_file or HERE.parent/'grounding-audit/visible-states.jsonl')}
    labels=read(spatial_labels if spatial_labels is not None else HERE/'claims.jsonl')
    if len(labels)!=len(states) or {(r['ep'],r['turn']) for r in labels}!=states.keys():raise ValueError('incomplete or duplicated labels')
    hud_rows=read(hud_labels or HERE/'hud-claims.jsonl')
    hud={(r['ep'],r['turn']):r for r in hud_rows}
    if hud.keys()!=states.keys() or len(hud_rows)!=len(states):
        raise ValueError('incomplete or duplicated HUD labels')
    episodes={}
    for f in sorted(source.glob('qwen*/s*/steps.jsonl')):
        episodes[f.parent.relative_to(source).as_posix()]=read(f)
    if sum(map(len,episodes.values()))!=len(states):raise ValueError('replay coverage mismatch')
    result=[];prev=None
    for r in sorted(labels,key=lambda v:(v['ep'],v['turn'])):
        ep,i=r['ep'],r['turn']; row=episodes[ep][i-1]
        if ep!=prev:prev=ep;x=y=bonus_turns=0;history=ObservationHistory()
        st=dict(states[ep,i],x=x,y=y);details=[];facts=[]
        for n,c in enumerate(r['claims']):
            verdict,reason,key=verify(c,n in r['accepted'],row['thinking'],st)
            facts.append((verdict,reason,key))
            details.append(dict(**c,verdict=verdict,evidence=reason))
        h=hud[ep,i]
        prior=episodes[ep][i-2] if i>1 else None
        for n,c in enumerate(h['claims']):
            verdict,reason,key=verify_hud(c,n in h['accepted'],row['thinking'],row,prior,i)
            facts.append((verdict,reason,key))
            details.append(dict(**c,scope='hud',verdict=verdict,evidence=reason))
        fresh = history.update(st,row,prior)
        for detail,(verdict,_,key) in zip(details,facts,strict=True):
            detail['new_for_bonus'] = verdict=='supported' and key in fresh
        bonus,penalty,why=payout(facts,fresh,bonus_turns)
        bonus_turns+=bool(bonus)
        # Native game feedback is only joined after verification of pre-action predicates.
        native=round(row['reward'],3)
        result.append(dict(ep=ep,turn=i,action=row['action'],native=native,bonus=bonus/100,
                      penalty=penalty/100,thinking=(bonus+penalty)/100,
                      penalty_only=round(native+penalty/100,2),combined=round(native+(bonus+penalty)/100,2),
                      bonus_reason=why,claims=details))
        match=re.match(r'^moved (up|down|left|right)\b',row['result'])
        if match:
            dx,dy=DIRECTIONS[match[1]];x+=dx;y+=dy
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--spatial-labels',type=Path)
    p.add_argument('--hud-labels',type=Path)
    p.add_argument('--states',type=Path)
    p.add_argument('--output',type=Path,default=HERE/'scores.jsonl')
    args=p.parse_args()
    rows=build(args.source,args.spatial_labels,hud_labels=args.hud_labels,state_file=args.states)
    args.output.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print(len(rows),collections.Counter(r['thinking'] for r in rows))
