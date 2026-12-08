"""Ground retained HUD assertions in consecutive pre-action snapshots."""
import re

VITALS = {'health', 'food', 'drink', 'energy'}
ITEMS = set('wood stone coal iron diamond sapling wood_pickaxe stone_pickaxe iron_pickaxe wood_sword stone_sword iron_sword'.split())
ALIASES = {'health': r'health|hearts?|hp', 'drink': r'drink|hydration|thirst',
           'food': r'food|hunger', 'energy': r'energy|stamina', 'wood': r'wood|logs?'}
NUMBERS = 'zero one two three four five six seven eight nine ten'.split()


def verify_hud(claim, accepted, thought, current, previous, turn):
    def skip(reason):
        return 'abstain', reason, None

    quote = claim.get('quote')
    field, op, value = (claim.get(k) for k in ('field', 'op', 'value'))
    if not accepted or not isinstance(quote, str) or not quote or quote not in thought:
        return skip('HUD assertion unconfirmed or quote not found')
    if field not in VITALS | ITEMS or op not in {'eq', 'present', 'delta', 'up', 'down'}:
        return skip('unsupported HUD predicate')
    if (op in {'eq', 'delta'} and type(value) is not int or
            op in {'present', 'up', 'down'} and value is not None or
            op == 'present' and field not in ITEMS):
        return skip('invalid HUD comparison')
    q = quote.lower()
    name = ALIASES.get(field, field.replace('wood_', 'wood(?:en)?_').replace('_', r'[ _-]') + 's?')
    if not re.search(r'\b(?:' + name + r')\b', q):
        return skip('field not explicit in quote')
    if re.search(r'\b(maybe|perhaps|probably|possibly|might|if|likely|guess)\b|\?', q):
        return skip('uncertain HUD wording')
    section = 'stats' if field in VITALS else 'inventory'
    actual = current[section].get(field)
    if type(actual) is not int:
        return skip('missing pre-action HUD value')
    if op in {'eq', 'delta'}:
        number = abs(value)
        forms = [str(number)]
        if number < len(NUMBERS):
            forms.append(NUMBERS[number])
        if op == 'eq' and value == 0:
            forms += ['no', 'none', 'without', 'empty', "don't have", "doesn't have"]
        if op == 'eq' and value == 9 and field in VITALS:
            forms.append('full')
        if op == 'delta' and number == 1 and field == 'health':
            forms.append('a heart')
        if not re.search(r'\b(?:' + '|'.join(forms) + r')\b', q):
            return skip('asserted quantity not explicit')
    if op in {'eq', 'present'}:
        ok = actual == value if op == 'eq' else actual > 0
        detail = f'HUD {field} = {actual}; claim {op}' + (f' {value}' if op == 'eq' else '')
    else:
        if previous is None:
            return skip('no preceding action')
        offset = thought.index(quote)
        start = max(thought.rfind(mark, 0, offset) for mark in '.!?\n') + 1
        context = thought[start:offset + len(quote)].lower()
        if re.search(r'\b(earlier|previous steps|before that|initially)\b', context):
            return skip('historical transition')
        steps = re.findall(r'\bstep\s*(\d+)', context)
        # Recorded feedback labels its first action Step 1.
        if steps and any(int(step) != turn - 1 for step in steps):
            return skip('references a different action')
        if not steps and not re.search(r'\b(just|last (?:step|turn|action)|previous (?:step|turn|action)|went|dropped|decreased|increased|lost|gained|fell|rose)\b', context):
            return skip('immediate transition unclear')
        before = previous[section].get(field)
        if type(before) is not int:
            return skip('missing preceding HUD value')
        change = actual - before
        ok = change == value if op == 'delta' else change > 0 if op == 'up' else change < 0
        detail = f'HUD {field} {before} → {actual} (change {change:+d}); claim {op}' + (f' {value:+d}' if op == 'delta' else '')
    key = ('possession', field) if op == 'present' else ('hud', field, actual)
    return ('supported' if ok else 'contradicted'), detail, key
