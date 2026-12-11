"""Print a few records; edit DATA and COUNT as needed."""
import json
from pathlib import Path
import random
DATA=Path('data/records.jsonl')
COUNT=3
records=[json.loads(line) for line in DATA.read_text().splitlines()]
for record in random.Random(0).sample(records,min(COUNT,len(records))):
    print(record['instruction_templates'][0]); print(record['observations'][0]['text']); print('actions:',record['actions']); print()
