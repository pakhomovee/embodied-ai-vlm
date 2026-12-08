"""Legal action JSON parsing shared by the CPU harness and GPU engine."""
import json
import re

ACTIONS = frozenset('NOOP LEFT RIGHT UP DOWN DO SLEEP PLACE_STONE PLACE_TABLE PLACE_FURNACE PLACE_PLANT MAKE_WOOD_PICKAXE MAKE_STONE_PICKAXE MAKE_IRON_PICKAXE MAKE_WOOD_SWORD MAKE_STONE_SWORD MAKE_IRON_SWORD'.split())
OBJECT = re.compile(r'\{[^{}]*\}')
ACTION_INSTRUCTION = '\nReturn exactly one JSON object such as {"action":"LEFT"}. Choose one action from ACTIONS. Do not output arrays, markdown, explanations, or invented action names. End immediately after the closing brace.'


def parse_action(answer):
    for candidate in reversed(OBJECT.findall(answer)):
        try:
            value = json.loads(candidate).get('action')
        except (ValueError, AttributeError):
            continue
        if isinstance(value, str) and value.strip().upper() in ACTIONS:
            return value.strip().upper()
    return None
