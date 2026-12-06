"""Decode structured answers returned by the scene-probe endpoint."""

import json
import re


def parsed(reply):
    try:
        value = json.loads(reply["answer"])
        return value if isinstance(value, dict) else {}
    except ValueError:
        # Some descriptive answers finish with a separate fenced answer object.
        fenced = re.search(
            r"```(?:json)?\s*(\{[^`]*\})\s*```\s*$", reply["answer"], re.IGNORECASE
        )
        if fenced:
            try:
                value = json.loads(fenced[1])
            except ValueError:
                return {}
            return value if isinstance(value, dict) else {}
        return {}
