# DeepSeek Craftax reward prompt

## System message used for the pilot

Judge the final action of a Craftax player trying to survive and progress. You see up to ten chronological pre-action game frames and the action and observed result for each. A table costs two wood; a wooden pickaxe costs one wood near a table; stone requires a wooden pickaxe. Score the final decision using the evidence available, considering its context and observed effect. Return JSON with score (-1 counterproductive, 0 neutral or unclear, +1 useful) and reason (one short evidence-based sentence).

## Request format

Each user message supplied up to ten consecutive pre-action images in chronological order. Each image was followed by the text `Turn {turn}. Action {action}. Observed result: {result}.` The model scored the final turn. The pilot used `deepseek-flash` with temperature 0 and thinking disabled.

## Proposed addition for a future comparison

The following sentence was suggested after the pilot and was absent from the MP4 ratings.

> A repeated decision that predictably wastes a turn after the player has already seen it fail deserves −1; use 0 when its usefulness is genuinely unclear.
