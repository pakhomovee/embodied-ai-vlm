"""How to talk to each model behind an OpenAI-compatible endpoint (vLLM serve)."""
from dataclasses import dataclass, field

from .prompts import INTERNVL_THINKING


@dataclass(frozen=True)
class Profile:
    system_prefix: str = ""          # prepended to the rules in the system message
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 8192           # thinking budget per turn
    reply_tokens: int = 20           # hard cap on the reply after the thinking
    context_limit: int = 40960       # the served model's max_model_len
    extra_body: dict = field(default_factory=dict)
    keep_history_thinking: bool = True  # past turns' thinking stays in the context
    window_rounds: int | None = 100     # context = system + last N full rounds (fewer if they do not fit)
    tile_pixels: int = 64            # 64 -> 576x576 frames, 16 -> 144x144
    sessions: bool = False           # server keeps per-episode state keyed by the request's "user" field
    image_stream: bool = False       # images live in a [previous, current] stream beside the text
    incremental: bool = False        # send only the newest messages ([system, user], then [assistant, user])
    budget_penalty: float = 0.0      # extra reward for a turn whose thinking hit the cap and was force-closed


PROFILES = {
    # Thinking mode per the model card: R1 system prompt, sampling at temperature 0.6.
    "internvl3_5": Profile(system_prefix=INTERNVL_THINKING, temperature=0.6, top_p=1.0),
    "internvl3_5_rl": Profile(system_prefix=INTERNVL_THINKING, temperature=1.0, top_p=1.0),
    # Qwen3.5 small VLMs default to non-thinking; the card's thinking-mode settings for VL tasks.
    # Serve with --reasoning-parser qwen3 so the thinking arrives separately from the answer, and with
    # --chat-template templates/qwen3_5_keep_thinking.jinja: the stock template drops past turns' thinking.
    # Native context 262,144: serve with MAX_LEN=262144.
    "qwen3_5": Profile(temperature=0.6, top_p=0.95, context_limit=262144,
                       extra_body={"top_k": 20, "presence_penalty": 0.0, "chat_template_kwargs": {"enable_thinking": True}}),
    # DINOv3 + Qwen3-0.6B two-frame Flamingo (flamingo_server). Qwen3's recommended thinking sampling.
    # The server's KV cache only grows, so it can neither drop earlier thinking nor slide a window.
    "flamingo_pair": Profile(temperature=0.6, top_p=0.95, extra_body={"top_k": 20}, window_rounds=None,
                             tile_pixels=16, sessions=True, image_stream=True),
    # Our engine (engine_server): RL sampling over the full distribution, thinking capped at 1,024 tokens with budget
    # forcing (-1 per forced turn), replies capped at 20, and a 100-round window kept by KV eviction, so the
    # context never fills.
    "qwen3_5_engine": Profile(temperature=1.0, top_p=1.0, max_tokens=1024, context_limit=10 ** 12, sessions=True,
                              incremental=True, budget_penalty=-1.0, window_rounds=100),
}
