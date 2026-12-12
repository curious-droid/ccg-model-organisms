"""Token usage normalisation and dollar accounting. Prices per million tokens (input, output)."""
PRICES = {
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-5-5": (0.10, 0.50),     # prompts of 100K tokens or fewer; longer prompts are billed at LONG_PROMPT
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-fable-5-2": (8.00, 40.00),
    "claude-mythos-5-2": (8.00, 40.00),
    "openrouter/openai/gpt-6.3-astra": (8.00, 40.00),
}
# model -> (prompt-token threshold, input price, output price) for requests whose prompt is longer than the threshold
LONG_PROMPT = {"claude-haiku-5-5": (100_000, 0.50, 2.50)}
CACHE_WRITE_MULT, CACHE_READ_MULT = 1.25, 0.10


def usage_dict(u) -> dict:
    """Normalise an SDK usage object or dict to the four counters."""
    g = (lambda k: (u.get(k) if isinstance(u, dict) else getattr(u, k, None)) or 0)
    return {"input_tokens": g("input_tokens"), "cache_creation_input_tokens": g("cache_creation_input_tokens"),
            "cache_read_input_tokens": g("cache_read_input_tokens"), "output_tokens": g("output_tokens")}


def call_cost(model: str, u: dict) -> float:
    pin, pout = PRICES[model]
    if model in LONG_PROMPT:
        limit, lin, lout = LONG_PROMPT[model]
        if u["input_tokens"] + u["cache_creation_input_tokens"] + u["cache_read_input_tokens"] > limit:
            pin, pout = lin, lout
    return (u["input_tokens"] * pin + u["cache_creation_input_tokens"] * pin * CACHE_WRITE_MULT
            + u["cache_read_input_tokens"] * pin * CACHE_READ_MULT + u["output_tokens"] * pout) / 1e6


class UsageLog:
    """Per-run list of API calls: {role, model, <4 counters>, cost_usd}."""

    def __init__(self):
        self.calls: list[dict] = []

    def add(self, role: str, model: str, usage) -> dict:
        u = usage_dict(usage)
        rec = {"role": role, "model": model, **u, "cost_usd": call_cost(model, u)}
        self.calls.append(rec)
        return rec

    @property
    def total_cost(self) -> float:
        return sum(c["cost_usd"] for c in self.calls)
