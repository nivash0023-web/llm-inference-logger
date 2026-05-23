"""
Token cost calculator.
Prices in USD per 1M tokens — update as providers change pricing.
"""

# {provider: {model_substring: (input_per_1M, output_per_1M)}}
PRICING: dict = {
    "anthropic": {
        "claude-opus-4":      (15.00, 75.00),
        "claude-sonnet-4":     (3.00, 15.00),
        "claude-haiku-4":      (0.80,  4.00),
        "claude-3-opus":      (15.00, 75.00),
        "claude-3-sonnet":     (3.00, 15.00),
        "claude-3-haiku":      (0.25,  1.25),
    },
    "openai": {
        "gpt-4o":              (2.50, 10.00),
        "gpt-4-turbo":        (10.00, 30.00),
        "gpt-4.1":             (2.00,  8.00),
        "gpt-3.5":             (0.50,  1.50),
    },
    "google": {
        "gemini-1.5-pro":      (3.50,  10.50),
        "gemini-1.5-flash":    (0.075,  0.30),
        "gemini-2.0-flash":    (0.10,   0.40),
    },
    "deepseek": {
        "deepseek-chat":       (0.14,  0.28),
        "deepseek-reasoner":   (0.55,  2.19),
    },
}


def compute_cost(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """Return estimated USD cost. Falls back to 0.0 if model unknown."""
    provider_table = PRICING.get(provider.lower(), {})
    model_lower = model.lower()
    in_rate, out_rate = 0.0, 0.0
    for key, (i, o) in provider_table.items():
        if key in model_lower:
            in_rate, out_rate = i, o
            break
    cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000
    return round(cost, 8)
