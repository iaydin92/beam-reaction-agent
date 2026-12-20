# beam-reaction-agent

A Mistral Studio agent that calculates vertical reactions for a simply supported beam. The model handles the conversation and calls a deterministic Python tool for all calculations.

## Scope

- Support A at position 0 and support B at position equal to the span.
- Point loads and uniform distributed loads over full or partial intervals within the span.
- Positive applied loads act downward; negative values act upward.
- Reactions are reported as positive upward.
- Consistent force and length units are required; the tool does not convert units.
- Applied moments, internal hinges, additional supports, and other configurations are rejected.

For a span `L`, point load `P` at position `x`, and distributed load `w` over `[a, b]`:

```text
R_B = sum(P*x + w*(b-a)*(a+b)/2) / L
R_A = sum(P + w*(b-a)) - R_B
```

## Development

```bash
uv sync --group dev
uv run pytest
uv run python main.py "Calculate reactions for a 10 m beam with a 100 kN point load at midspan."
```

## Deployment

```bash
mistral agents deploy
```

Results are for educational or preliminary use and require qualified structural review before construction.
