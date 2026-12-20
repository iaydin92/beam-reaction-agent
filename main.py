import asyncio
import sys
from typing import Annotated

from mistralai import agents
from pydantic import Field

from beam_reaction import BeamInput, BeamInputError, calculate_reactions

AGENT_INSTRUCTIONS = """
You are a simply supported beam reaction calculator.
Always call calculate_beam_reactions for numerical requests. Never calculate reactions yourself.
Ask for missing span, units, or load data. Use consistent units and never convert units silently.
Support A is at position 0 and support B is at position equal to the span.
Applied point-load magnitudes and distributed-load intensities are positive downward; negative values are upward.
Report reactions as positive upward and include the equilibrium checks returned by the tool.
Only point loads and uniform distributed loads over intervals within the span are supported.
Do not provide numerical reactions for applied moments, internal hinges, additional supports, or other configurations.
State that results are for educational or preliminary use and require qualified structural review before construction.
""".strip()


@agents.tool
async def calculate_beam_reactions(
    beam: Annotated[
        BeamInput,
        Field(description="Beam span, loads, and consistent force and length units."),
    ],
) -> dict[str, object]:
    """Calculate vertical reactions for a simply supported beam with point and uniform distributed loads."""
    try:
        return calculate_reactions(beam).as_dict()
    except BeamInputError as exc:
        raise agents.ToolError(str(exc)) from exc


agent = agents.Agent(
    model="mistral-medium-latest",
    name="beam-reaction-agent",
    instructions=AGENT_INSTRUCTIONS,
    tools=[calculate_beam_reactions],
)


async def main() -> None:
    prompt = " ".join(sys.argv[1:]).strip()
    if not prompt:
        prompt = "Calculate reactions for a 10 m simply supported beam with a 100 kN point load at midspan."
    result = await agent.run(prompt)
    if isinstance(result, agents.Completed):
        print(result.text)
    elif isinstance(result, agents.Failed):
        print(f"Agent failed: {result.error}")


if __name__ == "__main__":
    asyncio.run(main())
