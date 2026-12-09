"""Persona conditions for the judge prompt (E01, thesis-notes/agent/E01 Persona judge study.md).

A persona replaces the two role lines at the top of Miyazaki's prompt; the rest of the prompt is unchanged.
"neutral" keeps Miyazaki's role lines. The texts are versioned here so every logged call can be traced to them.
"""

# Miyazaki's role lines, verbatim from config.PROMPT
NEUTRAL_ROLE = (
    "You are an impartial motion analysis specialist who evaluates motion patterns based solely on their intrinsic qualities.\n"
    "You observe subtle dynamics, rhythm, and temporal flow in object transformations without bias toward spatial positioning."
)

# Shared by every persona: keeps the position-bias guard, drops the criteria Miyazaki's line names
SHARED = "You look at how the objects change shape, without bias toward spatial positioning. Answer as this person would."

PERSONAS = {
    "neutral": NEUTRAL_ROLE,
    # same meaning as neutral, different wording: the flip rate it causes is the noise floor of any prompt edit
    "paraphrase": (
        "You are an objective specialist in motion analysis who judges movement patterns only by their intrinsic qualities.\n"
        "You notice fine dynamics, rhythm, and the flow of time in how objects transform, without bias toward spatial positioning."
    ),
    "child": "You are an 8-year-old child who goes to primary school and lives in a city.\n" + SHARED,
    "engineer": "You are a robotics engineer who works at a technology company and lives in a city.\n" + SHARED,
}


def apply(prompt, persona):
    """`prompt` (Miyazaki's, for one term) with its role lines replaced by `persona`'s."""
    if NEUTRAL_ROLE not in prompt:
        raise ValueError("prompt does not contain Miyazaki's role lines")
    return prompt.replace(NEUTRAL_ROLE, PERSONAS[persona])
