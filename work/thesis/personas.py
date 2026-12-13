"""Role lines for the "miyazaki" prompt version."""

NEUTRAL_ROLE = (
    "You are an impartial motion analysis specialist who evaluates motion patterns based solely on their intrinsic qualities.\n"
    "You observe subtle dynamics, rhythm, and temporal flow in object transformations without bias toward spatial positioning."
)

SHARED = "You look at how the objects change shape, without bias toward spatial positioning. Answer as this person would."

PERSONAS = {
    "neutral": NEUTRAL_ROLE,
    "paraphrase": (
        "You are an objective specialist in motion analysis who judges movement patterns only by their intrinsic qualities.\n"
        "You notice fine dynamics, rhythm, and the flow of time in how objects transform, without bias toward spatial positioning."
    ),
    "child": "You are an 8-year-old child who goes to primary school and lives in a city.\n" + SHARED,
    "engineer": "You are a robotics engineer who works at a technology company and lives in a city.\n" + SHARED,
}


def apply(prompt, persona):
    if NEUTRAL_ROLE not in prompt:
        raise ValueError("prompt does not contain Miyazaki's role lines")
    return prompt.replace(NEUTRAL_ROLE, PERSONAS[persona])
