"""Build the judge prompt for a prompt version, term, persona, camera and focus.

    build("dynamically", persona="child", version="v1")

Versions:
- "miyazaki" (frozen): Miyazaki's prompt (lib/config.py) with his term replaced, his role lines replaced by the
  persona's (thesis/personas.py, the E01 texts) and his "## Image Description" replaced by one that matches our
  renderer (thesis/render.py). `camera=None` keeps his description, for his archived images.
- any other name: the template work/prompts/<version>.md, filled in with
      {persona}            work/prompts/personas/<persona>.md
      {term}               the target word, e.g. dynamically
      {image_description}  the "## Image Description" section for `camera` (render.image_description)
      {focus}              the focus line, render.FOCUS[focus]
  <!-- ... --> comments in templates and persona files are removed, so they can carry notes for people.

Once a run has used a template or persona file, don't edit it: copy it to a new name. Every run stores its full
prompt (settings.json, prompt.txt), and resuming fails if the prompt it would build has changed.
"""
import re
import sys
from pathlib import Path

from thesis import personas, render

WORK = Path(__file__).resolve().parents[1]
MIYAZAKI_CODE = WORK.parent / "miyazaki" / "code"
TEMPLATES = WORK / "prompts"
PERSONAS = TEMPLATES / "personas"
SLOTS = ("persona", "term", "image_description", "focus")
ANSWER = '("top" or "bottom")'  # thesis/vlm.py reads the last quoted string, so the prompt must ask for one


def versions():
    return ["miyazaki"] + sorted(p.stem for p in TEMPLATES.glob("*.md"))


def template_personas():
    return sorted(p.stem for p in PERSONAS.glob("*.md"))


def miyazaki_prompt(term):
    """Miyazaki's prompt with `term` in all five places where his config puts the adverb."""
    sys.path.insert(0, str(MIYAZAKI_CODE))
    from lib import config
    if config.PROMPT.count(config.ADVERB) != 5:
        raise ValueError(f"expected the term {config.ADVERB!r} 5 times in Miyazaki's prompt")
    return config.PROMPT.replace(config.ADVERB, term)


def build(term, persona="neutral", camera=render.Camera(), focus="shape", version="miyazaki"):
    if version == "miyazaki":
        prompt = personas.apply(miyazaki_prompt(term), persona)
        if camera is not None:
            prompt = render.with_description(prompt, camera, focus)
        return prompt
    if camera is None:
        raise ValueError("templates describe our renderer's images; use version='miyazaki' for archived images")
    return fill(read(TEMPLATES / f"{version}.md"), {
        "persona": read(PERSONAS / f"{persona}.md"),
        "term": term,
        "image_description": render.image_description(camera, focus=None).rstrip("\n"),
        "focus": render.FOCUS[focus],
    })


def read(path):
    """A template or persona file without its <!-- --> comments and surrounding blank lines."""
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    return re.sub(r"<!--.*?-->\n?", "", path.read_text(), flags=re.S).strip("\n")


def fill(template, values):
    """`template` with each {slot} replaced. Every slot must appear, and nothing else may look like one."""
    found = set(re.findall(r"\{(\w+)\}", template))
    if found - set(SLOTS):
        raise ValueError(f"unknown slots {sorted(found - set(SLOTS))}; the slots are {list(SLOTS)}")
    if set(SLOTS) - found:
        raise ValueError(f"template is missing the slots {sorted(set(SLOTS) - found)}")
    prompt = re.sub(r"\{(\w+)\}", lambda m: values[m.group(1)], template)
    if ANSWER not in prompt:
        raise ValueError(f"the prompt must ask for the answer as {ANSWER} in quotation marks")
    return prompt
