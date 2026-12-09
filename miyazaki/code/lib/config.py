import math
import os
import json

#experimental settings
ADVERB = "adorably"
SEED = 100

#LM Studio
PYTHON_PATH = "add_your_python_path_here"
#conda
CONDA_PATH = "add_your_conda_path_here"

NUMBER = 30 # Population size (must be an even number)
GENERATION = 50 # Number of generations
TIME = 600 # Number of Evosim steps
WIDTH = 7 # Width of the animat
POSITION = (54, 1) # Initial position of the animat
FRAMEINTERVAL = 10 # Frame interval when creating a GIF image
PMIN = 0.0 # Minimum phase value
PMAX = 2*math.pi # Maximum phase value
FLEQ_NUM = 30 # Denominator of the frequency
MUTATION = 0.01 # Mutation probability
CROSS = 0.05 # Crossover probability
MAX_PROCESSES = 8 # Parallelization parameter setting
FLEQUENCY = math.pi/FLEQ_NUM # Frequency
GEN_LENGTH = 2*WIDTH*WIDTH # Gene length
ENVIRONMENT = "my_environment200.json"

TEMPERATURE = 0
TOP_P = 0.95
MAX_TOKENS = 4096
REPEAT_PENALTY = 1.1
TOP_K_SAMPLING = 40
MIN_P_SAMPLING = 0.05
LMSTUDIO_SEED = 42

MODEL_NAME = "google/gemma-3-12b-it"
VIDEO_SAVE_ON = True
BODY_LIST = [0, 1, 2, 3, 4]
PROMPT = f"""# Motion Pattern Evaluation Task

You are an impartial motion analysis specialist who evaluates motion patterns based solely on their intrinsic qualities.
You observe subtle dynamics, rhythm, and temporal flow in object transformations without bias toward spatial positioning.

## Image Description

In this image, there are two frame sequences (top and bottom rows), each containing 4 chronological frames (time steps: t, t+1, t+2, t+3) of tracked red objects from left to right:

- The red object is located in the center of each frame.
- The red object remains completely whole and intact at all times, never splitting or separating into multiple parts, regardless of the passage of time.
- The red object does not rotate.
- Each frame is enclosed by a black border.
- Focus only on how the object's shape changes over time, while maintaining constant size.

## Step-by-Step Analysis Process

### Objective Frame Description

- Top row:
  - Describe the shape in each frame (t, t+1, t+2, t+3).
  - Focus on outline, structure, and distinctive features.

- Bottom row:
  - Describe the shape in each frame (t, t+1, t+2, t+3).
  - Focus on outline, structure, and distinctive features.

### Change Pattern Analysis

- Top row:
  - Describe how the shape transforms between frames.

- Bottom row:
  - Describe how the shape transforms between frames.

### Quality Assessment for "{ADVERB}"

1. Define what "{ADVERB}" means in the context of motion/transformation.
2. Identify relevant characteristics from your observations that relate to this quality.
3. Evaluate which sequence better embodies these characteristics.

### Question

Which sequence moves more {ADVERB} — the top row or the bottom row?
Support your answer by explaining:
- (1) your definition of "{ADVERB}" in this context
- (2) which observed characteristics are relevant
- (3) how each sequence demonstrates these characteristics
Key Criterion: Provide a one-word term that captures your key criterion for evaluating "{ADVERB}" motion.

At the end of your response, answer with your choice ("top" or "bottom") enclosed in quotation marks."""

EXPERIMENT_ID = f"ADVERB_{ADVERB}_SEED_{SEED}"
DIR_EXPERIMENT = f"{EXPERIMENT_ID}_results"
DIR_GENOTYPE = f"{EXPERIMENT_ID}_genotype"
DIR_LLM_OUTPUT = f"{EXPERIMENT_ID}_llmOutputs"
DIR_EXTACTED_FRAMES = f"{EXPERIMENT_ID}_extractedFrames"
DIR_CONCATENATED_FRAMES = f"{EXPERIMENT_ID}_concatenatedFrames"
DIR_LLM_INPUT = f"{EXPERIMENT_ID}_llmInputs"
DIR_GIF = f"{EXPERIMENT_ID}_gifFiles"
DIR_MP4 = f"{EXPERIMENT_ID}_mp4Files"
DIR_TOURNAMENT_HISTORY = f"{EXPERIMENT_ID}_tournamentHistories"
DIR_MOVED_DISTANCE = f"{EXPERIMENT_ID}_movedDistance"


