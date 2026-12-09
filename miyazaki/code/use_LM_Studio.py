from lib import config
import lmstudio as lms
import sys
import json
import re
import random

def use_LM_Studio(imageFilePath, generation, tournament_count, reverse_flag, seed):
    model = lms.llm(config.MODEL_NAME)
    image_handle = lms.prepare_image(imageFilePath)
    chat = lms.Chat()
    chat.add_user_message(config.PROMPT, images=[image_handle])

    result = model.respond(
        chat,
        config={
            "temperature": config.TEMPERATURE,
            "topP": config.TOP_P,
            "maxTokens": config.MAX_TOKENS,
            "seed": seed,
        }
    )
    output = result.content
    matches = re.findall(r'"([^"]*)"', output)

    if matches:
        last_quoted = matches[-1]
        print(f"Selection: {last_quoted}")
    else:
        print("no quoted text found")
        last_quoted = "No quoted text found"

    savePath = f'results/{config.DIR_EXPERIMENT}/{config.DIR_LLM_OUTPUT}/{config.EXPERIMENT_ID}_generation{generation}/{config.EXPERIMENT_ID}_llm_output_{tournament_count}_{reverse_flag}.json'
    data = {"input_filepath": imageFilePath,
            "generation": generation, 
            "tournament_count": tournament_count,
            "reverse_flag": reverse_flag,
            "prompt": config.PROMPT, 
            "output": output,
            "model_name": config.MODEL_NAME,
            "temperature": config.TEMPERATURE,
            "topP": config.TOP_P,
            "seed": seed,
            "selection": last_quoted
            }
    
    with open(savePath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return last_quoted

if __name__ == '__main__':
    imageFilePath = sys.argv[1]
    generation = int(sys.argv[2])
    tournament_count = int(sys.argv[3])
    reverse_flag = int(sys.argv[4])
    seed = int(sys.argv[5])
    use_LM_Studio(imageFilePath, generation, tournament_count, reverse_flag, seed)

