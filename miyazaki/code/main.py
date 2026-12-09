import random as rnd
import numpy as np
import json
import os
import copy
import subprocess
import sys

import makeDir
import makeShot
import makeConcat
import makeInput
import simulate

from lib import config
from lib import initial_population
from lib import crossover
from lib.experiment_logger import ExperimentLogger

def save_inconsistent_results(st, tournament_count, roop_count, tournament_list, 
                             first_selection, second_selection, 
                             imageFilePath_first, imageFilePath_second,
                             outputFilePath_first, outputFilePath_second):
    import shutil

    inconsistent_dir = f'results/{config.DIR_EXPERIMENT}/inconsistent_results'
    if not os.path.exists(inconsistent_dir):
        os.makedirs(inconsistent_dir)
    
    generation_inconsistent_dir = f'{inconsistent_dir}/generation_{st}'
    if not os.path.exists(generation_inconsistent_dir):
        os.makedirs(generation_inconsistent_dir)

    case_dir = f'{generation_inconsistent_dir}/tournament_{tournament_count}_retry_{roop_count}'
    if not os.path.exists(case_dir):
        os.makedirs(case_dir)

    try:
        if os.path.exists(imageFilePath_first):
            shutil.copy2(imageFilePath_first, f'{case_dir}/input_first.png')
        if os.path.exists(imageFilePath_second):
            shutil.copy2(imageFilePath_second, f'{case_dir}/input_second.png')
    except Exception as e:
        print(f"Warning: Failed to copy input images: {e}")

    try:
        if os.path.exists(outputFilePath_first):
            shutil.copy2(outputFilePath_first, f'{case_dir}/output_first.json')
        if os.path.exists(outputFilePath_second):
            shutil.copy2(outputFilePath_second, f'{case_dir}/output_second.json')
    except Exception as e:
        print(f"Warning: Failed to copy output files: {e}")

    metadata = {
        "generation": st,
        "tournament_count": tournament_count,
        "retry_count": roop_count,
        "tournament_list": tournament_list,
        "first_selection": first_selection,
        "second_selection": second_selection,
        "timestamp": json.dumps(None, default=str)
    }
    
    with open(f'{case_dir}/metadata.json', 'w', encoding='utf-8') as meta_file:
        json.dump(metadata, meta_file, indent=4, ensure_ascii=False)
    
    print(f"Inconsistent case saved to: {case_dir}")

def experiment_main():
    print("===========Prompt============")
    print(config.PROMPT)
    print("===========Prompt End=========")
    total_tournament_count = 0

    logger = ExperimentLogger()

    makeDir.makeDir()
    population = initial_population.initial_population()

    generation_inconsistency_counts = []
    for st in range(config.GENERATION):  
        generation_inconsistency_count = 0
        logger.start_generation(st, population)

        makeDir.makeDir_gen(st)
        saved_data = [{"genotype": tmp_agent.genotype} for tmp_agent in population]
        with open(f'results/{config.DIR_EXPERIMENT}/{config.DIR_GENOTYPE}/{config.EXPERIMENT_ID}_generation{st}.json', "w") as file:
            json.dump(saved_data, file)

        sim = simulate.simulate(st)
        sim.main()

        makeShot.make_shot(st)

        makeConcat.concat(st)

        newpop = []
        tournament_history = []
        tournament_count = 0
        for num in range(int(config.NUMBER/2)):
            parents = []
            for t in range(2):  
                isInconsistentAnswer = True
                roop_count = 0
                random_flag = 0
                while isInconsistentAnswer:
                    total_tournament_count += 1
                
                    tournament_list = rnd.sample(range(config.NUMBER), 2)
                    
                    print(f"tournament_list: {tournament_list}")
              
                    makeInput.make_input_images(st, tournament_count, tournament_list[0], tournament_list[1], 0)
                    makeInput.make_input_images(st, tournament_count, tournament_list[1], tournament_list[0], 1)
                
                    imageFilePath_first = f'results/{config.DIR_EXPERIMENT}/{config.DIR_LLM_INPUT}/{config.EXPERIMENT_ID}_generation{st}/{config.EXPERIMENT_ID}_input_{tournament_count}_0.png'
                    imageFilePath_second = f'results/{config.DIR_EXPERIMENT}/{config.DIR_LLM_INPUT}/{config.EXPERIMENT_ID}_generation{st}/{config.EXPERIMENT_ID}_input_{tournament_count}_1.png'

                    command_first = [config.CONDA_PATH, "run", "-n", "base", config.PYTHON_PATH, "use_LM_Studio.py", imageFilePath_first, str(st), str(tournament_count), "0", str(config.LMSTUDIO_SEED)]
                    command_second = [config.CONDA_PATH, "run", "-n", "base", config.PYTHON_PATH, "use_LM_Studio.py", imageFilePath_second, str(st), str(tournament_count), "1", str(config.LMSTUDIO_SEED)]
                    subprocess.run(command_first, check=True)
                    subprocess.run(command_second, check=True)

                    outputFilePath_first = f'results/{config.DIR_EXPERIMENT}/{config.DIR_LLM_OUTPUT}/{config.EXPERIMENT_ID}_generation{st}/{config.EXPERIMENT_ID}_llm_output_{tournament_count}_0.json'
                    outputFilePath_second = f'results/{config.DIR_EXPERIMENT}/{config.DIR_LLM_OUTPUT}/{config.EXPERIMENT_ID}_generation{st}/{config.EXPERIMENT_ID}_llm_output_{tournament_count}_1.json'
  
                    with open(outputFilePath_first, "r", encoding="utf-8") as first_file:
                        first_output = json.load(first_file)
                    with open(outputFilePath_second, "r", encoding="utf-8") as second_file:
                        second_output = json.load(second_file)

                    first_selection = first_output.get("selection")
                    second_selection = second_output.get("selection")
                    print(f"main.py: LLM first select = {first_selection}, second select = {second_selection}")

                    if first_selection == "top" and second_selection == "bottom":
                        isInconsistentAnswer = False
                        tournament_history.append(tournament_list)

                        logger.log_tournament(tournament_count, tournament_list, first_selection, second_selection, 
                                            tournament_list[0], True, roop_count, False)
                    elif first_selection == "bottom" and second_selection == "top":
                        isInconsistentAnswer = False
                        tournament_history.append(tournament_list)

                        logger.log_tournament(tournament_count, tournament_list, first_selection, second_selection, 
                                            tournament_list[1], True, roop_count, False)
                    else:
                        print(f"main.py: Inconsistent answer detected. Retrying... (first: {first_selection}, second: {second_selection})")
                        generation_inconsistency_count += 1

                        save_inconsistent_results(st, tournament_count, roop_count, tournament_list,
                                                 first_selection, second_selection,
                                                 imageFilePath_first, imageFilePath_second,
                                                 outputFilePath_first, outputFilePath_second)
                    roop_count += 1
                    if roop_count > 100:
                        print(f"roop existing gen={st}, tournament_count={tournament_count}, first_selection={first_selection}, second_selection={second_selection}")

                        save_inconsistent_results(st, tournament_count, roop_count, tournament_list,
                                                 first_selection, second_selection,
                                                 imageFilePath_first, imageFilePath_second,
                                                 outputFilePath_first, outputFilePath_second)
                        
                        isInconsistentAnswer = False
                        tournament_history.append(tournament_list)
                        random_flag = 1

                        selected_id = tournament_list[rnd.randint(0, 1)]
                        logger.log_tournament(tournament_count, tournament_list, first_selection, second_selection, 
                                            selected_id, False, roop_count, True)

                if first_selection == "top":
                    print("selected top")
                    parent_robot = copy.deepcopy(population[tournament_list[0]])
                elif first_selection == "bottom":
                    print("selected bottom")
                    parent_robot = copy.deepcopy(population[tournament_list[1]])
                elif random_flag == 1:
                    print("randomly selected due to inconsistent answers")

                    parent_robot = copy.deepcopy(population[tournament_list[rnd.randint(0, 1)]])
                else:
                    print(f"output error gen={st}")
                    sys.exit()


                parents.append(parent_robot)

                tournament_count = tournament_count+1

            if len(parents) != 2:
                print(f"parents error gen={st}")
                sys.exit()

            logger.log_parent_selection(parents)
            
            n1 = copy.deepcopy(parents[0])
            n2 = copy.deepcopy(parents[1])

            crossover_occurred = False
            if rnd.random() < config.CROSS:
                n1, n2 = crossover.crossover(n1, n2)
                crossover_occurred = True

            logger.log_crossover(parents, [n1, n2], crossover_occurred)

            n1_before = copy.deepcopy(n1.genotype)
            n2_before = copy.deepcopy(n2.genotype)
            
            n1.mutation()
            n2.mutation()

            logger.log_mutation(n1, n1_before, n1.genotype, n1_before != n1.genotype)
            logger.log_mutation(n2, n2_before, n2.genotype, n2_before != n2.genotype)

            newpop.append(n1)
            newpop.append(n2)

        if len(newpop) != config.NUMBER:
            print("newpop error")
            sys.exit()
            
        population = copy.deepcopy(newpop)

        id_count = 0
        for s in population:
            s.id = id_count
            id_count = id_count+1            

        logger.end_generation(population)

        generation_inconsistency_counts.append(generation_inconsistency_count)
        print(f"Generation {st}: Inconsistency count = {generation_inconsistency_count}")

        with open(f'results/{config.DIR_EXPERIMENT}/{config.DIR_TOURNAMENT_HISTORY}/{config.EXPERIMENT_ID}_generation{st}/{config.EXPERIMENT_ID}_tournament_history.json', "w", encoding='utf-8') as history:
            json.dump(tournament_history, history)

        with open(f'results/{config.DIR_EXPERIMENT}/{config.DIR_TOURNAMENT_HISTORY}/{config.EXPERIMENT_ID}_generation{st}/{config.EXPERIMENT_ID}_inconsistency_count.json', "w", encoding='utf-8') as inconsistency_file:
            json.dump({"generation": st, "inconsistency_count": generation_inconsistency_count}, inconsistency_file)

    logger.update_tournament_count(total_tournament_count)
    logger.save_log()

    total_inconsistency_count = sum(generation_inconsistency_counts)
    inconsistency_stats = {
        "total_inconsistency_count": total_inconsistency_count,
        "generation_inconsistency_counts": generation_inconsistency_counts,
        "average_inconsistency_per_generation": total_inconsistency_count / len(generation_inconsistency_counts) if generation_inconsistency_counts else 0,
        "max_inconsistency_in_generation": max(generation_inconsistency_counts) if generation_inconsistency_counts else 0,
        "min_inconsistency_in_generation": min(generation_inconsistency_counts) if generation_inconsistency_counts else 0,
        "inconsistent_data_saved_to": f"results/{config.DIR_EXPERIMENT}/inconsistent_results/",
        "note": "Inconsistent cases (input images and LLM outputs) are saved in the inconsistent_results directory organized by generation and tournament."
    }
    
    with open(f'results/{config.DIR_EXPERIMENT}/{config.EXPERIMENT_ID}_inconsistency_stats.json', 'w', encoding='utf-8') as stats_file:
        json.dump(inconsistency_stats, stats_file, indent=4)
    
    print(f"Total inconsistency count: {total_inconsistency_count}")
    print(f"Average inconsistency per generation: {inconsistency_stats['average_inconsistency_per_generation']:.2f}")
    print(f"Inconsistent cases saved to: {inconsistency_stats['inconsistent_data_saved_to']}")

    return total_tournament_count


if __name__ == '__main__':
    rnd.seed(config.SEED)
    np.random.seed(config.SEED)
    total_tournament_count = experiment_main()
    print(f"Total tournament count: {total_tournament_count}")

    with open(f'results/{config.DIR_EXPERIMENT}/{config.EXPERIMENT_ID}_total_tournament_count.txt', 'w', encoding='utf-8') as f:
        f.write(str(total_tournament_count))