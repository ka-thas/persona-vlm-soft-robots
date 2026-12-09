import json
import os
from datetime import datetime
from lib import config

class ExperimentLogger:
    def __init__(self):
        self.experiment_log = {
            "experiment_id": config.EXPERIMENT_ID,
            "start_time": datetime.now().isoformat(),
            "config": {
                "generation": config.GENERATION,
                "population_size": config.NUMBER,
                "seed": config.SEED,
                "crossover_rate": config.CROSS,
                "prompt": config.PROMPT
            },
            "generations": [],
            "total_tournament_count": 0
        }
        self.current_generation_log = None
    
    def start_generation(self, generation_number, population):
        self.current_generation_log = {
            "generation": generation_number,
            "initial_population": [
                {
                    "id": agent.id,
                    "genotype": agent.genotype
                } for agent in population
            ],
            "tournaments": [],
            "parent_selections": [],
            "crossovers": [],
            "mutations": [],
            "final_population": []
        }
    
    def log_tournament(self, tournament_count, tournament_list, first_selection, second_selection, 
                      selected_parent_id, is_consistent, retry_count, random_selection=False):
        tournament_log = {
            "tournament_id": tournament_count,
            "candidates": tournament_list,
            "first_selection": first_selection,
            "second_selection": second_selection,
            "is_consistent": is_consistent,
            "retry_count": retry_count,
            "selected_parent_id": selected_parent_id,
            "random_selection": random_selection,
            "input_images": [
                f'results/{config.DIR_EXPERIMENT}/{config.DIR_LLM_INPUT}/{config.EXPERIMENT_ID}_generation{self.current_generation_log["generation"]}/{config.EXPERIMENT_ID}_input_{tournament_count}_0.png',
                f'results/{config.DIR_EXPERIMENT}/{config.DIR_LLM_INPUT}/{config.EXPERIMENT_ID}_generation{self.current_generation_log["generation"]}/{config.EXPERIMENT_ID}_input_{tournament_count}_1.png'
            ]
        }
        self.current_generation_log["tournaments"].append(tournament_log)
    
    def log_parent_selection(self, parent_pair):
        parent_log = {
            "parent1_id": parent_pair[0].id,
            "parent1_genotype": parent_pair[0].genotype,
            "parent2_id": parent_pair[1].id,
            "parent2_genotype": parent_pair[1].genotype
        }
        self.current_generation_log["parent_selections"].append(parent_log)
    
    def log_crossover(self, parents, children, crossover_occurred):
        crossover_log = {
            "parent1_id": parents[0].id,
            "parent2_id": parents[1].id,
            "crossover_occurred": crossover_occurred,
            "child1_genotype": children[0].genotype,
            "child2_genotype": children[1].genotype
        }
        self.current_generation_log["crossovers"].append(crossover_log)
    
    def log_mutation(self, individual, before_genotype, after_genotype, mutation_occurred):
        mutation_log = {
            "individual_id": individual.id,
            "before_genotype": before_genotype,
            "after_genotype": after_genotype,
            "mutation_occurred": mutation_occurred
        }
        self.current_generation_log["mutations"].append(mutation_log)
    
    def end_generation(self, final_population):
        self.current_generation_log["final_population"] = [
            {
                "id": agent.id,
                "genotype": agent.genotype
            } for agent in final_population
        ]
        self.experiment_log["generations"].append(self.current_generation_log)
    
    def update_tournament_count(self, total_count):
        self.experiment_log["total_tournament_count"] = total_count
    
    def save_log(self):
        self.experiment_log["end_time"] = datetime.now().isoformat()

        log_dir = f'results/{config.DIR_EXPERIMENT}/experiment_logs'
        os.makedirs(log_dir, exist_ok=True)

        log_file_path = f'{log_dir}/{config.EXPERIMENT_ID}_experiment_log.json'

        with open(log_file_path, "w", encoding="utf-8") as log_file:
            json.dump(self.experiment_log, log_file, indent=2, ensure_ascii=False)
        
        print(f"log saved at: {log_file_path}")
        return log_file_path
