import numpy as np
import math
import csv
import os
import sys
import json
import concurrent.futures

from evogym import EvoWorld, EvoSim, EvoViewer
from lib import robot_agent
from lib import config
from lib import evaluate

class simulate(object):
    def __init__(self, generation):
        self.population = []

        self.generation = generation

    def load_file(self):
        with open(f'results/{config.DIR_EXPERIMENT}/{config.DIR_GENOTYPE}/{config.EXPERIMENT_ID}_generation{self.generation}.json', "r") as file:
            loaded_data = json.load(file)

        for agent_data in loaded_data:
            agent = robot_agent.robot_agent(genotype=agent_data['genotype'])
            self.population.append(agent)

    def process_object(self, robot):
        moving_distance_x, moving_distance_y = evaluate.evaluate(robot, self.generation)
        return moving_distance_x, moving_distance_y, robot.id

    def run_parallel_processing(self, population, max_processes):
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_processes) as executor:
            futures = []
            for a in population:
                futures.append(executor.submit(self.process_object, a))
            results = []
            for future in concurrent.futures.as_completed(futures):
                results.append(future.result())
            return results
        
    def main(self):
        self.load_file()
 
        for i, agent in enumerate(self.population):
            agent.id = i

        results = self.run_parallel_processing(self.population, config.MAX_PROCESSES)

        sorted_by_third_element = sorted(results, key=lambda x: x[2])

        first_elements = [elem[0] for elem in sorted_by_third_element]
        second_elements = [elem[1] for elem in sorted_by_third_element]

        for a in self.population:
            a.moving_distance_x = first_elements[a.id]
            a.moving_distance_y = second_elements[a.id]

        saved_data = [{"genotype": tmp_agent.genotype, "moving_distance_x": tmp_agent.moving_distance_x, "moving_distance_y": tmp_agent.moving_distance_y, "ID": tmp_agent.id} for tmp_agent in self.population]

        with open(f'results/{config.DIR_EXPERIMENT}/{config.DIR_MOVED_DISTANCE}/{config.EXPERIMENT_ID}_generation{self.generation}.json', "w") as file:
            json.dump(saved_data, file)


    def debug(self):
        for p in self.population:
            print(p.genotype)

if __name__ == '__main__':
    test = simulate(sys.argv[1])
    test.main()
