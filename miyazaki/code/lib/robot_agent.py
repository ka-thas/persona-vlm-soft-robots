import numpy as np
import random as rnd

from lib import config
from lib import random_number
from lib import check_robot
from lib import develop


class robot_agent(object):
    def __init__(self, genotype):
        self.genotype = genotype

        self.morphology_phenotype = []
        self.control_phenotype = []

        self.moving_distance_x = 0
        self.moving_distance_y = 0

        self.id = 0

    def gtype_to_ptype(self):
        self.morphology_phenotype, self.control_phenotype = develop.develop(self.genotype)

    def get_offspring(self):
        offspring = robot_agent(self.genotype)
        return offspring

    def mutation(self):
        for i in range(len(self.genotype)):
            if rnd.random() < config.MUTATION:

                if i%2 == 0:
                    self.genotype[i] = random_number.morphology_mutation(self.genotype[i])

                elif i%2 == 1:
                    self.genotype[i] = random_number.control_mutation(self.genotype[i])

        check = check_robot.check_robot(self.genotype)
        self.genotype = check.check_and_mutation()