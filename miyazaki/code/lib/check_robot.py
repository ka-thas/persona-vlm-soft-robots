import numpy as np
import random as rnd

from lib import config
from lib import develop
from lib import random_number

from evogym import is_connected, has_actuator

class check_robot(object):
    def __init__(self, genotype):
        self.genotype = genotype
        self.morphology_phenotype = []

    def check_structure(self):
        rob, _ = develop.develop(self.genotype)

        if (not has_actuator(rob)):
            return False

        if (not is_connected(rob)):
            return False
        
        return True

    def check_and_mutation(self):
        while not self.check_structure():
            for i in range(len(self.genotype)):
                if rnd.random() < config.MUTATION:
                    if i%2 == 0:
                        self.genotype[i] = random_number.morphology_mutation(self.genotype[i])

        return self.genotype