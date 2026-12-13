import numpy as np

from lib import config

def develop(genotype):
    tmp_morphology = []
    tmp_control = []

    control_phenotype = []

    for i in range(len(genotype)):
        if i%2 == 0:
            tmp_morphology.append(genotype[i])
        elif i%2 == 1:
            tmp_control.append(genotype[i])

    morphology_phenotype = np.array(tmp_morphology).reshape(config.WIDTH, config.WIDTH)

    for i in range(len(tmp_morphology)):
        if tmp_morphology[i] == 3 or tmp_morphology[i] == 4:
            control_phenotype.append(tmp_control[i])

    return morphology_phenotype, control_phenotype
