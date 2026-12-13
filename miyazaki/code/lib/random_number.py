import numpy as np
import random as rnd
from lib import config

def random_morphology():
    rmor = config.BODY_LIST[rnd.randint(0, len(config.BODY_LIST)-1)]
    return rmor

def random_control():
    rcon = rnd.uniform(config.PMIN, config.PMAX)
    rcon = round(rcon, 2)
    return rcon

def morphology_mutation(idx):
    if idx not in config.BODY_LIST:
        print("error: non existent voxel")
        return None

    tmp_body_list = []
    for i in config.BODY_LIST:
        if i != idx:
            tmp_body_list.append(i)

    random_num = rnd.randint(0, len(tmp_body_list) - 1)
    return tmp_body_list[random_num]

def control_mutation(idx):
    result = idx

    while result == idx:
        result = rnd.uniform(config.PMIN, config.PMAX)
        result = round(result, 2)

    return result
