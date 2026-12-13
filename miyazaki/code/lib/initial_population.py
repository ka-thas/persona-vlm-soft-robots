from lib import config
from lib import random_number
from lib import robot_agent
from lib import check_robot

def initial_population():
    population = []
    for n in range(config.NUMBER):
        tmp_gen = []
        for i in range(config.GEN_LENGTH):
            if i%2 == 0:
                tmp_gen.append(random_number.random_morphology())
            elif i%2 == 1:
                tmp_gen.append(random_number.random_control())
        population.append(robot_agent.robot_agent(tmp_gen))

    for p in population:
        check_connected = check_robot.check_robot(p.genotype)
        check_connected.genotype = check_connected.check_and_mutation()

    for i, agent in enumerate(population):
        agent.id = i

    return population
