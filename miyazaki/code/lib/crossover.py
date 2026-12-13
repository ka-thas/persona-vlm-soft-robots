from lib import check_robot
import random as rnd

def crossover(robot_1, robot_2):
    length = len(robot_1.genotype)
    crossover_point = rnd.randint(1, length-1)
    for i in range(crossover_point, length):
        robot_1.genotype[i], robot_2.genotype[i] = robot_2.genotype[i], robot_1.genotype[i]

    check_1 = check_robot.check_robot(robot_1.genotype)
    check_2 = check_robot.check_robot(robot_2.genotype)

    robot_1.genotype = check_1.check_and_mutation()
    robot_2.genotype = check_2.check_and_mutation()

    return robot_1, robot_2