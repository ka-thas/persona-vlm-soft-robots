
import numpy as np
import math
import os
import imageio

from evogym import EvoWorld, EvoSim, EvoViewer
from lib import config

def evaluate(robot, generation):
    world = EvoWorld.from_json(os.path.join(config.ENVIRONMENT))

    robot.gtype_to_ptype()

    world.add_from_array(name='robot', structure=robot.morphology_phenotype, x=config.POSITION[0], y=config.POSITION[1])

    sim = EvoSim(world)
    sim.reset()
    viewer = EvoViewer(sim)
    viewer.set_view_size((10, 10))
    viewer.track_objects('robot')
    viewer.set_tracking_settings(
    padding=(2, 2),
    scale=(0.05, 0.05)
    )
    frames = []
    only_move_frames = []
    Length = []

    for i in range(config.TIME):
        for j in range(sim.get_dim_action_space('robot')):
            Length.append((math.sin(config.FLEQUENCY*i + robot.control_phenotype[j])+1)/2 + 0.6)

        NP_Length = np.array(Length)

        sim.set_action('robot', NP_Length)

        sim.step()

        Length.clear()

        if i <= config.FLEQ_NUM*2:
            only_move_frames.append(viewer.render('img'))

        if i%config.FRAMEINTERVAL==0:
            frames.append(viewer.render('img'))

    st = sim.get_time()
    flg = 0
    if config.TIME == st:
        robot.moving_distance_x = 0
        robot.moving_distance_y = 0
        for calc_time in range(1, config.TIME):
            before = sim.object_pos_at_time(calc_time-1, 'robot')
            after = sim.object_pos_at_time(calc_time, 'robot')
            
            
            before_x = np.average(before[0])
            before_y = np.average(before[1])
            after_x = np.average(after[0])
            after_y = np.average(after[1])

            dist_x = abs(after_x-before_x)
            dist_y = abs(after_y-before_y)

            if flg < 5:
                flg = flg+1

            robot.moving_distance_x += dist_x
            robot.moving_distance_y += dist_y

    if config.VIDEO_SAVE_ON == True:
        imageio.mimsave(f'results/{config.DIR_EXPERIMENT}/{config.DIR_GIF}/{config.EXPERIMENT_ID}_generation{generation}/{config.EXPERIMENT_ID}_id{robot.id}.gif', frames, loop=0, format='GIF', duration=100)

        writer = imageio.get_writer(f'results/{config.DIR_EXPERIMENT}/{config.DIR_MP4}/{config.EXPERIMENT_ID}_generation{generation}/{config.EXPERIMENT_ID}_id{robot.id}.mp4', fps=10)
        for frame in frames:
            writer.append_data(frame)
        writer.close()

    return robot.moving_distance_x, robot.moving_distance_y


