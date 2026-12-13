import os
from lib import config

def makeDir():
    if not os.path.exists(f'results'):
        os.makedirs(f'results')

    if not os.path.exists(f'results/{config.DIR_EXPERIMENT}'):
        os.makedirs(f'results/{config.DIR_EXPERIMENT}')

    if not os.path.exists(f'results/{config.DIR_EXPERIMENT}/{config.DIR_GENOTYPE}'):
        os.makedirs(f'results/{config.DIR_EXPERIMENT}/{config.DIR_GENOTYPE}')

    if not os.path.exists(f'results/{config.DIR_EXPERIMENT}/{config.DIR_LLM_OUTPUT}'):
        os.makedirs(f'results/{config.DIR_EXPERIMENT}/{config.DIR_LLM_OUTPUT}')

    if not os.path.exists(f'results/{config.DIR_EXPERIMENT}/{config.DIR_EXTACTED_FRAMES}'):
        os.makedirs(f'results/{config.DIR_EXPERIMENT}/{config.DIR_EXTACTED_FRAMES}')

    if not os.path.exists(f'results/{config.DIR_EXPERIMENT}/{config.DIR_CONCATENATED_FRAMES}'):
        os.makedirs(f'results/{config.DIR_EXPERIMENT}/{config.DIR_CONCATENATED_FRAMES}')

    if not os.path.exists(f'results/{config.DIR_EXPERIMENT}/{config.DIR_LLM_INPUT}'):
        os.makedirs(f'results/{config.DIR_EXPERIMENT}/{config.DIR_LLM_INPUT}')

    if not os.path.exists(f'results/{config.DIR_EXPERIMENT}/{config.DIR_GIF}'):
        os.makedirs(f'results/{config.DIR_EXPERIMENT}/{config.DIR_GIF}')

    if not os.path.exists(f'results/{config.DIR_EXPERIMENT}/{config.DIR_TOURNAMENT_HISTORY}'):
        os.makedirs(f'results/{config.DIR_EXPERIMENT}/{config.DIR_TOURNAMENT_HISTORY}')

    if not os.path.exists(f'results/{config.DIR_EXPERIMENT}/{config.DIR_MOVED_DISTANCE}'):
        os.makedirs(f'results/{config.DIR_EXPERIMENT}/{config.DIR_MOVED_DISTANCE}')

    if not os.path.exists(f'results/{config.DIR_EXPERIMENT}/{config.DIR_MP4}'):
        os.makedirs(f'results/{config.DIR_EXPERIMENT}/{config.DIR_MP4}')

def makeDir_gen(st):
    if not os.path.exists(f'results/{config.DIR_EXPERIMENT}/{config.DIR_LLM_OUTPUT}/{config.EXPERIMENT_ID}_generation{st}'):
        os.makedirs(f'results/{config.DIR_EXPERIMENT}/{config.DIR_LLM_OUTPUT}/{config.EXPERIMENT_ID}_generation{st}')
    if not os.path.exists(f'results/{config.DIR_EXPERIMENT}/{config.DIR_EXTACTED_FRAMES}/{config.EXPERIMENT_ID}_generation{st}'):
        os.makedirs(f'results/{config.DIR_EXPERIMENT}/{config.DIR_EXTACTED_FRAMES}/{config.EXPERIMENT_ID}_generation{st}')
    if not os.path.exists(f'results/{config.DIR_EXPERIMENT}/{config.DIR_CONCATENATED_FRAMES}/{config.EXPERIMENT_ID}_generation{st}'):
        os.makedirs(f'results/{config.DIR_EXPERIMENT}/{config.DIR_CONCATENATED_FRAMES}/{config.EXPERIMENT_ID}_generation{st}')
    if not os.path.exists(f'results/{config.DIR_EXPERIMENT}/{config.DIR_LLM_INPUT}/{config.EXPERIMENT_ID}_generation{st}'):
        os.makedirs(f'results/{config.DIR_EXPERIMENT}/{config.DIR_LLM_INPUT}/{config.EXPERIMENT_ID}_generation{st}')
    if not os.path.exists(f'results/{config.DIR_EXPERIMENT}/{config.DIR_GIF}/{config.EXPERIMENT_ID}_generation{st}'):
        os.makedirs(f'results/{config.DIR_EXPERIMENT}/{config.DIR_GIF}/{config.EXPERIMENT_ID}_generation{st}')
    if not os.path.exists(f'results/{config.DIR_EXPERIMENT}/{config.DIR_TOURNAMENT_HISTORY}/{config.EXPERIMENT_ID}_generation{st}'):
        os.makedirs(f'results/{config.DIR_EXPERIMENT}/{config.DIR_TOURNAMENT_HISTORY}/{config.EXPERIMENT_ID}_generation{st}')
    if not os.path.exists(f'results/{config.DIR_EXPERIMENT}/{config.DIR_MP4}/{config.EXPERIMENT_ID}_generation{st}'):
        os.makedirs(f'results/{config.DIR_EXPERIMENT}/{config.DIR_MP4}/{config.EXPERIMENT_ID}_generation{st}')

if __name__ == '__main__':
    makeDir()
    makeDir_gen(0)