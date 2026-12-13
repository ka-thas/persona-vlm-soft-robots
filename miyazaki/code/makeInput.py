from lib import config
from PIL import Image

def make_input_images(generation, number, first_id, second_id, reverse_flag):
    path = f'results/{config.DIR_EXPERIMENT}/{config.DIR_CONCATENATED_FRAMES}/{config.EXPERIMENT_ID}_generation{generation}'
    image_paths = [
        f'{path}/{config.EXPERIMENT_ID}_id{first_id}_concat.png',
        f'{path}/{config.EXPERIMENT_ID}_id{second_id}_concat.png'
    ]

    images = [Image.open(p) for p in image_paths]
    width, height = images[0].size

    gap = 50
    total_height = height * len(images) + gap * (len(images) - 1)

    new_image = Image.new('RGB', (width, total_height), (255, 255, 255))

    y_offset = 0
    for img in images:
        new_image.paste(img, (0, y_offset))
        y_offset += height + gap
        img.close()

    savepath = (
        f'results/{config.DIR_EXPERIMENT}/{config.DIR_LLM_INPUT}/'
        f'{config.EXPERIMENT_ID}_generation{generation}/{config.EXPERIMENT_ID}_input_{number}_{reverse_flag}.png'
    )
    new_image.save(savepath)
    new_image.close()