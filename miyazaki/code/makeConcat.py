import os
from lib import config
from PIL import Image, ImageOps

def concat(generation):
    for i in range(config.NUMBER):

        path = (
            f'results/{config.DIR_EXPERIMENT}/'
            f'{config.DIR_EXTACTED_FRAMES}/'
            f'{config.EXPERIMENT_ID}_generation{generation}/'
            f'{config.EXPERIMENT_ID}_id{i}'
        )
        image_paths = [
            f'{path}/frame_at_0_seconds.jpg',
            f'{path}/frame_at_2_seconds.jpg',
            f'{path}/frame_at_4_seconds.jpg',
            f'{path}/frame_at_end.jpg',
        ]

        images = [Image.open(p) for p in image_paths]
        width, height = images[0].size
        gap = 4

        total_width = width * len(images) + gap * (len(images) - 1)
        new_image = Image.new('RGB', (total_width, height))

        x_offset = 0
        for img in images:
            new_image.paste(img, (x_offset, 0))
            x_offset += width + gap
            img.close()

        bordered = ImageOps.expand(new_image, border=4, fill='black')

        save_dir = (
            f'results/{config.DIR_EXPERIMENT}/'
            f'{config.DIR_CONCATENATED_FRAMES}/'
            f'{config.EXPERIMENT_ID}_generation{generation}'
        )
        os.makedirs(save_dir, exist_ok=True)
        savepath = f'{save_dir}/{config.EXPERIMENT_ID}_id{i}_concat.png'
        bordered.save(savepath)

        new_image.close()
        bordered.close()