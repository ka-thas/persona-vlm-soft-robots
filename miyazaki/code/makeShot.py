import os
import cv2
from lib import config

def make_shot(generation):    
    for i in range(config.NUMBER):

        if not os.path.exists(f'results/{config.DIR_EXPERIMENT}/{config.DIR_EXTACTED_FRAMES}/{config.EXPERIMENT_ID}_generation{generation}/{config.EXPERIMENT_ID}_id{i}'):
            os.makedirs(f'results/{config.DIR_EXPERIMENT}/{config.DIR_EXTACTED_FRAMES}/{config.EXPERIMENT_ID}_generation{generation}/{config.EXPERIMENT_ID}_id{i}')

        video_path = f'results/{config.DIR_EXPERIMENT}/{config.DIR_MP4}/{config.EXPERIMENT_ID}_generation{generation}/{config.EXPERIMENT_ID}_id{i}.mp4'
        cap = cv2.VideoCapture(video_path)

        fps = cap.get(cv2.CAP_PROP_FPS)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        output_dir = f'results/{config.DIR_EXPERIMENT}/{config.DIR_EXTACTED_FRAMES}/{config.EXPERIMENT_ID}_generation{generation}/{config.EXPERIMENT_ID}_id{i}'

        current_frame = 0
        target_seconds = 0
        last_frame = None

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            resized_frame = cv2.resize(frame, (165, 165), interpolation=cv2.INTER_AREA)

            current_seconds = int(current_frame / fps)

            if current_seconds == target_seconds:
                frame_filename = f'{output_dir}/frame_at_{current_seconds}_seconds.jpg'
                cv2.imwrite(frame_filename, resized_frame)

                target_seconds += 1

            last_frame = resized_frame
            current_frame += 1

        if last_frame is not None:
            final_frame_filename = f'{output_dir}/frame_at_end.jpg'
            cv2.imwrite(final_frame_filename, last_frame)

        cap.release()

    

    