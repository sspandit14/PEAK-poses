import numpy as np
import cv2 as cv
import time
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles

MODEL_PATH = str(Path(__file__).parent/"hand_landmarker.task")
MARGIN = 10  # pixels from hand
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (255, 0, 255)

def draw_landmarks_on_img(rgb_img, detection_res):
    hand_landmarks_list = detection_res.hand_landmarks
    handedness_list = detection_res.handedness
    annotated_img = np.copy(rgb_img)

    for idx in range(len(hand_landmarks_list)):
        hand_landmarks = hand_landmarks_list[idx]
        handedness = handedness_list[idx]

        # draw hand landmarks
        mp_drawing.draw_landmarks(
            annotated_img,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style()
        )

        # get top left corner of detectedhand bounding box
        height, width, _ = annotated_img.shape
        x_coord = [landmark.x for landmark in hand_landmarks]
        y_coord = [landmark.y for landmark in hand_landmarks]
        text_x = int(min(x_coord) * width)
        text_y = int(min(y_coord) * height) - MARGIN

        # draw handedness
        cv.putText(annotated_img, f"{handedness[0].category_name}",
                   (text_x, text_y), cv.FONT_HERSHEY_DUPLEX,
                   FONT_SIZE, HANDEDNESS_TEXT_COLOR, FONT_THICKNESS, cv.LINE_AA)

    return annotated_img

# create handmarker object
base_options = python.BaseOptions(MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2, running_mode=vision.RunningMode.VIDEO)

with vision.HandLandmarker.create_from_options(options) as detector:
    # get video stream
    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        print("failed to open camera")
        exit()

    start = time.monotonic()
    while True:
        ret, frame = cap.read()

        if not ret:
            print("failed to receive frame...")
            break

        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        timestamp_ms = int((time.monotonic() - start) * 1000)
        detector_res = detector.detect_for_video(mp_image, timestamp_ms)

        annotated_res = draw_landmarks_on_img(mp_image.numpy_view(), detector_res)
        cv.imshow('hand_frame', cv.cvtColor(annotated_res, cv.COLOR_RGB2BGR))
        if cv.waitKey(1) == ord('q'):
            break
    
cap.release()
cv.destroyAllWindows()