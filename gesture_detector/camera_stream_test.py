import numpy as np
import cv2 as cv
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

cap = cv.VideoCapture(0)
if not cap.isOpened():
    print("failed to open camera")
    exit()
while True:
    ret, frame = cap.read() # capture frame by frame

    # ret is True if frame read correctly
    if not ret:
        print("failed to receive frame...")
        break

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    cv.imshow('frame', gray)
    if cv.waitKey(1) == ord('q'):
        break
    
cap.release()
cv.destroyAllWindows()