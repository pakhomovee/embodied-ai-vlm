"""Display the three local robot cameras side by side."""

import time

import cv2

CAMERAS = (
    ("/dev/video2", "Left wrist", "YUYV"),
    ("/dev/video4", "Front", "MJPG"),
    ("/dev/video0", "Right wrist", "YUYV"),
)
WINDOW = "Camera Monitor"
WIDTH, HEIGHT = 480, 360
HEADER = 34
STALE_AFTER = 1.0


def capture(path, pixel_format, latest, stop):
    while not stop.is_set():
        camera = cv2.VideoCapture(path, cv2.CAP_V4L2)
        try:
            if camera.isOpened():
                camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*pixel_format))
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                camera.set(cv2.CAP_PROP_FPS, 30)
                camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                while not stop.is_set():
                    ok, frame = camera.read()
                    if not ok:
                        break
                    # Overwrite the previous frame so the display never queues frames.
                    latest[path] = (time.monotonic(), frame)
        finally:
            latest.pop(path, None)
            camera.release()

        stop.wait(1)


