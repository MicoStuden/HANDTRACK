"""HANDTRACK V1: real-time, single-hand tracking software prototype."""

import math
import cv2
import mediapipe as mp
import time
import numpy as np
from OneEuroFilter import OneEuroFilter


def get_coordinates(frame, ordered_landmarks: tuple):
    height, width = frame.shape[:2]
    coordinates = []

    for i in range(len(ordered_landmarks)):
        x = int(ordered_landmarks[i].x * width)
        y = int(ordered_landmarks[i].y * height)
        coordinates.append((x, y))

    return coordinates


def draw_outline(frame, ordered_landmarks: tuple):
    height, width = frame.shape[:2]

    for i in range(len(ordered_landmarks) - 1):
        start_x = int(ordered_landmarks[i].x * width)
        start_y = int(ordered_landmarks[i].y * height)

        end_x = int(ordered_landmarks[i + 1].x * width)
        end_y = int(ordered_landmarks[i + 1].y * height)

        cv2.line(frame, (start_x, start_y),
                 (end_x, end_y), (0, 255, 255), 2)

    # Close the palm polygon.
    start_x = int(ordered_landmarks[-1].x * width)
    start_y = int(ordered_landmarks[-1].y * height)

    end_x = int(ordered_landmarks[0].x * width)
    end_y = int(ordered_landmarks[0].y * height)

    cv2.line(frame, (start_x, start_y),
             (end_x, end_y), (0, 255, 255), 2)

config = {
    'freq': 30.0,  # Estimated initial frame rate (FPS)
    'mincutoff': 1.0,  # Smoothing when the hand is still
    'beta': 0.01,  # Adaptation to rapid motion
    'dcutoff': 1.0  # Derivative smoothing
}

# Maintain independent filter state across frames.
filter_x = OneEuroFilter(**config)
filter_y = OneEuroFilter(**config)

LANDMARK_NAMES = [
    "WRIST",
    "THUMB_CMC",
    "THUMB_MCP",
    "THUMB_IP",
    "THUMB_TIP",
    "INDEX_FINGER_MCP",
    "INDEX_FINGER_PIP",
    "INDEX_FINGER_DIP",
    "INDEX_FINGER_TIP",
    "MIDDLE_FINGER_MCP",
    "MIDDLE_FINGER_PIP",
    "MIDDLE_FINGER_DIP",
    "MIDDLE_FINGER_TIP",
    "RING_FINGER_MCP",
    "RING_FINGER_PIP",
    "RING_FINGER_DIP",
    "RING_FINGER_TIP",
    "PINKY_MCP",
    "PINKY_PIP",
    "PINKY_DIP",
    "PINKY_TIP"
]

# Connections between the 21 hand landmarks.
HAND_CONNECTIONS = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),

    # Index finger
    (0, 5), (5, 6), (6, 7), (7, 8),

    # Middle finger
    (5, 9), (9, 10), (10, 11), (11, 12),

    # Ring finger
    (9, 13), (13, 14), (14, 15), (15, 16),

    # Little finger
    (13, 17), (17, 18), (18, 19), (19, 20),

    # Palm closure
    (0, 17)
)

# Configure MediaPipe for single-hand tracking in video mode.
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

landmarker = HandLandmarker.create_from_options(options)

camera = cv2.VideoCapture(0)

# Use a monotonic clock for video and filter timestamps.
start_time = time.monotonic()
last_timestamp_ms = -1

try:
    if camera.isOpened() == False:
        print("Could not open the webcam.")
    else:
        frame_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Start the virtual reticle at the centre of the frame.
        reticle_x = frame_width // 2
        reticle_y = frame_height // 2

        while True:
            ret, frame = camera.read()

            if ret == True:
                # Convert OpenCV BGR frames to RGB for MediaPipe.
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=image_rgb
                )

                # MediaPipe requires strictly increasing timestamps in milliseconds.
                timestamp_ms = int((time.monotonic() - start_time) * 1000)

                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1

                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                height, width = frame.shape[:2]

                if len(result.hand_landmarks) > 0:
                    if len(result.hand_landmarks[0]) == 21:
                        # Draw the hand skeleton.
                        for i in range(len(HAND_CONNECTIONS)):
                            start_index = HAND_CONNECTIONS[i][0]
                            end_index = HAND_CONNECTIONS[i][1]

                            x1 = math.trunc(width * result.hand_landmarks[0][start_index].x)
                            y1 = math.trunc(height * result.hand_landmarks[0][start_index].y)

                            x2 = math.trunc(width * result.hand_landmarks[0][end_index].x)
                            y2 = math.trunc(height * result.hand_landmarks[0][end_index].y)

                            cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

                        # Draw the detected landmarks.
                        for i in range(len(result.hand_landmarks[0])):
                            normalized_x = result.hand_landmarks[0][i].x
                            normalized_y = result.hand_landmarks[0][i].y

                            x = math.trunc(width * normalized_x)
                            y = math.trunc(height * normalized_y)

                            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

                        # Select the six landmarks forming the palm polygon.
                        palm_landmarks = (
                            result.hand_landmarks[0][0],
                            result.hand_landmarks[0][1],
                            result.hand_landmarks[0][5],
                            result.hand_landmarks[0][9],
                            result.hand_landmarks[0][13],
                            result.hand_landmarks[0][17]
                        )

                        draw_outline(frame, palm_landmarks)

                        palm_coordinates = get_coordinates(
                            frame, palm_landmarks
                        )

                        if len(palm_coordinates) > 0:
                            contour = np.array(palm_coordinates, dtype=np.int32)

                            # Estimate the palm centroid using image moments.
                            M = cv2.moments(contour)

                            # Guard against a zero-area contour before dividing.
                            if M['m00'] != 0:
                                cx = M['m10'] / M['m00']
                                cy = M['m01'] / M['m00']

                                # Raw palm centroid (blue).
                                cv2.circle(frame, (int(cx), int(cy)),
                                           6, (255, 0, 0), -1)

                                # The One Euro Filter receives timestamps in seconds.
                                timestamp_s = time.monotonic() - start_time

                                # Filter the measured X and Y coordinates independently.
                                filtered_x = filter_x(cx, timestamp_s)
                                filtered_y = filter_y(cy, timestamp_s)

                                # Filtered palm centroid (red).
                                cv2.circle(frame, (int(filtered_x), int(filtered_y)),
                                           3, (0, 0, 255), -1)

                                # Calculate the virtual reticle error relative to the filtered centroid.
                                target_position = (int(filtered_x), int(filtered_y))

                                error_x = target_position[0] - reticle_x
                                error_y = target_position[1] - reticle_y

                                distance = math.hypot(error_x, error_y)

                                display_distance = math.trunc(distance * 100) / 100
                                cv2.putText(
                                    frame, f"X error: {error_x}", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                                )
                                cv2.putText(
                                    frame, f"Y error: {error_y}", (10, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                                )
                                cv2.putText(
                                    frame, f"Distance: {display_distance}", (10, 70),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                                )

                                # Proportional control with a two-pixel dead zone.
                                Kp = 0.1
                                if distance > 2:
                                    reticle_x += Kp * error_x
                                    reticle_y += Kp * error_y

                # Keep the virtual reticle visible even when the hand is not detected.
                cv2.circle(frame, (int(reticle_x), int(reticle_y)), 5, (0, 165, 255), -1)

                cv2.imshow("HANDTRACK", frame)

                if (cv2.waitKey(1) & 0xFF) == ord('q'):
                    break

            else:
                print("Could not read a frame from the webcam.")
                break

finally:
    camera.release()
    cv2.destroyAllWindows()
    landmarker.close()
