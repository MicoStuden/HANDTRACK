"""Simple webcam preview for testing the camera connection."""

import cv2

camera = cv2.VideoCapture(0)  # Open the default webcam.

if camera.isOpened() == False:
    print("Could not open the webcam.")
else:
    print("Webcam opened successfully.")

while True:
    ret, frame = camera.read()

    if ret == True:
        cv2.imshow("HANDTRACK", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    else:
        break

cv2.destroyAllWindows()
camera.release()
