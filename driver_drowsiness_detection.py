import os
import cv2
from plyer import notification
import numpy as np
import dlib
from imutils import face_utils
from pygame import mixer
import time

# Paths are relative to this script's location, so the project runs on any
# machine as long as these two files sit alongside the script (or update
# BASE_DIR to wherever you keep them).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PREDICTOR_PATH = os.path.join(BASE_DIR, "shape_predictor_68_face_landmarks.dat")
ALERT_SOUND_PATH = os.path.join(BASE_DIR, "Alert3.mp3")

# Initialize video capture
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not accessible")
    exit()


# Load Dlib's face detector and facial landmarks predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(PREDICTOR_PATH)

# Initialize variables
sleep = 0
drowsy = 0
status = ""
color = (0, 0, 0)

# Frame-count thresholds below (SLEEP_FRAME_THRESHOLD, DROWSY_FRAME_THRESHOLD)
# are calibrated against this target FPS, then scaled to the FPS actually
# measured at runtime inside the main loop (see current_fps below).
TARGET_FPS = 20
SLEEP_FRAME_THRESHOLD = 20   # ~1.0s of closed eyes at TARGET_FPS
DROWSY_FRAME_THRESHOLD = 15  # ~0.75s of "drowsy eyes" at TARGET_FPS

# Initialize pygame mixer for sound alerts
mixer.init()
sound = mixer.Sound(ALERT_SOUND_PATH)

frame_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
frame_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

camera_matrix = np.array([
    [frame_width, 0, frame_width / 2],
    [0, frame_width, frame_height / 2],
    [0, 0, 1]
], dtype=np.float32)

dist_coeffs = np.zeros((4, 1))

# Yawning detection function
def compute(ptA, ptB):
    dist = np.linalg.norm(ptA - ptB)
    return dist

def yawn_detect(a, b, c, d, e, f):
    up = compute(b, d) + compute(c, e)  # Vertical distances
    down = compute(a, f)  # Horizontal distance
    ratio = up / (2.0 * down)
    return ratio > 0.6  # Yawning threshold

# Blink detection function
def blinked(a, b, c, d, e, f):
    up = compute(b, d) + compute(c, e)  # Vertical distances
    down = compute(a, f)  # Horizontal distance
    ratio = up / (2.0 * down)

    if ratio > 0.25:
        return 2  # Open eyes
    elif ratio > 0.21 and ratio <= 0.25:
        return 1  # Drowsy eyes
    else:
        return 0  # Closed eyes
    
def eye_gaze_direction(eye_points):
    # eye_points = 6 points of one eye
    left = eye_points[0]
    right = eye_points[3]

    center_x = np.mean(eye_points[:, 0])

    eye_width = right[0] - left[0]

    if center_x < left[0] + eye_width * 0.4:
        return "RIGHT"   # driver looking right
    elif center_x > left[0] + eye_width * 0.6:
        return "LEFT"    # driver looking left
    else:
        return "CENTER"
# Function to display a desktop notification
# This notification will appear on the user's screen
# whenever the system detects dangerous drowsiness.
def show_notification(title, message):
    notification.notify(
        title=title,
        message=message,
        timeout=5
    )

# Head pose estimation
def get_head_pose(landmarks, camera_matrix, dist_coeffs):

    model_points = np.array([
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0)
    ], dtype=np.float32)

    image_points = np.array([
        landmarks[30],
        landmarks[8],
        landmarks[36],
        landmarks[45],
        landmarks[48],
        landmarks[54]
    ], dtype=np.float32)

    success, rotation_vector, translation_vector = cv2.solvePnP(
    model_points, image_points, camera_matrix, dist_coeffs
    )

    if not success:
        return 0, 0, 0

    rot_matrix, _ = cv2.Rodrigues(rotation_vector)


    yaw = np.degrees(np.arctan2(rot_matrix[1][0], rot_matrix[0][0]))
    pitch = np.degrees(np.arctan2(-rot_matrix[2][0],
                    np.sqrt(rot_matrix[2][1]**2 + rot_matrix[2][2]**2)))
    roll = np.degrees(np.arctan2(rot_matrix[2][1], rot_matrix[2][2]))

    return pitch, yaw, roll


prev_frame_time = time.time()
current_fps = TARGET_FPS  # seed before the first measurement

notification_sent = False  # Prevents the same notification from being shown

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    # Measure actual FPS so the thresholds above stay meaningful even if
    # the camera runs faster/slower than TARGET_FPS on a given machine.
    now = time.time()
    elapsed = now - prev_frame_time
    if elapsed > 0:
        current_fps = 1.0 / elapsed
    prev_frame_time = now

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
   

    faces = detector(gray)
    face_frame = frame.copy()

    status = "Awake :)"
    color = (0, 255, 0)

    for face in faces[:1]:


        # Face box
        x1 = face.left()
        y1 = face.top()
        x2 = face.right()
        y2 = face.bottom()

        # Landmarks
        landmarks = predictor(gray, face)
        landmarks = face_utils.shape_to_np(landmarks)

        # Blink detection
        left_blink = blinked(
            landmarks[36], landmarks[37], landmarks[38],
            landmarks[41], landmarks[40], landmarks[39]
        )
        right_blink = blinked(
            landmarks[42], landmarks[43], landmarks[44],
            landmarks[47], landmarks[46], landmarks[45]
        )

        # Yawn detection
        yawn = yawn_detect(
            landmarks[48], landmarks[51], landmarks[52],
            landmarks[57], landmarks[56], landmarks[54]
        )
         # Gaze detection
        left_eye_pts = landmarks[36:42]
        right_eye_pts = landmarks[42:48]

        left_gaze = eye_gaze_direction(left_eye_pts)
        right_gaze = eye_gaze_direction(right_eye_pts)

        # FINAL GAZE DECISION
        if left_gaze == "LEFT" and right_gaze == "LEFT":
            gaze = "LEFT"
        elif left_gaze == "RIGHT" and right_gaze == "RIGHT":
            gaze = "RIGHT"
        else:
            gaze = "CENTER"

        # Head pose
        pitch, yaw, roll = get_head_pose(
            landmarks, camera_matrix, dist_coeffs
        )

        # --- Drowsiness logic ---
        # Update the eye-closure counters every frame, independent of
        # everything else. This was the main bug in the original elif
        # chain: sleep/drowsy counters only incremented when their branch
        # was reached, so yawn/gaze/head-tilt checks (further down the
        # chain) would silently get skipped whenever a blink state was
        # non-zero. Splitting counter-update from status-decision fixes
        # that and makes each signal independently reliable.
        if left_blink == 0 and right_blink == 0:
            sleep += 1
            drowsy = 0
        elif left_blink == 1 and right_blink == 1:
            drowsy += 1
            sleep = 0
        else:
            sleep = 0
            drowsy = 0

        # Now decide the displayed status. Ordered by severity: an eyes-
        # closed "SLEEPING" alert should win over a mere head tilt, but
        # everything is evaluated against the current frame's actual
        # signals rather than accidentally masked by unrelated counters.
        # Scale the frame-count thresholds to the FPS actually being
        # measured right now, so "1 second of closed eyes" means the same
        # thing on a fast machine as it does on a slow one.
        sleep_threshold = SLEEP_FRAME_THRESHOLD * (current_fps / TARGET_FPS)
        drowsy_threshold = DROWSY_FRAME_THRESHOLD * (current_fps / TARGET_FPS)

        if sleep > sleep_threshold:
            status = "SLEEPING !!!"
            color = (0, 0, 255)

            if not mixer.get_busy():
                sound.play()

             # Show notification only once while sleeping
             # to avoid notification spam.

            if not notification_sent:
                show_notification(
                "Driver Alert!",
                "Drowsiness detected. Please take a break."
            )
                notification_sent = True

        elif drowsy > drowsy_threshold:
            status = "Drowsy !"
            color = (0, 255, 255)

        elif yawn:
            status = "Yawning!"
            color = (0, 255, 0)

        elif yaw > 20:
            status = "Looking Left"
            color = (255, 0, 0)   # BLUE

        elif yaw < -20:
            status = "Looking Right"
            color = (255, 0, 0)   # BLUE

        # NOTE: the original had `pitch > 15 or abs(yaw) > 20` here, but
        # abs(yaw) > 20 can never be true at this point in the chain --
        # both yaw > 20 and yaw < -20 are already handled above, so any
        # yaw with |yaw| > 20 would have been caught by one of those two
        # branches first. Only the pitch condition was ever reachable.
        elif pitch > 15:
            status = "Drowsy (Head Tilt)!"
            color = (0, 255, 255)

        if sleep <= sleep_threshold:
            notification_sent = False

        cv2.rectangle(face_frame, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            face_frame,
            status,
            (x1, y1 - 10),   # face ke upar
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )
        for n in range(68):
            (x, y) = landmarks[n]
            cv2.circle(face_frame, (x, y), 1, (255, 255, 255), -1)

    # Show measured FPS in the corner -- useful for demoing/debugging and
    # for showing an interviewer that the FPS-based threshold scaling
    # actually works on their machine's camera.
    cv2.putText(
        face_frame,
        f"FPS: {current_fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.imshow("Frame", face_frame)

    key = cv2.waitKey(1)
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
