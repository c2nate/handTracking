from itertools import zip_longest
from pathlib import Path
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from hand_analysis import (
    PinchHysteresis,
    PINCH_RATIO_OFF,
    PINCH_RATIO_ON,
    finger_states,
    gesture_from_fingers,
    handedness_display,
    thumb_pinch_info,
)


# ---------- Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"


# ---------- Drawing helpers ----------
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (5, 9), (9, 10), (10, 11), (11, 12),   # middle
    (9, 13), (13, 14), (14, 15), (15, 16), # ring
    (13, 17), (17, 18), (18, 19), (19, 20),# pinky
    (0, 17)                                # palm edge
]


def draw_hand_landmarks(frame, hand_landmarks_list):
    """
    Draw landmark points and simple hand connections on the frame.
    """
    frame_h, frame_w, _ = frame.shape

    for hand_landmarks in hand_landmarks_list:
        # Draw points
        for idx, landmark in enumerate(hand_landmarks):
            x = int(landmark.x * frame_w)
            y = int(landmark.y * frame_h)

            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
            cv2.putText(
                frame,
                str(idx),
                (x + 5, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

        # Draw lines
        for start_idx, end_idx in CONNECTIONS:
            x1 = int(hand_landmarks[start_idx].x * frame_w)
            y1 = int(hand_landmarks[start_idx].y * frame_h)
            x2 = int(hand_landmarks[end_idx].x * frame_w)
            y2 = int(hand_landmarks[end_idx].y * frame_h)

            cv2.line(frame, (x1, y1), (x2, y2), (0, 200, 255), 2)


# Fingertip indices: thumb, index, middle, ring, pinky
_FINGERTIP_INDICES = (4, 8, 12, 16, 20)
_FINGERTIP_LABELS = ("T", "I", "M", "R", "P")


def draw_finger_tip_markers(frame, hand_landmarks, fingers_up):
    """Colored ring and label at each fingertip: green = up, red = down."""
    frame_h, frame_w, _ = frame.shape
    for tip_idx, label, up in zip(_FINGERTIP_INDICES, _FINGERTIP_LABELS, fingers_up):
        lm = hand_landmarks[tip_idx]
        px = int(lm.x * frame_w)
        py = int(lm.y * frame_h)
        color = (0, 255, 0) if up else (0, 0, 255)
        cv2.circle(frame, (px, py), 11, color, 2, cv2.LINE_AA)
        mark = "^" if up else "v"
        cv2.putText(
            frame,
            f"{label}{mark}",
            (px + 10, py - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )


def draw_pinch_line(frame, hand_landmarks, pinch_active, target_tip_idx):
    """Line thumb tip → chosen fingertip; style reflects pinch active (closest finger each frame)."""
    frame_h, frame_w, _ = frame.shape
    t = hand_landmarks[4]
    other = hand_landmarks[target_tip_idx]
    p1 = (int(t.x * frame_w), int(t.y * frame_h))
    p2 = (int(other.x * frame_w), int(other.y * frame_h))
    color = (0, 255, 200) if pinch_active else (100, 100, 100)
    thickness = 3 if pinch_active else 1
    cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)


_HUD_LINE_GAP = 28
_HUD_LINES_PER_HAND = 4


def draw_hand_hud_block(
    frame,
    fingers_up,
    gesture,
    pinch_active,
    ratio,
    hand_label,
    pinch_finger_name,
    y_start,
):
    """One hand: label, fingers, gesture, pinch (with closest-finger name)."""
    y = y_start
    labels = _FINGERTIP_LABELS
    finger_str = " ".join(f"{lab}{'^' if u else 'v'}" for lab, u in zip(labels, fingers_up))
    gesture_txt = gesture if gesture else "-"
    pinch_word = "ON" if pinch_active else "off"

    lines = [
        f"Hand: {hand_label}",
        f"Fingers: {finger_str}",
        f"Gesture: {gesture_txt}",
        (
            f"Pinch: {pinch_word} ({pinch_finger_name})  ratio: {ratio:.3f}  "
            # f"thr {PINCH_RATIO_ON:.2f}/{PINCH_RATIO_OFF:.2f}"
        ),
    ]
    for line in lines:
        cv2.putText(
            frame,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y += _HUD_LINE_GAP


def draw_fps_line(frame, fps, y):
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def main():
    # Check model exists
    if not MODEL_PATH.exists():
        print(f"Model file not found: {MODEL_PATH}")
        return

    print(f"Using model: {MODEL_PATH}")

    # Create MediaPipe hand landmarker
    base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    landmarker = vision.HandLandmarker.create_from_options(options)

    # Open webcam
    cap = cv2.VideoCapture(0)
    
    window_name = "Hand Tracking"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1080, 720)

    if not cap.isOpened():
        print("Could not open webcam.")
        return

    prev_time = time.time()
    pinch_hysteresis = [
        PinchHysteresis(on_threshold=PINCH_RATIO_ON, off_threshold=PINCH_RATIO_OFF),
        PinchHysteresis(on_threshold=PINCH_RATIO_ON, off_threshold=PINCH_RATIO_OFF),
    ]

    while True:
        success, frame = cap.read()
        if not success:
            print("Failed to read frame from webcam.")
            break

        # Mirror image so it feels natural, comment or uncomment based on camera mirror settings.
        # frame = cv2.flip(frame, 1)

        # Convert BGR (OpenCV) -> RGB (MediaPipe expects RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(time.time() * 1000)

        # Detect landmarks
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        current_time = time.time()
        fps = 1.0 / max(current_time - prev_time, 1e-6)
        prev_time = current_time

        if result.hand_landmarks:
            n_hands = len(result.hand_landmarks)
            handedness_list = result.handedness if result.handedness else []

            for j in range(n_hands, len(pinch_hysteresis)):
                pinch_hysteresis[j].reset()

            draw_hand_landmarks(frame, result.hand_landmarks)

            y_hud = 24
            for hand_idx, (landmarks, handedness) in enumerate(
                zip_longest(
                    result.hand_landmarks,
                    handedness_list,
                    fillvalue=None,
                )
            ):
                fingers = finger_states(
                    landmarks,
                    handedness,
                    mirror_horizontal=True,
                )
                gesture = gesture_from_fingers(fingers)
                pinch = thumb_pinch_info(landmarks)
                pinch_on = pinch_hysteresis[hand_idx].update(pinch.min_ratio)
                hand_hud = handedness_display(handedness)

                draw_pinch_line(
                    frame,
                    landmarks,
                    pinch_on,
                    pinch.closest_tip_index,
                )
                draw_finger_tip_markers(frame, landmarks, fingers)
                draw_hand_hud_block(
                    frame,
                    fingers,
                    gesture,
                    pinch_on,
                    pinch.min_ratio,
                    hand_hud,
                    pinch.finger_name,
                    y_hud,
                )
                y_hud += _HUD_LINES_PER_HAND * _HUD_LINE_GAP

            draw_fps_line(frame, fps, y_hud + 4)
        else:
            for ph in pinch_hysteresis:
                ph.reset()
            draw_fps_line(frame, fps, 28)

        # Show frame
        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:  # q or ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()