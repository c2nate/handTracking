from pathlib import Path
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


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
        num_hands=1,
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

    while True:
        success, frame = cap.read()
        if not success:
            print("Failed to read frame from webcam.")
            break

        # Mirror image so it feels natural
        frame = cv2.flip(frame, 1)

        # Convert BGR (OpenCV) -> RGB (MediaPipe expects RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(time.time() * 1000)

        # Detect landmarks
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        # This variable now "holds the data" for the current frame
        current_hand_data = None

        if result.hand_landmarks:
            current_hand_data = result.hand_landmarks[0]

            # Draw the landmarks
            draw_hand_landmarks(frame, result.hand_landmarks)

            # Example: show fingertip coordinates for index, middle, ring
            index_tip = current_hand_data[8]
            middle_tip = current_hand_data[12]
            ring_tip = current_hand_data[16]

            text_1 = f"Index:  x={index_tip.x:.3f} y={index_tip.y:.3f} z={index_tip.z:.3f}"
            text_2 = f"Middle: x={middle_tip.x:.3f} y={middle_tip.y:.3f} z={middle_tip.z:.3f}"
            text_3 = f"Ring:   x={ring_tip.x:.3f} y={ring_tip.y:.3f} z={ring_tip.z:.3f}"

            cv2.putText(frame, text_1, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(frame, text_2, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(frame, text_3, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # Optional terminal debug
            print(
                f"Index({index_tip.x:.3f}, {index_tip.y:.3f}, {index_tip.z:.3f}) | "
                f"Middle({middle_tip.x:.3f}, {middle_tip.y:.3f}, {middle_tip.z:.3f}) | "
                f"Ring({ring_tip.x:.3f}, {ring_tip.y:.3f}, {ring_tip.z:.3f})",
                end="\r"
            )

        # FPS display
        current_time = time.time()
        fps = 1.0 / max(current_time - prev_time, 1e-6)
        prev_time = current_time

        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Show frame
        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:  # q or ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()