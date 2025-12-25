import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# 2. Define the "Tips" of the fingers (Landmark IDs)
# Thumb=4, Index=8, Middle=12, Ring=16, Pinky=20
tip_ids = [4, 8, 12, 16, 20]

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break

    # Flip frame for mirror view and convert to RGB
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 3. Process the Image
    result = hands.process(rgb_frame)
    
    # List to store which fingers are up
    fingers = []

    if result.multi_hand_landmarks:
        for hand_lms in result.multi_hand_landmarks:
            # Draw skeleton on hand
            mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)

            lm_list = []
            for id, lm in enumerate(hand_lms.landmark):
                h, w, c = frame.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append([id, cx, cy])

            # 4. Logic: Is the finger open?
            if len(lm_list) != 0:
                # Thumb Logic (Different because it moves sideways)
                # If thumb tip (4) is to the left of thumb base (3) -> Open
                if lm_list[tip_ids[0]][1] < lm_list[tip_ids[0] - 1][1]:
                    fingers.append(1)
                else:
                    fingers.append(0)

                # 4 Fingers Logic (Index to Pinky)
                # If tip (y) is ABOVE the middle joint (y) -> Open
                # Note: In OpenCV, y=0 is at the top, so "Lower Value" means "Higher Up"
                for id in range(1, 5):
                    if lm_list[tip_ids[id]][2] < lm_list[tip_ids[id] - 2][2]:
                        fingers.append(1)
                    else:
                        fingers.append(0)

                # Count total fingers
                total_fingers = fingers.count(1)
                
                # Display Result
                cv2.rectangle(frame, (20, 20), (170, 170), (0, 255, 0), cv2.FILLED)
                cv2.putText(frame, str(total_fingers), (45, 145), cv2.FONT_HERSHEY_PLAIN, 
                            10, (255, 0, 0), 25)

    cv2.imshow("Hand Gesture", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()