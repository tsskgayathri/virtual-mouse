import streamlit as st
import cv2
import numpy as np
import pyautogui
import mediapipe as mp
import threading

# VirtualMouse class
class VirtualMouse:
    def __init__(self):
        self.running = False
        self.cap = cv2.VideoCapture(0)
        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(max_num_hands=1, min_detection_confidence=0.7)
        self.mpDraw = mp.solutions.drawing_utils

        screen_width, screen_height = pyautogui.size()
        self.screen_w = screen_width
        self.screen_h = screen_height

    def start(self):
        self.running = True
        threading.Thread(target=self.run, daemon=True).start()

    def stop(self):
        self.running = False
        self.cap.release()
        cv2.destroyAllWindows()

    def run(self):
        prev_x, prev_y = 0, 0
        smoothing = 7  # Lower = more responsive, Higher = smoother

        while self.running:
            success, img = self.cap.read()
            if not success:
                continue

            img = cv2.flip(img, 1)  # Mirror the image
            imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = self.hands.process(imgRGB)

            if results.multi_hand_landmarks:
                handLms = results.multi_hand_landmarks[0]
                lmList = []

                for id, lm in enumerate(handLms.landmark):
                    h, w, c = img.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lmList.append((cx, cy))

                if lmList:
                    x1, y1 = lmList[8]   # Index finger tip
                    x2, y2 = lmList[4]   # Thumb tip

                    # Interpolate coordinates to screen size
                    target_x = np.interp(x1, [0, w], [0, self.screen_w])
                    target_y = np.interp(y1, [0, h], [0, self.screen_h])

                    # Smooth cursor movement
                    curr_x = prev_x + (target_x - prev_x) / smoothing
                    curr_y = prev_y + (target_y - prev_y) / smoothing
                    pyautogui.moveTo(curr_x, curr_y)
                    prev_x, prev_y = curr_x, curr_y

                    # Gesture for click: index and thumb close together
                    distance = np.hypot(x2 - x1, y2 - y1)
                    if distance < 30:
                        pyautogui.click()
                        cv2.circle(img, (x1, y1), 15, (0, 255, 0), cv2.FILLED)

                self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)

            cv2.imshow("Virtual Mouse", img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.stop()

# Streamlit UI
st.title("🖐️ Virtual Mouse with Hand Gestures")
st.write("Control your mouse with hand gestures using your webcam.")

if 'vm' not in st.session_state:
    st.session_state.vm = VirtualMouse()

vm = st.session_state.vm

col1, col2 = st.columns(2)

with col1:
    if st.button("▶️ Start Virtual Mouse"):
        if not vm.running:
            vm.start()
            st.success("Virtual mouse started.")
        else:
            st.warning("Virtual mouse is already running.")

with col2:
    if st.button("⏹️ Stop Virtual Mouse"):
        if vm.running:
            vm.stop()
            st.success("Virtual mouse stopped.")
        else:
            st.info("Virtual mouse is not running.")
