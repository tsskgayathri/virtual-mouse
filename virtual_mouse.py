import cv2
import mediapipe as mp
import pyautogui
import time
import math

class VirtualMouse:
    def _init_(self):
        # Initialize
        self.cap = None
        self.running = False
        self.screen_w, self.screen_h = pyautogui.size()
        self.prev_x, self.prev_y = 0, 0
        self.smoothening = 5
        self.left_click_time = 0
        self.double_click_time = 0
        self.right_click_time = 0
        self.double_click_interval = 0.4
        self.last_left_click_time = 0

        # MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
        self.mp_draw = mp.solutions.drawing_utils

    def get_distance(self, p1, p2):
        return math.hypot(p1.x - p2.x, p1.y - p2.y)

    def start(self):
        self.cap = cv2.VideoCapture(0)
        self.running = True
        while self.running:
            success, frame = self.cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(img_rgb)

            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                self.mp_draw.draw_landmarks(frame, hand, self.mp_hands.HAND_CONNECTIONS)
                lm = hand.landmark

                index_tip = lm[8]
                thumb_tip = lm[4]
                middle_tip = lm[12]

                # Cursor movement
                finger_x = int(index_tip.x * self.screen_w)
                finger_y = int(index_tip.y * self.screen_h)
                cur_x = self.prev_x + (finger_x - self.prev_x) / self.smoothening
                cur_y = self.prev_y + (finger_y - self.prev_y) / self.smoothening
                pyautogui.moveTo(cur_x, cur_y)
                self.prev_x, self.prev_y = cur_x, cur_y

                # Gestures
                if self.get_distance(index_tip, thumb_tip) < 0.03:
                    if time.time() - self.left_click_time > 0.5:
                        if time.time() - self.last_left_click_time < self.double_click_interval:
                            pyautogui.doubleClick()
                            self.last_left_click_time = 0
                        else:
                            pyautogui.click()
                            self.last_left_click_time = time.time()
                        self.left_click_time = time.time()

                if self.get_distance(middle_tip, thumb_tip) < 0.03:
                    if time.time() - self.right_click_time > 0.7:
                        pyautogui.rightClick()
                        self.right_click_time = time.time()

            cv2.imshow("Virtual Mouse - Press Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.stop()

        self.cap.release()
        cv2.destroyAllWindows()

    def stop(self):
        self.running = False