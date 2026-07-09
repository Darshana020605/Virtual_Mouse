import cv2
import mediapipe as mp
import pyautogui

BaseOptions=mp.tasks.BaseOptions
HandLandmarker=mp.tasks.vision.HandLandmarker
HandLandmarkerOptions=mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode=mp.tasks.vision.RunningMode

options= mp.tasks.vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path='hand_landmarker.task'), running_mode=VisionRunningMode.IMAGE, num_hands=1)

cap=cv2.VideoCapture(0)

screen_width, screen_height = pyautogui.size()


with HandLandmarker.create_from_options(options) as landmarker:

   while True:
    _, frame = cap.read()
   

    frame = cv2.flip(frame, 1)
    frame_height, frame_width, _= frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    landmarker_result = landmarker.detect(mp_image)
    
    
    if landmarker_result.hand_landmarks:
        for hand in landmarker_result.hand_landmarks:
            index_finger=hand[8]
            thumb_finger=hand[4]

            index_x=int(index_finger.x*frame_width)
            index_y=int(index_finger.y*frame_height)
            thumb_x=int(thumb_finger.x*frame_width)
            thumb_y=int(thumb_finger.y*frame_height)


            cv2.circle(frame, (index_x, index_y), 10, (255,255, 255), -1)
            cv2.circle(frame, (thumb_x, thumb_y), 10, (255, 255, 255), -1)

            screen_index_x = (screen_width / frame_width) * index_x
            screen_index_y = (screen_height / frame_height) * index_y
            screen_thumb_x = (screen_width / frame_width) * thumb_x
            screen_thumb_y = (screen_height / frame_height) * thumb_y

            pyautogui.moveTo(screen_index_x, screen_index_y)

            if abs(index_y - thumb_y) < 20:
                pyautogui.click()
                pyautogui.sleep(1)
    cv2.imshow('Virtual Mouse', frame)
    cv2.waitKey(1)