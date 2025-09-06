import cv2
import time
import poseModule as pm

cap = cv2.VideoCapture(r'C:\Users\gulsh\OneDrive\Desktop\computer-vision\pose estimation\PoseVideos\3.mp4')
ptime = 0
detector = pm.poseDetector()
while True:
    success, img = cap.read()
    if not success:
        print("end of video or failed to read frame")
        break

    img = detector.findpose(img)

    lmlist = detector.findPosition(img)
    if len(lmlist) !=0 :
        print(lmlist[14])

    ctime = time.time()
    fps = 1/(ctime-ptime)
    ptime = ctime

    cv2.putText(img, str(int(fps)), (70,50), cv2.FONT_HERSHEY_SIMPLEX, 3, (255,0,0), 3)
    cv2.imshow("Image", img)
    cv2.waitKey(1)    