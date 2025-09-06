import cv2
import mediapipe as mp
import time

class poseDetector():

    def __init__(self, mode=False, upBody = False, smooth = True, detectionCon = 0.5, trackCon = 0.5):

        self.mode = mode
        self.upBody = upBody 
        self.smooth = smooth
        self.detectionCon = detectionCon
        self.trackCon = trackCon
        
        static_image_mode = False,
        upper_body_only = False
        smooth_landmarks = True
        min_detection_confidence = 0.5
        min_tracking_confidence = 0.5

        self.mpDraw = mp.solutions.drawing_utils
        self.mpPose = mp.solutions.pose
        self.pose = self.mpPose.Pose(
            static_image_mode=self.mode,
            model_complexity=1,  # full body (0=lite, 1=full, 2=heavy)
            smooth_landmarks=self.smooth,
            enable_segmentation=self.upBody,  # this is what "upBody" was mapped to
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )

    def findpose(self,img, draw=True):

        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        cv2.namedWindow("Image", cv2.WINDOW_NORMAL)   # allow resizing
        self.results = self.pose.process(imgRGB)

        if self.results.pose_landmarks:
            if draw:    
                self.mpDraw.draw_landmarks(img, self.results.pose_landmarks, self.mpPose.POSE_CONNECTIONS)

        return img        

    def findPosition(self, img, draw=True):
        lmlist = []
        if self.results.pose_landmarks:
            for id, lm in enumerate(self.results.pose_landmarks.landmark) :
                h, w, c = img.shape
                #print(id,lm)
                cx, cy = int(lm.x*w), int(lm.y*h) 
                lmlist.append([id, cx, cy])

                if draw :
                    cv2.circle(img, (cx,cy), 5, (255,0,0), cv2.FILLED)

        return lmlist


def main():
    cap = cv2.VideoCapture(r'C:\Users\gulsh\OneDrive\Desktop\computer-vision\pose estimation\PoseVideos\3.mp4')
    ptime = 0
    detector = poseDetector()
    while True:
        success, img = cap.read()
        if not success:
            print("end of video or failed to read frame")
            break

        img = detector.findpose(img)

        lmlist = detector.findPosition(img)
        if len(lmlist) != 0 :
            print(lmlist[14])

        ctime = time.time()
        fps = 1/(ctime-ptime)
        ptime = ctime

        cv2.putText(img, str(int(fps)), (70,50), cv2.FONT_HERSHEY_SIMPLEX, 3, (255,0,0), 3)
        cv2.imshow("Image", img)
        cv2.waitKey(1)    

if __name__ == "__main__":
    main()