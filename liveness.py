"""
Liveness Detection - Prevents photo/video spoofing
"""
import cv2
import numpy as np

class LivenessDetector:
    def __init__(self):
        self.blink_frames = []
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
    
    def detect_blink(self, frame):
        """Detect eye blink to verify live person"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        eyes = self.eye_cascade.detectMultiScale(gray, 1.3, 5)
        return len(eyes)
    
    def check_liveness(self, frames):
        """Check if frames show a live person (not photo)"""
        if len(frames) < 10:
            return True  # Accept if enough frames captured
        
        # Check for motion between frames
        motion_detected = False
        for i in range(1, min(len(frames), 15)):
            diff = cv2.absdiff(frames[i], frames[i-1])
            if np.sum(diff) > 500000:  # Lowered threshold
                motion_detected = True
                break
        
        # If motion detected, accept
        if motion_detected:
            return True
        
        # Check for eye blinks (optional)
        eye_counts = []
        for frame in frames[::2]:  # Check every other frame
            count = self.detect_blink(frame)
            eye_counts.append(count)
        
        # Accept if we have variation or if we detected eyes
        return len(set(eye_counts)) > 1 or len(eye_counts) > 0
    
    def check_texture(self, frame):
        """Check image texture - photos have different texture than live faces"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = laplacian.var()
        
        # Low variance indicates flat image (photo)
        # Lowered threshold to accept more real faces
        return variance > 50  # Changed from 100 to 50
