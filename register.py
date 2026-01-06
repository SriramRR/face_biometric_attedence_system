"""
Face Registration - Register student with face capture
"""
import cv2
import numpy as np
from database import Database
from liveness import LivenessDetector

def extract_face_features(face_img):
    """Extract face features using histogram"""
    face_resized = cv2.resize(face_img, (100, 100))
    gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

def register_face():
    print("\n" + "="*60)
    print("STUDENT REGISTRATION")
    print("="*60)
    
    # Get student details
    roll_number = input("\nEnter Roll Number: ").strip()
    name = input("Enter Name: ").strip()
    
    if not roll_number or not name:
        print("❌ Roll number and name are required!")
        return
    
    # Check if already registered
    db = Database()
    if db.get_student(roll_number):
        print(f"❌ Roll number {roll_number} already registered!")
        return
    
    print("\n" + "-"*60)
    print("FACE CAPTURE")
    print("-"*60)
    print("Instructions:")
    print("  • Look at the camera")
    print("  • Keep your face centered")
    print("  • BLINK naturally (required for verification)")
    print("  • Move your head slightly")
    print("  • Capturing for 5 seconds...")
    print("-"*60)
    
    input("\nPress ENTER to start camera...")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot access camera!")
        return
    
    frames = []
    face_features = []
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    liveness = LivenessDetector()
    
    print("\n🎥 Camera started - Look at the camera and BLINK!")
    
    start_time = cv2.getTickCount()
    duration = 5  # seconds
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frames.append(frame.copy())
        
        # Show live feed
        cv2.putText(frame, "Capturing... Please BLINK naturally", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Time: {int((cv2.getTickCount() - start_time) / cv2.getTickFrequency())}s", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Detect face
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) > 0:
            # Draw rectangle
            x, y, w, h = faces[0]
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Extract face
            face_img = frame[y:y+h, x:x+w]
            features = extract_face_features(face_img)
            face_features.append(features)
        
        cv2.imshow('Registration - Press Q to cancel', frame)
        
        # Check duration
        elapsed = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
        if elapsed >= duration:
            break
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n❌ Registration cancelled")
            cap.release()
            cv2.destroyAllWindows()
            return
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Verify liveness
    print("\nVerifying liveness (anti-spoofing)...")
    if not liveness.check_liveness(frames):
        print("❌ Liveness check failed!")
        print("   You must be a REAL person (not a photo)")
        print("   Please blink and move naturally")
        return
    
    # Check texture
    if not liveness.check_texture(frames[-1]):
        print("❌ Image appears to be a photo!")
        print("   Please use live camera, not a printed photo")
        return
    
    print("✅ Liveness verified")
    
    # Check if face was captured
    if len(face_features) == 0:
        print("❌ No face detected! Please try again")
        return
    
    # Use average features
    avg_encoding = np.mean(face_features, axis=0)
    
    # Save to database
    print("\nSaving to database...")
    db.register_student(roll_number, name, avg_encoding)
    
    print("\n" + "="*60)
    print("✅ REGISTRATION SUCCESSFUL!")
    print(f"Roll Number: {roll_number}")
    print(f"Name: {name}")
    print(f"Face encodings captured: {len(face_features)}")
    print("="*60 + "\n")

if __name__ == "__main__":
    try:
        register_face()
    except KeyboardInterrupt:
        print("\n\nCancelled by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
