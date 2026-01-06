"""
Attendance Marking - Verify face and mark attendance
"""
import cv2
import numpy as np
from database import Database
from liveness import LivenessDetector
from datetime import datetime
from scipy.spatial.distance import cosine

def extract_face_features(face_img):
    """Extract face features using histogram"""
    face_resized = cv2.resize(face_img, (100, 100))
    gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

def compare_faces(features1, features2):
    """Compare two face feature vectors"""
    similarity = 1 - cosine(features1, features2)
    return similarity

def mark_attendance():
    print("\n" + "="*60)
    print("ATTENDANCE MARKING")
    print("="*60)
    
    db = Database()
    
    # Get all registered students
    students = db.get_all_students()
    if not students:
        print("❌ No students registered yet!")
        print("   Please register students first using register.py")
        return
    
    print(f"\n✅ {len(students)} students registered")
    print("\nRegistered Students:")
    for student in students:
        print(f"  • {student['name']} (Roll: {student['roll_number']})")
    
    # Ask for roll number
    print("\n" + "-"*60)
    roll_number = input("Enter your roll number: ").strip()
    
    # Find student by roll number
    student = None
    for s in students:
        if s['roll_number'] == roll_number:
            student = s
            break
    
    if not student:
        print(f"❌ Student with roll number '{roll_number}' not found!")
        return
    
    print(f"✅ Found: {student['name']}")
    
    print("\n" + "-"*60)
    print("FACE VERIFICATION")
    print("-"*60)
    print("Instructions:")
    print("  • Look at the camera")
    print("  • BLINK naturally (required)")
    print("  • Move your head slightly")
    print("  • System will verify your face")
    print("-"*60)
    
    input("\nPress ENTER to start camera...")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot access camera!")
        return
    
    frames = []
    liveness = LivenessDetector()
    matched = False
    best_similarity = 0
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    print("\n🎥 Camera started - Look at camera and BLINK!")
    print("Capturing for verification...")
    
    start_time = cv2.getTickCount()
    duration = 5  # seconds
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frames.append(frame.copy())
        
        # Show live feed
        cv2.putText(frame, "Verifying... Please BLINK naturally", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Time: {int((cv2.getTickCount() - start_time) / cv2.getTickFrequency())}s", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Detect face
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) > 0:
            x, y, w, h = faces[0]
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Extract face
            face_img = frame[y:y+h, x:x+w]
            current_features = extract_face_features(face_img)
            
            # Compare only with selected student
            stored_features = np.array(student['face_encoding'])
            similarity = compare_faces(stored_features, current_features)
            
            if similarity > 0.7 and similarity > best_similarity:  # Good match
                best_similarity = similarity
                matched = True
                cv2.putText(frame, f"Match: {student['name']}", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Attendance - Press Q to cancel', frame)
        
        # Check duration
        elapsed = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
        if elapsed >= duration:
            break
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n❌ Attendance cancelled")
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
    
    # Check if face matched
    if not matched:
        print("\n❌ Face not recognized!")
        print("   Your face doesn't match the registered face")
        print("   Please try again")
        return
    
    # Check if already marked today
    if db.check_attendance_today(student['roll_number']):
        print("\n⚠️  Attendance already marked today!")
        print(f"Student: {student['name']}")
        print(f"Roll Number: {student['roll_number']}")
        return
    
    # Mark attendance
    db.mark_attendance(student['roll_number'], student['name'])
    
    print("\n" + "="*60)
    print("✅ ATTENDANCE MARKED!")
    print(f"Name: {student['name']}")
    print(f"Roll Number: {student['roll_number']}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60 + "\n")

if __name__ == "__main__":
    try:
        mark_attendance()
    except KeyboardInterrupt:
        print("\n\nCancelled by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
