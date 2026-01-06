"""
Database Manager for Face Attendance System
"""
from pymongo import MongoClient
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

class Database:
    def __init__(self):
        self.client = MongoClient(os.getenv('MONGODB_URL', 'mongodb://localhost:27017'))
        self.db = self.client[os.getenv('DATABASE_NAME', 'attendance_db')]
        self.students = self.db['students']
        self.attendance = self.db['attendance']
        
        # Create indexes
        self.students.create_index('roll_number', unique=True)
        self.attendance.create_index([('roll_number', 1), ('date', 1)], unique=True)
    
    def register_student(self, roll_number, name, face_encoding):
        """Register a new student"""
        student = {
            'roll_number': roll_number,
            'name': name,
            'face_encoding': face_encoding.tolist(),
            'registered_at': datetime.utcnow()
        }
        self.students.insert_one(student)
        return True
    
    def get_student(self, roll_number):
        """Get student by roll number"""
        return self.students.find_one({'roll_number': roll_number})
    
    def get_all_students(self):
        """Get all students"""
        return list(self.students.find())
    
    def mark_attendance(self, roll_number, name):
        """Mark attendance for today"""
        today = datetime.utcnow().date().isoformat()
        attendance_record = {
            'roll_number': roll_number,
            'name': name,
            'date': today,
            'timestamp': datetime.utcnow()
        }
        try:
            self.attendance.insert_one(attendance_record)
            return True
        except:
            return False  # Already marked
    
    def check_attendance_today(self, roll_number):
        """Check if attendance already marked today"""
        today = datetime.utcnow().date().isoformat()
        return self.attendance.find_one({'roll_number': roll_number, 'date': today}) is not None
