# Face Biometric Attendance System

Simple face recognition attendance system with anti-spoofing.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Install MongoDB:
   - Download from: https://www.mongodb.com/try/download/community
   - Start MongoDB service

## Usage

**Register a student:**
```bash
python register.py
```

**Mark attendance:**
```bash
python attendance.py
```

## Features
- Face recognition using webcam
- Anti-spoofing (rejects photos)
- Liveness detection (requires blinking)
- MongoDB database storage
- One attendance per day per student
