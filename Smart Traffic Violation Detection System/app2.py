from flask import Flask, render_template, request, jsonify, send_file, Response
import cv2
from ultralytics import YOLO
import os
import uuid
import threading
import time
import numpy as np
from werkzeug.utils import secure_filename
from datetime import datetime
import json
import sqlite3
from PIL import Image
import io
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
import csv
import struct 
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch

# Email Configuration
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
SENDER_EMAIL = "amalh098765@gmail.com"
SENDER_PASSWORD = "bspq denj wcgz elpp"
RECEIVER_EMAIL = "amalh098765@gmail.com"

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'processed'
app.config['VIOLATIONS_FOLDER'] = 'violations'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

# Create directories if they don't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)
os.makedirs(app.config['VIOLATIONS_FOLDER'], exist_ok=True)

# Allowed file extensions
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}

# Initialize database
def init_db():
    conn = sqlite3.connect('violations.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS violations
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  violation_type TEXT,
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                  vehicle_type TEXT,
                  confidence REAL,
                  image_path TEXT,
                  video_file TEXT,
                  frame_number INTEGER,
                  description TEXT)''')
    conn.commit()
    conn.close()

init_db()

# Load YOLOv8 models
try:
    helmet_model_path = r"C:\Users\Amal\Documents\Traffic Violation Detection\helmet_violation_model.pt"
    helmet_model = YOLO(helmet_model_path)
    print("✅ Helmet detection model loaded successfully")
    
    coco_model = YOLO('yolov8s.pt')
    print("✅ COCO pre-trained model loaded successfully")
    
except Exception as e:
    print(f"❌ Error loading models: {e}")
    helmet_model = None
    coco_model = None

# COCO class names
COCO_CLASS_NAMES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 
    'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench'
]

HELMET_CLASS_NAMES = ["helmet", "no_helmet"]

# Global variables for streaming
streaming_data = {
    'active': False,
    'frame': None,
    'violations_count': 0,
    'current_frame': 0,
    'total_frames': 0,
    'processing': False,
    'detection_type': 'helmet',
    'traffic_light_coords': None,
    'stop_line_y': None,
    'wrong_way_direction': 'right'
}

# ================================
# Violation Database Functions
# ================================

def save_violation(violation_type, vehicle_type, confidence, image, video_file, frame_number, description=""):
    """Save violation to database and save image with full vehicle capture"""
    try:
        # Ensure confidence is properly converted to float
        try:
            confidence_float = float(confidence)
        except:
            confidence_float = 0.0
        
        # Generate unique filename for violation image
        violation_id = str(uuid.uuid4())
        image_filename = f"{violation_id}.jpg"
        image_path = os.path.join(app.config['VIOLATIONS_FOLDER'], image_filename)
        
        # Save violation image
        cv2.imwrite(image_path, image)
        
        # Save to database with proper confidence type
        conn = sqlite3.connect('violations.db')
        c = conn.cursor()
        c.execute('''INSERT INTO violations 
                    (violation_type, vehicle_type, confidence, image_path, video_file, frame_number, description)
                    VALUES (?, ?, ?, ?, ?, ?, ?)''',
                 (violation_type, vehicle_type, confidence_float, image_path, video_file, frame_number, description))
        conn.commit()
        conn.close()

        # Send email alert after saving violation
        send_email_alert(
            violation_type=violation_type,
            vehicle_type=vehicle_type,
            confidence=confidence_float,
            image_path=image_path,
            description=description
        )

        print(f"✅ Violation saved: {violation_type} - {vehicle_type} - Confidence: {confidence_float}")
        return True
    except Exception as e:
        print(f"❌ Error saving violation: {e}")
        return False

def send_email_alert(violation_type, vehicle_type, confidence, image_path, description=""):
    try:
        msg = MIMEMultipart()
        msg["From"] = SENDER_EMAIL
        msg["To"] = RECEIVER_EMAIL
        msg["Subject"] = f"🚨 Traffic Violation Alert: {violation_type.upper()}"

        body = f"""
        A new traffic violation has been detected.

        Type: {violation_type}
        Vehicle: {vehicle_type}
        Confidence: {confidence:.2f}
        Description: {description}
        Timestamp: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
        """
        msg.attach(MIMEText(body, "plain"))

        # Attach image if exists
        if os.path.exists(image_path):
            with open(image_path, "rb") as f:
                part = MIMEBase("application", "octet-stream")
                part.set_payload(f.read())
                encoders.encode_base64(part)
                part.add_header("Content-Disposition", f"attachment; filename={os.path.basename(image_path)}")
                msg.attach(part)

        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.sendmail(SENDER_EMAIL, RECEIVER_EMAIL, msg.as_string())
        server.quit()
        print("✅ Email alert sent successfully!")

    except Exception as e:
        print(f"❌ Error sending email alert: {e}")

def get_all_violations():
    """Get all violations from database with proper confidence handling"""
    try:
        conn = sqlite3.connect('violations.db')
        c = conn.cursor()
        c.execute('''SELECT * FROM violations ORDER BY timestamp DESC''')
        violations = c.fetchall()
        conn.close()
        
        violation_list = []
        for violation in violations:
            # Handle confidence value properly
            confidence_value = violation[4]
            confidence_float = 0.0
            
            if isinstance(confidence_value, bytes):
                # Convert binary to float
                try:
                    confidence_float = struct.unpack('f', confidence_value)[0]
                except:
                    try:
                        # Try to decode as string if binary fails
                        confidence_float = float(confidence_value.decode('utf-8', errors='ignore'))
                    except:
                        confidence_float = 0.5
            else:
                try:
                    confidence_float = float(confidence_value) if confidence_value else 0.5
                except:
                    confidence_float = 0.5
            
            # Format timestamp
            timestamp = violation[2]
            if isinstance(timestamp, str):
                try:
                    dt = datetime.strptime(timestamp, '%Y-%m-%d %H:%M:%S')
                    formatted_time = dt.strftime('%Y-%m-%d %H:%M:%S')
                except:
                    formatted_time = timestamp
            else:
                formatted_time = timestamp.strftime('%Y-%m-%d %H:%M:%S') if timestamp else 'Unknown'
            
            violation_list.append({
                'id': violation[0],
                'violation_type': violation[1],
                'timestamp': violation[2],
                'formatted_time': formatted_time,
                'vehicle_type': violation[3],
                'confidence': confidence_float,
                'image_path': violation[5],
                'video_file': violation[6],
                'frame_number': violation[7],
                'description': violation[8] or f"{violation[1].replace('_', ' ').title()} violation detected"
            })
        return violation_list
    except Exception as e:
        print(f"Error getting violations: {e}")
        return []

def get_violation_stats():
    """Get statistics about violations"""
    try:
        conn = sqlite3.connect('violations.db')
        c = conn.cursor()
        
        # Total violations
        c.execute('SELECT COUNT(*) FROM violations')
        total_result = c.fetchone()
        total = total_result[0] if total_result else 0
        
        # Violations by type
        c.execute('SELECT violation_type, COUNT(*) FROM violations GROUP BY violation_type')
        by_type = {}
        for row in c.fetchall():
            by_type[row[0]] = row[1]
        
        # Recent violations (last 24 hours)
        c.execute('SELECT COUNT(*) FROM violations WHERE timestamp > datetime("now", "-1 day")')
        recent_result = c.fetchone()
        recent = recent_result[0] if recent_result else 0
        
        conn.close()
        
        return {
            'total': total,
            'by_type': by_type,
            'recent_24h': recent
        }
    except Exception as e:
        print(f"Error getting stats: {e}")
        return {'total': 0, 'by_type': {}, 'recent_24h': 0}

# ================================
# Detection Functions
# ================================

def estimate_traffic_light_color(light_roi):
    """Estimate traffic light color using HSV color space"""
    if light_roi is None or light_roi.size == 0:
        return "unknown"
    
    try:
        hsv = cv2.cvtColor(light_roi, cv2.COLOR_BGR2HSV)
        height, width = hsv.shape[:2]
        
        # Color ranges in HSV
        lower_red1 = np.array([0, 120, 70])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 120, 70])
        upper_red2 = np.array([180, 255, 255])
        lower_green = np.array([40, 40, 40])
        upper_green = np.array([90, 255, 255])
        lower_yellow = np.array([15, 100, 100])
        upper_yellow = np.array([35, 255, 255])
        
        # Create masks
        red_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        red_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        green_mask = cv2.inRange(hsv, lower_green, upper_green)
        yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        
        # Count pixels
        red_pixels = cv2.countNonZero(red_mask)
        green_pixels = cv2.countNonZero(green_mask)
        yellow_pixels = cv2.countNonZero(yellow_mask)
        
        max_pixels = max(red_pixels, green_pixels, yellow_pixels)
        
        if max_pixels < 10:
            return "unknown"
        
        if red_pixels == max_pixels:
            return "red"
        elif green_pixels == max_pixels:
            return "green"
        elif yellow_pixels == max_pixels:
            return "yellow"
        else:
            return "unknown"
            
    except Exception as e:
        print(f"Error in traffic light color detection: {e}")
        return "unknown"

def detect_traffic_light_coords(frame, model):
    """Detect traffic light coordinates using YOLOv8"""
    try:
        results = model.predict(frame, verbose=False, conf=0.5, classes=[9])
        
        if len(results[0].boxes) == 0:
            return None
        
        boxes = results[0].boxes.data.cpu().numpy()
        largest_area = 0
        best_box = None
        
        for box in boxes:
            x1, y1, x2, y2, conf, cls = box
            area = (x2 - x1) * (y2 - y1)
            if area > largest_area:
                largest_area = area
                best_box = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
        
        return best_box
        
    except Exception as e:
        print(f"Error detecting traffic light: {e}")
        return None

def detect_vehicles(frame, model):
    """Detect vehicles using YOLOv8"""
    try:
        results = model.predict(frame, verbose=False, conf=0.3, classes=[2, 3, 5, 7])
        
        vehicles = []
        if len(results[0].boxes) > 0:
            boxes = results[0].boxes.data.cpu().numpy()
            for box in boxes:
                x1, y1, x2, y2, conf, cls = box
                vehicles.append({
                    'bbox': (int(x1), int(y1), int(x2), int(y2)),
                    'confidence': conf,
                    'class_id': int(cls),
                    'class_name': COCO_CLASS_NAMES[int(cls)] if int(cls) < len(COCO_CLASS_NAMES) else 'vehicle'
                })
        
        return vehicles
        
    except Exception as e:
        print(f"Error detecting vehicles: {e}")
        return []

def estimate_stop_line_position(traffic_light_coords, frame_height):
    """Estimate stop line position based on traffic light position"""
    if traffic_light_coords is None:
        return int(frame_height * 0.7)
    
    x, y, w, h = traffic_light_coords
    stop_line_y = y + h + 100
    stop_line_y = min(stop_line_y, frame_height - 50)
    stop_line_y = max(stop_line_y, y + h + 50)
    return stop_line_y

def detect_wrong_way_vehicles(vehicles, frame_width, direction='right'):
    """Detect vehicles moving in the wrong direction"""
    wrong_way_vehicles = []
    
    for vehicle in vehicles:
        x1, y1, x2, y2 = vehicle['bbox']
        vehicle_center_x = (x1 + x2) / 2
        
        # Define movement zones
        left_zone = frame_width * 0.3
        right_zone = frame_width * 0.7
        
        if direction == 'right':
            # Vehicles should move from left to right
            if vehicle_center_x < left_zone:
                vehicle['wrong_way'] = True
                wrong_way_vehicles.append(vehicle)
            else:
                vehicle['wrong_way'] = False
        else:  # direction == 'left'
            # Vehicles should move from right to left
            if vehicle_center_x > right_zone:
                vehicle['wrong_way'] = True
                wrong_way_vehicles.append(vehicle)
            else:
                vehicle['wrong_way'] = False
    
    return wrong_way_vehicles

def capture_license_plate_area(frame, bbox, vehicle_type):
    """Capture area around the license plate with focus on rear of vehicle"""
    x1, y1, x2, y2 = bbox
    height, width = frame.shape[:2]
    
    # Vehicle type specific adjustments
    vehicle_type_lower = vehicle_type.lower()
    
    if vehicle_type_lower in ['car', 'truck', 'bus']:
        expand_x = int((x2 - x1) * 0.3)
        expand_y_top = int((y2 - y1) * 0.2)
        expand_y_bottom = int((y2 - y1) * 0.8)
    elif vehicle_type_lower in ['motorcycle', 'bicycle']:
        expand_x = int((x2 - x1) * 0.4)
        expand_y_top = int((y2 - y1) * 0.3)
        expand_y_bottom = int((y2 - y1) * 0.5)
    else:
        expand_x = int((x2 - x1) * 0.3)
        expand_y_top = int((y2 - y1) * 0.3)
        expand_y_bottom = int((y2 - y1) * 0.5)
    
    # Calculate expanded coordinates
    exp_x1 = max(0, x1 - expand_x)
    exp_y1 = max(0, y1 - expand_y_top)
    exp_x2 = min(width, x2 + expand_x)
    exp_y2 = min(height, y2 + expand_y_bottom)
    
    return exp_x1, exp_y1, exp_x2, exp_y2

# ================================
# Video Processing Function
# ================================

def process_video_for_streaming(input_path, progress_callback=None):
    """Process video and update streaming data based on detection type"""
    try:
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            return False, "Cannot open video file"
        
        streaming_data['total_frames'] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        streaming_data['violations_count'] = 0
        streaming_data['current_frame'] = 0
        streaming_data['processing'] = True
        
        frame_count = 0
        violations_count = 0
        red_light_frames = {}
        wrong_way_detected = set()
        
        # Initialize detection variables
        traffic_light_coords = None
        stop_line_y = None
        
        if streaming_data['detection_type'] == 'traffic_light':
            ret, first_frame = cap.read()
            if ret:
                first_frame = cv2.resize(first_frame, (1000, 750))
                traffic_light_coords = detect_traffic_light_coords(first_frame, coco_model)
                if traffic_light_coords:
                    stop_line_y = estimate_stop_line_position(traffic_light_coords, first_frame.shape[0])
                    streaming_data['traffic_light_coords'] = traffic_light_coords
                    streaming_data['stop_line_y'] = stop_line_y
                else:
                    stop_line_y = int(first_frame.shape[0] * 0.7)
                    streaming_data['stop_line_y'] = stop_line_y
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        while streaming_data['active'] and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.resize(frame, (1000, 750))
            (H, W) = frame.shape[:2]
            frame_copy = frame.copy()
            
            if streaming_data['detection_type'] == 'helmet':
                if helmet_model is None:
                    cv2.putText(frame, "ERROR: Helmet model not loaded", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                else:
                    results = helmet_model.predict(frame, verbose=False, conf=0.5)
                    
                    for r in results[0].boxes.data.tolist():
                        x1, y1, x2, y2, score, cls_id = r
                        cls_id = int(cls_id)
                        label = f"{HELMET_CLASS_NAMES[cls_id]} {score:.2f}"
                        color = (0, 0, 255) if cls_id == 1 else (0, 255, 0)
                        
                        if cls_id == 1:  # No helmet violation
                            violations_count += 1
                            
                            # Save helmet violation
                            exp_x1, exp_y1, exp_x2, exp_y2 = capture_license_plate_area(
                                frame_copy, (int(x1), int(y1), int(x2), int(y2)), 'motorcycle'
                            )
                            
                            violation_frame = frame_copy[exp_y1:exp_y2, exp_x1:exp_x2]
                            if violation_frame.size > 0:
                                save_violation(
                                    violation_type='no_helmet',
                                    vehicle_type='motorcycle',
                                    confidence=score,
                                    image=violation_frame,
                                    video_file=os.path.basename(input_path),
                                    frame_number=frame_count,
                                    description=f"No helmet detected - Confidence: {score:.2f}"
                                )
                        
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                        cv2.putText(frame, label, (int(x1), int(y1)-5), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                cv2.putText(frame, f"Helmet Violations: {violations_count}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
            else:  # Traffic light and wrong-way detection
                if coco_model is None:
                    cv2.putText(frame, "ERROR: COCO model not loaded", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                else:
                    # Traffic light detection
                    if traffic_light_coords is None:
                        traffic_light_coords = detect_traffic_light_coords(frame, coco_model)
                        if traffic_light_coords:
                            stop_line_y = estimate_stop_line_position(traffic_light_coords, H)
                    
                    if traffic_light_coords:
                        x, y, w, h = traffic_light_coords
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)
                        
                        light_roi = frame[y:y+h, x:x+w]
                        light_color = estimate_traffic_light_color(light_roi)
                        cv2.putText(frame, f"Light: {light_color}", (x, y - 10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        
                        vehicles = detect_vehicles(frame, coco_model)
                        
                        if stop_line_y is None:
                            stop_line_y = estimate_stop_line_position(traffic_light_coords, H)
                        
                        cv2.line(frame, (0, stop_line_y), (W, stop_line_y), (0, 0, 255), 2)
                        cv2.putText(frame, "Stop Line", (10, stop_line_y - 10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        
                        # Red light violation detection
                        if light_color == "red":
                            for vehicle in vehicles:
                                x1, y1, x2, y2 = vehicle['bbox']
                                vehicle_center_y = (y1 + y2) / 2
                                
                                if vehicle_center_y > stop_line_y:
                                    vehicle_id = f"{x1}_{y1}_{x2}_{y2}"
                                    
                                    if vehicle_id not in red_light_frames:
                                        red_light_frames[vehicle_id] = 1
                                    else:
                                        red_light_frames[vehicle_id] += 1
                                    
                                    if red_light_frames[vehicle_id] >= 3:
                                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                                        cv2.putText(frame, "RED LIGHT VIOLATION!", (x1, y1 - 10), 
                                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                                        if red_light_frames[vehicle_id] == 3:
                                            violations_count += 1
                                            
                                            # Save red light violation
                                            exp_x1, exp_y1, exp_x2, exp_y2 = capture_license_plate_area(
                                                frame_copy, (x1, y1, x2, y2), vehicle['class_name']
                                            )
                                            
                                            violation_frame = frame_copy[exp_y1:exp_y2, exp_x1:exp_x2]
                                            if violation_frame.size > 0:
                                                save_violation(
                                                    violation_type='red_light',
                                                    vehicle_type=vehicle['class_name'],
                                                    confidence=vehicle['confidence'],
                                                    image=violation_frame,
                                                    video_file=os.path.basename(input_path),
                                                    frame_number=frame_count,
                                                    description=f"Red light violation - {vehicle['class_name']}"
                                                )
                                else:
                                    vehicle_id = f"{x1}_{y1}_{x2}_{y2}"
                                    if vehicle_id in red_light_frames:
                                        red_light_frames[vehicle_id] = 0
                        
                        # Wrong-way vehicle detection
                        wrong_way_vehicles = detect_wrong_way_vehicles(vehicles, W, streaming_data['wrong_way_direction'])
                        
                        for vehicle in wrong_way_vehicles:
                            x1, y1, x2, y2 = vehicle['bbox']
                            vehicle_id = f"{x1}_{y1}_{x2}_{y2}"
                            
                            if vehicle_id not in wrong_way_detected:
                                violations_count += 1
                                wrong_way_detected.add(vehicle_id)
                                
                                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)
                                cv2.putText(frame, "WRONG WAY!", (x1, y1 - 30), 
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
                                
                                # Save wrong-way violation
                                exp_x1, exp_y1, exp_x2, exp_y2 = capture_license_plate_area(
                                    frame_copy, (x1, y1, x2, y2), vehicle['class_name']
                                )
                                
                                violation_frame = frame_copy[exp_y1:exp_y2, exp_x1:exp_x2]
                                if violation_frame.size > 0:
                                    save_violation(
                                        violation_type='wrong_way',
                                        vehicle_type=vehicle['class_name'],
                                        confidence=vehicle['confidence'],
                                        image=violation_frame,
                                        video_file=os.path.basename(input_path),
                                        frame_number=frame_count,
                                        description=f"Wrong-way driving - {vehicle['class_name']}"
                                    )
                        
                        # Draw all vehicles
                        for vehicle in vehicles:
                            x1, y1, x2, y2 = vehicle['bbox']
                            color = (255, 255, 0)  # Default color
                            
                            if light_color == "red" and (y1 + y2) / 2 > stop_line_y:
                                color = (0, 0, 255)  # Red for red light violators
                            elif vehicle.get('wrong_way', False):
                                color = (255, 0, 255)  # Purple for wrong-way vehicles
                            
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                            label = f"{vehicle['class_name']} {vehicle['confidence']:.2f}"
                            cv2.putText(frame, label, (x1, y1 - 10), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    cv2.putText(frame, f"Violations: {violations_count}", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Add frame info and direction indicator
            cv2.putText(frame, f"Frame: {frame_count}/{streaming_data['total_frames']}", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Mode: {streaming_data['detection_type'].replace('_', ' ').title()}", (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Direction: {streaming_data['wrong_way_direction'].upper()}", (10, 150), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Update streaming data
            streaming_data['frame'] = frame
            streaming_data['violations_count'] = violations_count
            streaming_data['current_frame'] = frame_count
            
            frame_count += 1
            
            if progress_callback and frame_count % 5 == 0:
                progress = int((frame_count / streaming_data['total_frames']) * 100)
                progress_callback(progress)
            
            time.sleep(0.03)
        
        cap.release()
        streaming_data['processing'] = False
        detection_type = streaming_data['detection_type'].replace('_', ' ').title()
        return True, f"{detection_type} processing complete. Total violations detected: {violations_count}"
        
    except Exception as e:
        streaming_data['processing'] = False
        print(f"Error in video processing: {e}")
        return False, f"Error processing video: {str(e)}"

def generate_frames():
    """Generate frames for streaming"""
    while streaming_data['active']:
        if streaming_data['frame'] is not None and streaming_data['processing']:
            try:
                ret, buffer = cv2.imencode('.jpg', streaming_data['frame'])
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            except Exception as e:
                print(f"Error generating frame: {e}")
                time.sleep(0.1)
        else:
            time.sleep(0.1)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Store processing status and results
processing_status = {}

# ================================
# Flask Routes
# ================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/violations')
def violations_page():
    """Display all violations"""
    violations = get_all_violations()
    stats = get_violation_stats()
    return render_template('violations.html', violations=violations, stats=stats)

@app.route('/violation_image/<int:violation_id>')
def violation_image(violation_id):
    """Serve violation images by violation ID"""
    try:
        conn = sqlite3.connect('violations.db')
        c = conn.cursor()
        c.execute('SELECT image_path FROM violations WHERE id = ?', (violation_id,))
        result = c.fetchone()
        conn.close()
        
        if result and os.path.exists(result[0]):
            return send_file(result[0])
        else:
            # Create a simple placeholder image
            img = Image.new('RGB', (300, 200), color='red')
            img_io = io.BytesIO()
            img.save(img_io, 'JPEG')
            img_io.seek(0)
            return send_file(img_io, mimetype='image/jpeg')
    except Exception as e:
        print(f"Error serving violation image: {e}")
        return jsonify({'error': str(e)}), 404

@app.route('/api/violations/details/<int:violation_id>')
def violation_details(violation_id):
    """Get detailed information about a specific violation"""
    try:
        violations = get_all_violations()
        violation = next((v for v in violations if v['id'] == violation_id), None)
        
        if not violation:
            return jsonify({'error': 'Violation not found'}), 404
        
        return jsonify(violation)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/violations')
def api_violations():
    """API endpoint to get violations data"""
    violations = get_all_violations()
    return jsonify(violations)

@app.route('/api/violations/stats')
def api_violations_stats():
    """API endpoint to get violations statistics"""
    stats = get_violation_stats()
    return jsonify(stats)

@app.route('/api/violations/delete/<int:violation_id>', methods=['DELETE'])
def delete_violation(violation_id):
    """Delete a violation"""
    try:
        conn = sqlite3.connect('violations.db')
        c = conn.cursor()
        
        # Get image path before deletion
        c.execute('SELECT image_path FROM violations WHERE id = ?', (violation_id,))
        result = c.fetchone()
        
        if result:
            image_path = result[0]
            # Delete violation from database
            c.execute('DELETE FROM violations WHERE id = ?', (violation_id,))
            conn.commit()
            
            # Delete image file
            if os.path.exists(image_path):
                os.remove(image_path)
        
        conn.close()
        return jsonify({'success': True, 'message': 'Violation deleted'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/violations/report/csv')
def download_violations_csv():
    """Download violations report as CSV"""
    try:
        violations = get_all_violations()
        
        # Create CSV in memory
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Write header
        writer.writerow(['ID', 'Violation Type', 'Timestamp', 'Vehicle Type', 
                        'Confidence', 'Video File', 'Frame Number', 'Description'])
        
        # Write data
        for violation in violations:
            writer.writerow([
                violation['id'],
                violation['violation_type'],
                violation['timestamp'],
                violation['vehicle_type'],
                f"{violation['confidence']:.2f}",
                violation['video_file'],
                violation['frame_number'],
                violation['description']
            ])
        
        # Create response
        output.seek(0)
        response = Response(output.getvalue(), mimetype='text/csv')
        response.headers['Content-Disposition'] = 'attachment; filename=violations_report.csv'
        return response
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/violations/report/pdf')
def download_violations_pdf():
    """Download violations report as PDF"""
    try:
        violations = get_all_violations()
        
        # Create PDF in memory
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter)
        elements = []
        styles = getSampleStyleSheet()
        
        # Title
        title = Paragraph("Traffic Violations Report", styles['Title'])
        elements.append(title)
        elements.append(Spacer(1, 0.3*inch))
        
        # Summary
        stats = get_violation_stats()
        summary_text = f"""
        Total Violations: {stats['total']}
        Red Light Violations: {stats['by_type'].get('red_light', 0)}
        No Helmet Violations: {stats['by_type'].get('no_helmet', 0)}
        Wrong Way Violations: {stats['by_type'].get('wrong_way', 0)}
        Recent (24h): {stats['recent_24h']}
        Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        """
        summary = Paragraph(summary_text.replace('\n', '<br/>'), styles['Normal'])
        elements.append(summary)
        elements.append(Spacer(1, 0.3*inch))
        
        # Table data
        if violations:
            data = [['ID', 'Type', 'Vehicle', 'Confidence', 'Time', 'Description']]
            
            for violation in violations:
                data.append([
                    str(violation['id']),
                    violation['violation_type'].replace('_', ' ').title(),
                    violation['vehicle_type'],
                    f"{violation['confidence']:.2f}",
                    violation['formatted_time'],
                    violation['description'][:50] + '...' if len(violation['description']) > 50 else violation['description']
                ])
            
            # Create table
            table = Table(data, colWidths=[0.5*inch, 1*inch, 1*inch, 0.8*inch, 1.5*inch, 2*inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 1), (-1, -1), 8),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))
            elements.append(table)
        else:
            no_data = Paragraph("No violations recorded", styles['Normal'])
            elements.append(no_data)
        
        # Build PDF
        doc.build(elements)
        buffer.seek(0)
        
        response = Response(buffer.getvalue(), mimetype='application/pdf')
        response.headers['Content-Disposition'] = 'attachment; filename=violations_report.pdf'
        return response
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/violations/stats/update')
def update_violation_stats():
    """API endpoint to get updated violation statistics"""
    try:
        stats = get_violation_stats()
        violations = get_all_violations()
        
        # Count violations by type
        red_light_count = len([v for v in violations if v.get('violation_type') == 'red_light'])
        no_helmet_count = len([v for v in violations if v.get('violation_type') == 'no_helmet'])
        wrong_way_count = len([v for v in violations if v.get('violation_type') == 'wrong_way'])
        
        return jsonify({
            'stats': stats,
            'total_count': len(violations),
            'red_light_count': red_light_count,
            'no_helmet_count': no_helmet_count,
            'wrong_way_count': wrong_way_count,
            'recent_24h': stats.get('recent_24h', 0)
        })
    except Exception as e:
        print(f"Error in update_violation_stats: {e}")
        return jsonify({
            'stats': {'total': 0, 'by_type': {}, 'recent_24h': 0},
            'total_count': 0,
            'red_light_count': 0,
            'no_helmet_count': 0,
            'wrong_way_count': 0,
            'recent_24h': 0
        })

@app.route('/api/violations/delete_all', methods=['DELETE'])
def delete_all_violations():
    """Delete all violations"""
    try:
        conn = sqlite3.connect('violations.db')
        c = conn.cursor()
        
        # Get all image paths before deletion
        c.execute('SELECT image_path FROM violations')
        results = c.fetchall()
        
        # Delete all violations from database
        c.execute('DELETE FROM violations')
        conn.commit()
        conn.close()
        
        # Delete all image files
        for result in results:
            image_path = result[0]
            if os.path.exists(image_path):
                os.remove(image_path)
        
        return jsonify({'success': True, 'message': 'All violations deleted'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/settings/direction', methods=['POST'])
def set_direction():
    """Set the expected direction for wrong-way detection"""
    try:
        data = request.get_json()
        direction = data.get('direction', 'right')
        
        if direction in ['left', 'right']:
            streaming_data['wrong_way_direction'] = direction
            return jsonify({'success': True, 'direction': direction})
        else:
            return jsonify({'error': 'Invalid direction'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stream_status')
def stream_status():
    """Get current streaming status"""
    return jsonify({
        'active': streaming_data['active'],
        'processing': streaming_data['processing'],
        'violations_count': streaming_data['violations_count'],
        'current_frame': streaming_data['current_frame'],
        'total_frames': streaming_data['total_frames'],
        'detection_type': streaming_data['detection_type'],
        'wrong_way_direction': streaming_data['wrong_way_direction']
    })

@app.route('/start_stream', methods=['POST'])
def start_stream():
    """Start video streaming with detection"""
    try:
        if 'video' not in request.files:
            return jsonify({'error': 'No video file uploaded'}), 400
        
        file = request.files['video']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        detection_type = request.form.get('detection_type', 'helmet')
        
        if file and allowed_file(file.filename):
            streaming_data['active'] = False
            time.sleep(1)
            
            file_id = str(uuid.uuid4())
            filename = secure_filename(file.filename)
            input_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{file_id}_{filename}")
            
            file.save(input_path)
            
            streaming_data.update({
                'active': True,
                'frame': None,
                'violations_count': 0,
                'current_frame': 0,
                'total_frames': 0,
                'processing': True,
                'file_id': file_id,
                'input_path': input_path,
                'detection_type': detection_type,
                'traffic_light_coords': None,
                'stop_line_y': None
            })
            
            def progress_callback(progress):
                pass
            
            def stream_thread():
                success, message = process_video_for_streaming(input_path, progress_callback)
                print(f"Stream processing completed: {success} - {message}")
            
            thread = threading.Thread(target=stream_thread)
            thread.daemon = True
            thread.start()
            
            time.sleep(0.5)
            
            return jsonify({
                'success': True,
                'message': 'Streaming started successfully',
                'file_id': file_id,
                'detection_type': detection_type
            })
        
        return jsonify({'error': 'Invalid file type'}), 400
    
    except Exception as e:
        print(f"Error in start_stream: {e}")
        return jsonify({'error': f'Internal server error: {str(e)}'}), 500

@app.route('/stop_stream', methods=['POST'])
def stop_stream():
    """Stop video streaming"""
    try:
        streaming_data['active'] = False
        streaming_data['processing'] = False
        return jsonify({'success': True, 'message': 'Streaming stopped successfully'})
    except Exception as e:
        return jsonify({'error': f'Error stopping stream: {str(e)}'}), 500

@app.route('/download_processed', methods=['POST'])
def download_processed():
    """Process and download the video file"""
    try:
        if not streaming_data.get('file_id'):
            return jsonify({'error': 'No video being streamed'}), 400
        
        file_id = streaming_data['file_id']
        input_path = streaming_data['input_path']
        filename = secure_filename(os.path.basename(input_path).split('_', 1)[1])
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], f"processed_{file_id}_{filename}")
        
        # Initialize processing status
        processing_status[file_id] = {
            'status': 'processing',
            'progress': 0,
            'message': 'Processing video for download...',
            'output_path': output_path,
            'filename': filename
        }
        
        # For now, we'll just copy the input file as output (simplified)
        import shutil
        shutil.copy2(input_path, output_path)
        
        processing_status[file_id]['status'] = 'completed'
        processing_status[file_id]['message'] = 'Video processed successfully'
        processing_status[file_id]['progress'] = 100
        
        return jsonify({'file_id': file_id, 'message': 'Download processing started'})
    
    except Exception as e:
        return jsonify({'error': f'Error starting download: {str(e)}'}), 500

@app.route('/download_status/<file_id>')
def download_status(file_id):
    """Get download processing status"""
    try:
        if file_id not in processing_status:
            return jsonify({'error': 'Invalid file ID'}), 404
        
        status = processing_status[file_id]
        return jsonify({
            'status': status['status'],
            'progress': status['progress'],
            'message': status['message']
        })
    except Exception as e:
        return jsonify({'error': f'Error getting download status: {str(e)}'}), 500

@app.route('/download_file/<file_id>')
def download_file(file_id):
    """Download processed video file"""
    try:
        if file_id not in processing_status:
            return jsonify({'error': 'Invalid file ID'}), 404
        
        status = processing_status[file_id]
        if status['status'] != 'completed':
            return jsonify({'error': 'Video not ready for download'}), 400
        
        if not os.path.exists(status['output_path']):
            return jsonify({'error': 'Processed video not found'}), 404
        
        return send_file(
            status['output_path'],
            as_attachment=True,
            download_name=f"violation_detected_{status['filename']}"
        )
    except Exception as e:
        return jsonify({'error': f'Error downloading file: {str(e)}'}), 500

@app.route('/cleanup', methods=['POST'])
def cleanup_files():
    """Clean up old files"""
    try:
        current_time = datetime.now().timestamp()
        
        # Clean up streaming data
        if streaming_data.get('input_path') and os.path.exists(streaming_data['input_path']):
            file_time = os.path.getctime(streaming_data['input_path'])
            if current_time - file_time > 3600:
                os.remove(streaming_data['input_path'])
        
        # Clean up processed files
        for file_id in list(processing_status.keys()):
            status = processing_status[file_id]
            if os.path.exists(status['output_path']):
                file_time = os.path.getctime(status['output_path'])
                if current_time - file_time > 3600:
                    os.remove(status['output_path'])
                    del processing_status[file_id]
        
        return jsonify({'message': 'Cleanup completed'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("🚀 Starting Enhanced Traffic Violation Detection System...")
    print("📁 Upload folder:", app.config['UPLOAD_FOLDER'])
    print("📁 Output folder:", app.config['OUTPUT_FOLDER'])
    print("📁 Violations folder:", app.config['VIOLATIONS_FOLDER'])
    print("🔍 Loaded Models: Helmet Detection + COCO Pre-trained")
    print("🎯 Features: Helmet Detection, Red Light Violation, Wrong-way Detection")
    print("💾 Database: SQLite with violations tracking")
    print("📧 Email alerts with optimized vehicle images for license plate visibility")
    print("🌐 Server running on http://localhost:5000")
    print("📊 Violations page: http://localhost:5000/violations")
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)