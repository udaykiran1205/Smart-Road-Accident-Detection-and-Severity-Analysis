import cv2
import numpy as np
import gradio as gr
from ultralytics import YOLO
import tensorflow as tf
import time
import csv
import os
import smtplib
from email.message import EmailMessage
from datetime import datetime

# --- 1. CONFIGURATION ---
SENDER_EMAIL = os.getenv("SENDER_EMAIL")
SENDER_PASSWORD = os.getenv("SENDER_PASSWORD")
RECEIVER_EMAIL = os.getenv("RECEIVER_EMAIL")

last_alert_time = 0
ALERT_COOLDOWN = 60 

print("System Initializing: Loading YOLOv8 + Dual-CNN Hybrid Engine...")
yolo_model = YOLO('yolov8n.pt')
model_1 = tf.keras.models.load_model('accident_detector_model1.keras')
model_2 = tf.keras.models.load_model('severity_classifier_model2.keras')
print("System Ready. Monitoring All Vehicle Types.")

# --- 2. ALERT & LOGGING LOGIC ---

def handle_emergency(severity, confidence):
    global last_alert_time
    # Save to CSV for MODERATE and MAJOR
    if severity in ["MODERATE", "MAJOR"]:
        log_file = "accident_logs.csv"
        file_exists = os.path.isfile(log_file)
        with open(log_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['Timestamp', 'Severity', 'Confidence'])
            writer.writerow([datetime.now().strftime('%Y-%m-%d %H:%M:%S'), severity, f"{confidence:.2f}"])

    # Email Alert ONLY for MAJOR
    if severity == "MAJOR":
        current_time = time.time()
        if (current_time - last_alert_time) > ALERT_COOLDOWN:
            try:
                msg = EmailMessage()
                msg.set_content(f"CRITICAL: A MAJOR accident was detected at {datetime.now().strftime('%H:%M:%S')}. Immediate response required.")
                msg['Subject'] = "🚨 EMERGENCY: MAJOR ACCIDENT DETECTED"
                msg['From'] = SENDER_EMAIL
                msg['To'] = RECEIVER_EMAIL
                with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
                    smtp.login(SENDER_EMAIL, SENDER_PASSWORD)
                    smtp.send_message(msg)
                last_alert_time = current_time
                print(">>> Email Alert Sent! <<<")
            except Exception as e:
                print(f"Mail Error: {e}")

# --- 3. THE ACCURATE PROCESSING ENGINE ---

def smart_analyze(frame):
    if frame is None: return None, "No Feed"
    
    display_frame = frame.copy()
    h_img, w_img, _ = display_frame.shape
    
    # ACCURACY FIX: Expanded classes (Bike, Car, Motor, Bus, Truck) 
    # and LOW CONFIDENCE (0.15) to catch flipped/mangled cars
    results = yolo_model(display_frame, verbose=False, classes=[1, 2, 3, 5, 7], conf=0.15)
    
    status = "No Accident Detected Monitoring Road..."
    
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # CONTEXT FIX: Padding (50px) to see walls, wells, or debris around the car
            pad = 50
            px1, py1 = max(0, x1-pad), max(0, y1-pad)
            px2, py2 = min(w_img, x2+pad), min(h_img, y2+pad)
            
            crop = display_frame[py1:py2, px1:px2]
            
            if crop.size > 0:
                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                crop_ready = np.expand_dims(cv2.resize(crop_rgb, (224, 224)) / 255.0, axis=0)
                
                # Model 1: Accident Check
                if np.argmax(model_1.predict(crop_ready, verbose=0)[0]) == 0:
                    # Model 2: Severity Analysis
                    pred_2 = model_2.predict(crop_ready, verbose=0)
                    idx = np.argmax(pred_2[0])
                    conf = np.max(pred_2[0])
                    
                    label_map = {0: ("MINOR", (0, 255, 0)), 1: ("MODERATE", (0, 255, 255)), 2: ("MAJOR", (0, 0, 255))}
                    severity, color = label_map[idx]
                    
                    status = f"🚨 ACCIDENT: {severity}!"
                    handle_emergency(severity, conf)

                    # Draw thick boxes and high-visibility labels
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 4)
                    cv2.putText(display_frame, severity, (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3)
                    
    return display_frame, status

# --- 4. ORANGE THEME FRONTEND ---

theme = gr.themes.Default(primary_hue="orange", secondary_hue="gray")

def stream_processing(video_path):
    if not video_path: return
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    wait_time = 1.0 / (fps if fps > 0 else 25)

    while cap.isOpened():
        start_t = time.time()
        ret, frame = cap.read()
        if not ret: break
        
        proc_frame, current_status = smart_analyze(frame)
        
        # Yielding to Image component for real-time monitoring feel
        yield cv2.cvtColor(proc_frame, cv2.COLOR_BGR2RGB), current_status
        
        # Syncing playback so it doesn't run too fast
        elapsed = time.time() - start_t
        if wait_time > elapsed:
            time.sleep(wait_time - elapsed)
    cap.release()

with gr.Blocks(theme=theme, title="Smart Accident Monitor") as demo:
    gr.Markdown("# 🛰️ Smart Highway Accident Monitoring System")
    
    with gr.Tabs():
        # TAB 1: WEBCAM
        with gr.TabItem("📹 Live Webcam Monitor"):
            with gr.Row():
                web_in = gr.Image(sources=["webcam"], streaming=True, label="Live Camera")
                web_out = gr.Image(label="AI Real-Time Analysis")
            web_status = gr.Textbox(label="Status", value="Monitoring...")
            
            web_in.stream(fn=lambda f: (cv2.cvtColor(smart_analyze(f)[0], cv2.COLOR_BGR2RGB), smart_analyze(f)[1]), 
                         inputs=web_in, outputs=[web_out, web_status])
            
        # TAB 2: VIDEO FILE
        with gr.TabItem("📁 Instant Video Analysis"):
            with gr.Row():
                vid_in = gr.Video(label="Upload Traffic Video")
                vid_out = gr.Image(label="Live AI Stream") 
            vid_status = gr.Textbox(label="Analysis Status", value="Ready...")
            vid_btn = gr.Button("Start Automatic Monitoring", variant="primary")
            vid_btn.click(stream_processing, inputs=vid_in, outputs=[vid_out, vid_status])

if __name__ == "__main__":
    demo.launch()