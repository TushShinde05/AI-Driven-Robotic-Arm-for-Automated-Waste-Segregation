import cv2
import tensorflow as tf
import numpy as np
import serial
import time
import threading
import speech_recognition as sr
from datetime import datetime

# ─────────────────────────────────────────────
#  CONFIG & CONSTANTS
# ─────────────────────────────────────────────
SERIAL_PORT   = 'COM3'
BAUD_RATE     = 9600
COOLDOWN_SEC  = 5           
CONF_THRESH   = 0.70        
CAM_INDEX     = 1

# Colors (BGR)
CLR_BIO      = (60,  200, 80)    
CLR_NONBIO   = (50,  80,  220)   
CLR_WAIT     = (30,  165, 255)   
CLR_IDLE     = (200, 200, 200)   
CLR_PANEL    = (15,  15,  15)    
CLR_WHITE    = (255, 255, 255)
CLR_YELLOW   = (0,   220, 255)
CLR_VOICE    = (255, 120, 0)     

FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX
FONT_NORM = cv2.FONT_HERSHEY_SIMPLEX

# ─────────────────────────────────────────────
#  GLOBAL STATE
# ─────────────────────────────────────────────
voice_command = "WAITING"  
last_heard = "" # To show what the AI actually heard for debugging

# ─────────────────────────────────────────────
#  ERROR-PROOF VOICE RECOGNITION
# ─────────────────────────────────────────────
def voice_listener_thread():
    global voice_command, last_heard
    recognizer = sr.Recognizer()
    
    # Sensitivity Tweaks
    recognizer.energy_threshold = 300  # Adjust based on room noise
    recognizer.dynamic_energy_threshold = True
    
    # Phonetic Aliases (The "Error-Proof" Part)
    BIO_KEYWORDS = ["bio", "biographical", "bi-o", "buy o", "buy-o", "bye", "by", "bi"]
    NON_BIO_KEYWORDS = ["non", "plastic", "not bio", "manmade"]

    print("[VOICE] Professional Listener Active.")
    
    while True:
        with sr.Microphone() as source:
            # Short ambient adjustment to keep it snappy
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            try:
                # We use a short phrase limit to keep the loop fast
                audio = recognizer.listen(source, phrase_time_limit=2)
                text = recognizer.recognize_google(audio).lower()
                last_heard = text # Update UI so you know what it's hearing
                
                # Check for NON-BIO first (since it contains the word "bio")
                if any(word in text for word in NON_BIO_KEYWORDS):
                    voice_command = "NON-BIO"
                # Check for BIO
                elif any(word in text for word in BIO_KEYWORDS):
                    voice_command = "BIO"
                
                print(f"[VOICE] Recognized: '{text}' -> Set to: {voice_command}")
                
            except:
                pass 

vt = threading.Thread(target=voice_listener_thread, daemon=True)
vt.start()

# ─────────────────────────────────────────────
#  INITIALIZATION
# ─────────────────────────────────────────────
print("[INFO] Loading MobileNetV2...")
model = tf.keras.models.load_model("waste_model.h5")

try:
    arduino = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    time.sleep(2)
    arduino_ok = True
    print(f"[INFO] Arduino connected on {SERIAL_PORT}")
except:
    arduino_ok = False
    print("[WARN] Running in Simulation Mode")

cap = cv2.VideoCapture(CAM_INDEX)

busy = False
last_action_time = 0
session_total = 0
last_label = "System Ready"
label_color = CLR_IDLE
fps_start = time.time()
frame_count = 0
fps_val = 0

def draw_conf_bar(img, x, y, w, h, conf, color, label):
    cv2.rectangle(img, (x, y), (x + w, y + h), (40, 40, 40), -1)
    fill = int(w * conf)
    cv2.rectangle(img, (x, y), (x + fill, y + h), color, -1)
    cv2.putText(img, label, (x - 65, y + 12), FONT_NORM, 0.4, (200,200,200), 1)

# ─────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret: break
    
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    current_time = time.time()
    
    frame_count += 1
    if frame_count % 10 == 0:
        fps_val = 10 / (time.time() - fps_start)
        fps_start = time.time()

    rx1, ry1, rx2, ry2 = int(w*0.3), int(h*0.25), int(w*0.7), int(h*0.75)
    crop = frame[ry1:ry2, rx1:rx2]
    
    img_in = cv2.resize(crop, (224, 224)) / 255.0
    img_in = np.expand_dims(img_in, axis=0)
    prediction = float(model.predict(img_in, verbose=0)[0][0])
    
    nonbio_conf = prediction
    bio_conf = 1.0 - prediction

    # LOGIC GATE
    if busy:
        elapsed = current_time - last_action_time
        if elapsed >= COOLDOWN_SEC:
            busy = False
            voice_command = "WAITING"
            last_heard = ""
            last_label = "Ready"
            label_color = CLR_IDLE
        else:
            last_label = f"SORTING... {int(COOLDOWN_SEC - elapsed)}s"
            label_color = CLR_WAIT
    else:
        vis_class = "NONE"
        if nonbio_conf >= CONF_THRESH: vis_class = "NON-BIO"
        elif bio_conf >= CONF_THRESH: vis_class = "BIO"
        
        if vis_class != "NONE":
            if vis_class == voice_command:
                last_label = f"MATCH: {vis_class}"
                label_color = CLR_BIO if vis_class == "BIO" else CLR_NONBIO
                if arduino_ok:
                    cmd = b'1' if vis_class == "NON-BIO" else b'0'
                    arduino.write(cmd)
                busy = True
                session_total += 1
                last_action_time = current_time
            else:
                last_label = f"Confirming {vis_class}..."
                label_color = CLR_YELLOW

    # UI RENDERING
    overlay = frame.copy()
    cv2.rectangle(overlay, (0,0), (w,h), (0,0,0), -1)
    frame = cv2.addWeighted(overlay, 0.2, frame, 0.8, 0)

    # Header
    cv2.rectangle(frame, (0,0), (w, 50), CLR_PANEL, -1)
    cv2.putText(frame, "AI WASTE SORTER - NLP ENABLED", (20, 32), FONT_BOLD, 0.7, CLR_WHITE, 2)
    cv2.putText(frame, f"FPS: {fps_val:.1f}", (w-100, 32), FONT_NORM, 0.5, (150,150,150), 1)

    # ROI Box
    box_clr = label_color if vis_class != "NONE" else CLR_IDLE
    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), box_clr, 2)
    
    # Voice Status Panel (Expanded for Debugging)
    v_bg = (40, 40, 40) if voice_command == "WAITING" else CLR_VOICE
    cv2.rectangle(frame, (20, 70), (280, 130), v_bg, -1)
    cv2.putText(frame, f"CMD: {voice_command}", (35, 95), FONT_BOLD, 0.5, CLR_WHITE, 1)
    cv2.putText(frame, f"HEARD: '{last_heard}'", (35, 115), FONT_NORM, 0.4, (200, 200, 200), 1)

    # Bottom Info Panel
    cv2.rectangle(frame, (0, h-120), (w, h), CLR_PANEL, -1)
    cv2.putText(frame, last_label, (w//2 - 150, h - 85), FONT_BOLD, 0.8, label_color, 2)
    
    draw_conf_bar(frame, 100, h-60, 200, 15, bio_conf, CLR_BIO, "BIO")
    draw_conf_bar(frame, 100, h-35, 200, 15, nonbio_conf, CLR_NONBIO, "NON-BIO")

    cv2.putText(frame, f"TOTAL: {session_total}", (w-150, h-35), FONT_NORM, 0.6, CLR_WHITE, 1)

    cv2.imshow("Waste Sorter v2.0", frame)
    if cv2.waitKey(1) == 27: break

cap.release()
cv2.destroyAllWindows()