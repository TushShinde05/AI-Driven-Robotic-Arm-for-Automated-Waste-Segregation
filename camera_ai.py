import cv2
import tensorflow as tf
import numpy as np
import serial
import threading
import speech_recognition as sr
import time
from datetime import datetime

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
SERIAL_PORT   = 'COM3'
BAUD_RATE     = 9600
COOLDOWN_SEC  = 30          # seconds to wait between detections
CONF_THRESH   = 0.60        # confidence must exceed this to trigger action
CAM_INDEX     = 1

# UI colours (BGR)
CLR_BIO      = (60,  200, 80)    # green
CLR_NONBIO   = (50,  80,  220)   # red-ish
CLR_WAIT     = (30,  165, 255)   # orange
CLR_IDLE     = (200, 200, 200)   # grey
CLR_BOX      = (255, 100, 30)    # detection box (blue-ish)
CLR_PANEL    = (20,  20,  20)    # dark panel bg
CLR_WHITE    = (255, 255, 255)
CLR_YELLOW   = (0,   220, 255)

FONT      = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX

# ─────────────────────────────────────────────
#  LOAD MODEL
# ─────────────────────────────────────────────
print("[INFO] Loading model...")
model = tf.keras.models.load_model("waste_model.h5")
print("[INFO] Model loaded.")

# ─────────────────────────────────────────────
#  CONNECT ARDUINO
# ─────────────────────────────────────────────
try:
    arduino = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    time.sleep(3)
    arduino_ok = True
    print(f"[INFO] Arduino connected on {SERIAL_PORT}")
except Exception as e:
    arduino_ok = False
    arduino = None
    print(f"[WARN] Arduino not connected: {e}")

# ─────────────────────────────────────────────
#  CAMERA
# ─────────────────────────────────────────────
cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    print("[ERROR] Could not open camera.")
    exit()

# ─────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────
busy            = False
last_action_time = 0
session_bio      = 0
session_nonbio   = 0
last_label       = "Waiting for object..."
last_conf        = 0.0
last_detect_time = None
label_color      = CLR_IDLE
fps_time         = time.time()
fps_val          = 0
frame_count      = 0

# ─────────────────────────────────────────────
#  HELPER: draw rounded rectangle
# ─────────────────────────────────────────────
def draw_rounded_rect(img, pt1, pt2, color, radius=12, thickness=-1, alpha=0.55):
    overlay = img.copy()
    x1, y1 = pt1
    x2, y2 = pt2
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
    cv2.circle(overlay, (x1 + radius, y1 + radius), radius, color, thickness)
    cv2.circle(overlay, (x2 - radius, y1 + radius), radius, color, thickness)
    cv2.circle(overlay, (x1 + radius, y2 - radius), radius, color, thickness)
    cv2.circle(overlay, (x2 - radius, y2 - radius), radius, color, thickness)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

# ─────────────────────────────────────────────
#  HELPER: confidence bar
# ─────────────────────────────────────────────
def draw_conf_bar(img, x, y, w, h, conf, color):
    # background track
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (100, 100, 100), 1)
    # fill
    fill = int(w * conf)
    if fill > 0:
        cv2.rectangle(img, (x, y), (x + fill, y + h), color, -1)
    # threshold marker
    thresh_x = x + int(w * CONF_THRESH)
    cv2.line(img, (thresh_x, y - 3), (thresh_x, y + h + 3), CLR_YELLOW, 2)

# ─────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────
print("[INFO] Starting detection. Press ESC to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Camera frame lost.")
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    # ── FPS counter ──
    frame_count += 1
    if frame_count % 15 == 0:
        fps_val = 15 / (time.time() - fps_time)
        fps_time = time.time()

    # ── Detection ROI ──
    rx1, ry1 = int(w * 0.28), int(h * 0.22)
    rx2, ry2 = int(w * 0.72), int(h * 0.78)
    crop = frame[ry1:ry2, rx1:rx2]

    # ── Preprocess ──
    img_in = cv2.resize(crop, (224, 224))
    img_in = cv2.GaussianBlur(img_in, (5, 5), 0)
    img_in = img_in / 255.0
    img_in = np.reshape(img_in, (1, 224, 224, 3))

    # ── Predict ──
    raw_conf = float(model.predict(img_in, verbose=0)[0][0])
    # raw_conf → 1.0 means Non-Bio, 0.0 means Bio
    nonbio_conf = raw_conf
    bio_conf    = 1.0 - raw_conf
    current_time = time.time()

    # ── Decision logic ──
    if busy:
        remaining = int(COOLDOWN_SEC - (current_time - last_action_time))
        remaining = max(0, remaining)
        last_label   = f"SORTING... wait {remaining}s"
        label_color  = CLR_WAIT
        box_color    = CLR_WAIT

        if current_time - last_action_time >= COOLDOWN_SEC:
            busy = False
            last_label  = "Ready — place next object"
            label_color = CLR_IDLE
            print("[INFO] Ready for next object")
    else:
        if nonbio_conf >= CONF_THRESH:
            last_label  = f"NON-BIODEGRADABLE  {nonbio_conf:.0%}"
            label_color = CLR_NONBIO
            box_color   = CLR_NONBIO
            last_conf   = nonbio_conf

            if arduino_ok:
                arduino.write(b'1')
            print(f"[SEND] NON-BIO  conf={nonbio_conf:.2f}")

            session_nonbio   += 1
            last_detect_time  = datetime.now().strftime("%H:%M:%S")
            busy              = True
            last_action_time  = current_time

        elif bio_conf >= CONF_THRESH:
            last_label  = f"BIODEGRADABLE  {bio_conf:.0%}"
            label_color = CLR_BIO
            box_color   = CLR_BIO
            last_conf   = bio_conf

            if arduino_ok:
                arduino.write(b'0')
            print(f"[SEND] BIO  conf={bio_conf:.2f}")

            session_bio      += 1
            last_detect_time  = datetime.now().strftime("%H:%M:%S")
            busy              = True
            last_action_time  = current_time

        else:
            # Below threshold — show best guess without acting
            if nonbio_conf > bio_conf:
                last_label  = f"Low conf — maybe Non-Bio ({nonbio_conf:.0%})"
            else:
                last_label  = f"Low conf — maybe Bio ({bio_conf:.0%})"
            label_color = CLR_IDLE
            box_color   = CLR_BOX

    # ═══════════════════════════════════════
    #  DRAW UI
    # ═══════════════════════════════════════

    # ── 1. Dim background slightly ──
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

    # ── 2. Detection box ──
    if not busy:
        box_color = label_color if label_color != CLR_IDLE else CLR_BOX
    thickness = 3
    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), box_color, thickness)
    # corner accents
    seg = 25
    for (cx, cy, dx, dy) in [(rx1, ry1, 1, 1), (rx2, ry1, -1, 1),
                              (rx1, ry2, 1, -1), (rx2, ry2, -1, -1)]:
        cv2.line(frame, (cx, cy), (cx + dx * seg, cy), box_color, 4)
        cv2.line(frame, (cx, cy), (cx, cy + dy * seg), box_color, 4)

    # ── 3. "Place object here" hint ──
    hint = "[ Place object here ]"
    (hw, _) = cv2.getTextSize(hint, FONT, 0.5, 1)
    cv2.putText(frame, hint, (rx1 + (rx2 - rx1 - hw[0]) // 2, ry1 - 10),
                FONT, 0.5, box_color, 1)

    # ── 4. TOP PANEL — title bar ──
    panel_h = 52
    panel_ov = frame.copy()
    cv2.rectangle(panel_ov, (0, 0), (w, panel_h), CLR_PANEL, -1)
    cv2.addWeighted(panel_ov, 0.75, frame, 0.25, 0, frame)
    title = "WASTE SORTER  -  AI Robotic Arm"
    cv2.putText(frame, title, (14, 34), FONT_BOLD, 0.75, CLR_YELLOW, 2)
    # FPS
    cv2.putText(frame, f"FPS {fps_val:.1f}", (w - 110, 34),
                FONT, 0.55, (160, 160, 160), 1)
    # Arduino status dot
    dot_color = (60, 200, 60) if arduino_ok else (50, 50, 200)
    cv2.circle(frame, (w - 130, 27), 7, dot_color, -1)

    # ── 5. BOTTOM PANEL ──
    bp_h = 140
    bp_y = h - bp_h
    bot_ov = frame.copy()
    cv2.rectangle(bot_ov, (0, bp_y), (w, h), CLR_PANEL, -1)
    cv2.addWeighted(bot_ov, 0.78, frame, 0.22, 0, frame)

    # Main status label
    (lw, lh) = cv2.getTextSize(last_label, FONT_BOLD, 0.85, 2)[0]
    cv2.putText(frame, last_label,
                ((w - lw) // 2, bp_y + 38),
                FONT_BOLD, 0.85, label_color, 2)

    # ── 6. Confidence bars ──
    bar_x    = 30
    bar_w    = w - 60
    bar_h_px = 14

    # Bio bar (green)
    by = bp_y + 58
    cv2.putText(frame, "Bio", (bar_x, by + 11), FONT, 0.45, CLR_BIO, 1)
    draw_conf_bar(frame, bar_x + 48, by, bar_w - 140, bar_h_px, bio_conf, CLR_BIO)
    cv2.putText(frame, f"{bio_conf:.0%}",
                (bar_x + 48 + bar_w - 140 + 8, by + 11),
                FONT, 0.45, CLR_BIO, 1)

    # Non-bio bar (red)
    ny = bp_y + 82
    cv2.putText(frame, "Non-Bio", (bar_x, ny + 11), FONT, 0.45, CLR_NONBIO, 1)
    draw_conf_bar(frame, bar_x + 68, ny, bar_w - 160, bar_h_px, nonbio_conf, CLR_NONBIO)
    cv2.putText(frame, f"{nonbio_conf:.0%}",
                (bar_x + 68 + bar_w - 160 + 8, ny + 11),
                FONT, 0.45, CLR_NONBIO, 1)

    # ── 7. Session counters (bottom right) ──
    total = session_bio + session_nonbio
    cx = w - 200
    cv2.putText(frame, f"Session Total: {total}", (cx, bp_y + 20),
                FONT, 0.48, CLR_WHITE, 1)
    cv2.putText(frame, f"  Bio       : {session_bio}", (cx, bp_y + 40),
                FONT, 0.48, CLR_BIO, 1)
    cv2.putText(frame, f"  Non-Bio   : {session_nonbio}", (cx, bp_y + 60),
                FONT, 0.48, CLR_NONBIO, 1)
    if last_detect_time:
        cv2.putText(frame, f"Last at {last_detect_time}", (cx, bp_y + 80),
                    FONT, 0.42, (160, 160, 160), 1)

    # Threshold legend
    cv2.putText(frame, f"Threshold: {CONF_THRESH:.0%}",
                (bar_x, h - 10), FONT, 0.42, CLR_YELLOW, 1)

    # ── 8. Cooldown progress ring ──
    if busy:
        elapsed = current_time - last_action_time
        progress = min(elapsed / COOLDOWN_SEC, 1.0)
        cx_r, cy_r, radius_r = w - 40, panel_h + 40, 22
        cv2.circle(frame, (cx_r, cy_r), radius_r, (60, 60, 60), 3)
        angle = int(360 * progress)
        cv2.ellipse(frame, (cx_r, cy_r), (radius_r, radius_r),
                    -90, 0, angle, CLR_WAIT, 3)
        pct_txt = f"{int(progress * 100)}%"
        (tw, _) = cv2.getTextSize(pct_txt, FONT, 0.35, 1)[0]
        cv2.putText(frame, pct_txt, (cx_r - tw // 2, cy_r + 5),
                    FONT, 0.35, CLR_WAIT, 1)

    # ── 9. ESC hint ──
    cv2.putText(frame, "ESC to quit", (14, h - 10),
                FONT, 0.4, (100, 100, 100), 1)

    cv2.imshow("Waste Sorter — AI Robotic Arm", frame)

    if cv2.waitKey(1) == 27:
        break

# ─────────────────────────────────────────────
#  CLEANUP
# ─────────────────────────────────────────────
print("\n── Session Summary ──")
print(f"  Biodegradable    : {session_bio}")
print(f"  Non-Biodegradable: {session_nonbio}")
print(f"  Total sorted     : {session_bio + session_nonbio}")

cap.release()
cv2.destroyAllWindows()
if arduino_ok and arduino:
    arduino.close()
