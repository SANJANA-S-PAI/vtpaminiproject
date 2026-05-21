from flask import Flask, render_template, request, jsonify, Response
import cv2, numpy as np, threading, time
from pose import PoseAnalyzer

app      = Flask(__name__)
camera   = None
analyzer = PoseAnalyzer()
cam_lock = threading.Lock()

state = {
    "repCount":0,"phase":"down",
    "feedback":"Raise your forearm toward your shoulder.",
    "accuracy":0,"angle":0,"landmark_status":"waiting",
    "resting":False,"rest_remaining":0
}

def get_cam():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return camera

def gen_frames():
    while True:
        with cam_lock:
            cam = get_cam()
            ok, frame = cam.read()
        if not ok:
            time.sleep(0.05); continue
        frame  = cv2.flip(frame, 1)
        result = analyzer.analyze(frame, state["repCount"], state["phase"])
        state.update({k:result[k] for k in
            ("repCount","phase","feedback","accuracy","angle","landmark_status","resting","rest_remaining")})
        _, buf = cv2.imencode('.jpg', result["annotated_frame_raw"], [cv2.IMWRITE_JPEG_QUALITY, 82])
        yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n'
        time.sleep(0.033)

@app.route('/')
def home(): return render_template("index.html")

@app.route('/therapy')
def therapy():
    state.update({"repCount":0,"phase":"down","feedback":"","accuracy":0,
                  "angle":0,"landmark_status":"waiting","resting":False,"rest_remaining":0})
    analyzer.resting = False
    return render_template("therapy.html")

@app.route('/report')
def report(): return render_template("report.html")

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/state')
def get_state(): return jsonify(state)

@app.route('/reset_reps', methods=['POST'])
def reset_reps():
    state.update({"repCount":0,"phase":"down","resting":False,"rest_remaining":0})
    analyzer.resting = False
    return jsonify({"ok":True})

if __name__ == "__main__":
    print("\n" + "="*48)
    print("  VPTA — Virtual Physical Therapy Assistant")
    print("  Open browser: http://localhost:5000")
    print("="*48 + "\n")
    app.run(debug=False, threaded=True)
