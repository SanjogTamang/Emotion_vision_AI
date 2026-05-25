import socket
from io import BytesIO
import os

import cv2
import numpy as np
import qrcode
from flask import Flask, jsonify, render_template, request, send_file

from detector import EmotionDetector

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

MODEL_PATH = "emotion_model.h5"

USE_NGROK = os.getenv("USE_NGROK", "false").lower() == "true"
NGROK_AUTH_TOKEN = os.getenv("NGROK_AUTH_TOKEN", "")
ngrok_url = None


# Get local IP (optional use)
def get_local_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return None


# Return correct URL (ngrok if available)
def get_server_url():
    global ngrok_url
    if ngrok_url:
        return str(ngrok_url)

    return request.url_root


@app.route("/")
def index():
    server_url = get_server_url()
    return render_template("index.html", server_url=server_url)


@app.route("/api/emotion", methods=["POST"])
def api_emotion():
    if "image" not in request.files:
        return jsonify(success=False, message="No image uploaded."), 400

    image_file = request.files["image"]
    image_bytes = image_file.read()

    if not image_bytes:
        return jsonify(success=False, message="Empty image file."), 400

    data = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify(success=False, message="Unable to decode image."), 400

    results = detector.detect_and_predict(frame)

    predictions = []
    for result in results:
        x, y, w, h = result["box"]
        predictions.append({
            "label": result["label"],
            "confidence": round(float(result["confidence"]) * 100.0, 1),
            "box": [int(x), int(y), int(w), int(h)],
        })

    return jsonify(
        success=True,
        predictions=predictions,
        serverUrl=get_server_url(),
        faceCount=len(predictions),
    )


@app.route("/qr-code")
def qr_code():
    url = get_server_url()

    qr = qrcode.QRCode(border=2, box_size=8)
    qr.add_data(url)
    qr.make(fit=True)

    img = qr.make_image(fill_color="black", back_color="white")

    buffer = BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)

    return send_file(buffer, mimetype="image/png")


def create_detector():
    return EmotionDetector(
        model_path=MODEL_PATH,
        smoothing_window=5,
        stabilization_threshold=4,
        max_missing_frames=6,
    )


detector = create_detector()


if __name__ == "__main__":
    # OPTIONAL ngrok auto-run (only works if pyngrok installed)
    if USE_NGROK:
        try:
            from pyngrok import ngrok

            if NGROK_AUTH_TOKEN:
                ngrok.set_auth_token(NGROK_AUTH_TOKEN)

            ngrok_url = ngrok.connect(5000, "http")
            print("\n==============================")
            print("NGROK URL:", ngrok_url)
            print("==============================\n")

        except Exception as e:
            print("ngrok failed:", e)

    app.run(host="0.0.0.0", port=5000, debug=True)