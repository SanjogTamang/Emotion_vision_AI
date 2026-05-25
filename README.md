# Real-Time Facial Emotion Detection

A beginner-friendly full-stack web app for live facial emotion detection. The app uses Python Flask, OpenCV, and TensorFlow/Keras, and works on both laptops and mobile browsers.

## What’s Included

- `app.py` — Flask web backend with a camera inference API
- `templates/index.html` — clean responsive UI
- `static/css/style.css` — modern styling and mobile support
- `static/js/main.js` — webcam capture, AJAX requests, and live UI updates
- `detector.py` — face detection, preprocessing, model inference, and stabilization logic
- `requirements.txt` — all Python dependencies for the web app and model
- `emotion_model.h5` — trained emotion recognition model

## Key Features

- Live browser webcam feed on laptop and mobile devices
- Real-time face detection and emotion prediction
- Confidence percentage display
- Temporal smoothing for stable emotion labels
- QR code access for easy phone browser connection
- Responsive layout optimized for small screens

## Setup Instructions

1. Create and activate a Python virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```

2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

3. Confirm `emotion_model.h5` is present in the project root.

4. Run the web app:
   ```powershell
   python app.py
   ```

5. Open the URL shown in your browser (for example `http://0.0.0.0:5000/`).

6. Scan the QR code on the page to open the app on your phone.

## How It Works

1. `app.py` loads the Keras emotion model and exposes `/api/emotion`.
2. The browser captures the webcam feed using `getUserMedia`.
3. The frontend sends frames to `/api/emotion` for prediction.
4. The backend returns stable labels and confidence scores.
5. The UI displays live emotion status, face count, and response timing.

## Start the Legacy Desktop Demo

If you want to run the original OpenCV desktop demo instead, use:

```powershell
python main.py
```

## Project Structure

- `app.py` — web server and API
- `main.py` — legacy desktop demo loop
- `detector.py` — model loading and emotion detection logic
- `templates/index.html` — web application UI
- `static/css/style.css` — responsive styles
- `static/js/main.js` — camera capture and API integration
- `requirements.txt` — dependencies
- `emotion_model.h5` — trained model file

## Troubleshooting

- If the browser cannot open the camera, make sure you allowed camera access.
- If the phone cannot connect, ensure both devices are on the same Wi-Fi network.
- If the app shows a blank screen, refresh the page and verify the server is running.
- For model issues, verify `emotion_model.h5` exists and is compatible with TensorFlow.
