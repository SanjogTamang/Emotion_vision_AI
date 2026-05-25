import os
import numpy as np
import cv2
from collections import deque
from keras.models import load_model

class EmotionDetector:
    def __init__(self, model_path="emotion_model.h5", face_cascade_path=None, smoothing_window=5, stabilization_threshold=5, max_missing_frames=3):
        self.model_path = model_path
        self.face_cascade_path = face_cascade_path or cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
        self.smoothing_window = smoothing_window
        self.stabilization_threshold = stabilization_threshold
        self.max_missing_frames = max_missing_frames
        self.scores_history = deque(maxlen=self.smoothing_window)
        self.current_label = None
        self.current_confidence = 0.0
        self.pending_label = None
        self.pending_count = 0
        self.missing_face_count = 0
        self._load_model()
        self._load_face_detector()

    def _load_model(self):
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        self.model = load_model(self.model_path)

    def _load_face_detector(self):
        if not os.path.isfile(self.face_cascade_path):
            raise FileNotFoundError(f"Face cascade file not found: {self.face_cascade_path}")
        self.face_cascade = cv2.CascadeClassifier(self.face_cascade_path)

    def _preprocess_face(self, face_image):
        face_gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        face_resized = cv2.resize(face_gray, (48, 48))
        face_normalized = face_resized.astype("float32") / 255.0
        face_input = np.expand_dims(face_normalized, axis=(0, -1))
        return face_input

    def _smooth_scores(self, scores):
        scores = np.array(scores, dtype="float32")
        self.scores_history.append(scores)
        history = np.array(self.scores_history)
        weights = np.arange(1, len(history) + 1, dtype="float32")
        weights /= weights.sum()
        return np.average(history, axis=0, weights=weights)

    def _update_stable_label(self, predicted_label, confidence):
        if self.current_label is None:
            self.current_label = predicted_label
            self.current_confidence = confidence
            self.pending_label = predicted_label
            self.pending_count = 1
            return self.current_label

        if predicted_label == self.current_label:
            self.current_confidence = confidence
            self.pending_label = self.current_label
            self.pending_count = 0
            return self.current_label

        if predicted_label == self.pending_label:
            self.pending_count += 1
        else:
            self.pending_label = predicted_label
            self.pending_count = 1

        if self.pending_count >= self.stabilization_threshold:
            self.current_label = self.pending_label
            self.current_confidence = confidence
            self.pending_count = 0

        return self.current_label

    def predict_emotion(self, face_image):
        preprocessed = self._preprocess_face(face_image)
        predictions = self.model.predict(preprocessed, verbose=0)[0]
        smooth_predictions = self._smooth_scores(predictions)
        predicted_index = int(np.argmax(smooth_predictions))
        predicted_label = self.emotion_labels[predicted_index]
        confidence = float(smooth_predictions[predicted_index])
        stable_label = self._update_stable_label(predicted_label, confidence)
        stable_index = self.emotion_labels.index(stable_label)
        confidence = float(smooth_predictions[stable_index])
        return stable_label, confidence, smooth_predictions

    def detect_and_predict(self, frame, scale_factor=1.1, min_neighbors=5, min_size=(60, 60)):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size,
        )

        if len(faces) == 0:
            self.missing_face_count += 1
            if self.missing_face_count >= self.max_missing_frames:
                self.scores_history.clear()
                self.pending_label = None
                self.pending_count = 0
                self.current_label = None
                self.current_confidence = 0.0
            return []

        self.missing_face_count = 0
        results = []
        for (x, y, w, h) in faces:
            face = frame[y : y + h, x : x + w]
            try:
                label, confidence, scores = self.predict_emotion(face)
            except Exception:
                continue
            results.append({
                "box": (x, y, w, h),
                "label": label,
                "confidence": confidence,
                "scores": scores,
            })

        return results
