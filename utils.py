import cv2
import time
from collections import Counter

class FPSCounter:
    def __init__(self):
        self.start_time = time.time()
        self.frame_count = 0
        self._fps = 0.0

    def tick(self):
        self.frame_count += 1
        elapsed = time.time() - self.start_time
        if elapsed >= 1.0:
            self._fps = self.frame_count / elapsed
            self.start_time = time.time()
            self.frame_count = 0

    def fps(self):
        return self._fps


def draw_results(
    frame,
    results,
    fps_value,
    emotion_history=None,
    smoothing_window=5,
    stabilization_threshold=5,
):
    height, width = frame.shape[:2]
    title_bar_height = 95
    cv2.rectangle(frame, (0, 0), (width, title_bar_height), (20, 20, 20), -1)
    cv2.putText(frame, "Real-Time Emotion Detection", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"Smoothing: {smoothing_window} | Stabilization: {stabilization_threshold}", (12, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (190, 190, 190), 1)
    cv2.putText(frame, "Press Q / ESC to quit", (12, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (190, 190, 190), 1)

    if not results:
        cv2.putText(frame, "No face detected", (12, title_bar_height + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 192, 255), 2)

    highest_confidence = 0.0
    main_label = "Detecting..."
    for result in results:
        x, y, w, h = result["box"]
        label = result["label"]
        confidence = result["confidence"]
        if confidence > highest_confidence or main_label == "Detecting...":
            highest_confidence = confidence
            main_label = label

        text = label
        color = (0, 255, 0)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if emotion_history:
        counts = Counter(emotion_history)
        sorted_labels = sorted(counts.items(), key=lambda item: item[1], reverse=True)
        bar_width = 180
        bar_height = 18
        start_x = width - bar_width - 16
        start_y = title_bar_height + 20
        cv2.putText(frame, "Emotion trend", (start_x, start_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        total = sum(counts.values())
        for index, (label, count) in enumerate(sorted_labels[:4]):
            y_offset = start_y + index * (bar_height + 12)
            bar_end = int(bar_width * (count / total)) if total else 0
            cv2.rectangle(frame, (start_x, y_offset), (start_x + bar_width, y_offset + bar_height), (50, 50, 50), -1)
            cv2.rectangle(frame, (start_x, y_offset), (start_x + bar_end, y_offset + bar_height), (0, 180, 255), -1)
            cv2.putText(frame, f"{label} {count}/{total}", (start_x + 4, y_offset + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.putText(frame, f"Current: {main_label}", (12, height - 44), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (50, 255, 50), 2)
    cv2.putText(frame, f"FPS: {fps_value:.1f}", (12, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    return frame
