const camera = document.getElementById("camera");
const startButton = document.getElementById("startButton");
const emotionLabel = document.getElementById("emotionLabel");
const confidenceLabel = document.getElementById("confidenceLabel");
const faceCountLabel = document.getElementById("faceCount");
const responseTimeLabel = document.getElementById("responseTime");
const serverLink = document.getElementById("serverLink");
const qrCode = document.getElementById("qrCode");
const captureCanvas = document.getElementById("capture");
const captureContext = captureCanvas.getContext("2d");
const modeLabel = document.getElementById("modeLabel");
const emotionModeBtn = document.getElementById("emotionModeBtn");
const qrScanModeBtn = document.getElementById("qrScanModeBtn");
const qrResult = document.getElementById("qrResult");
const qrResultText = document.getElementById("qrResultText");
const copyQrBtn = document.getElementById("copyQrBtn");
const overlay = document.getElementById("overlay");

const serverUrl = document.body.dataset.serverUrl || window.location.href;
serverLink.href = serverUrl;
serverLink.textContent = serverUrl;
qrCode.src = "/qr-code?ts=" + Date.now();

let streamActive = false;
let captureInterval = null;
let lastRequest = 0;
let currentMode = "emotion"; // "emotion" or "qr"
let scannedQrData = null;

// Mode switching
emotionModeBtn.addEventListener("click", () => {
  currentMode = "emotion";
  emotionModeBtn.classList.add("active");
  qrScanModeBtn.classList.remove("active");
  modeLabel.textContent = "Live webcam feed - Emotion Detection";
  qrResult.style.display = "none";
  overlay.style.display = "block";
  updateStatus("Waiting...", "Capturing video", 0, 0);
});

qrScanModeBtn.addEventListener("click", () => {
  currentMode = "qr";
  qrScanModeBtn.classList.add("active");
  emotionModeBtn.classList.remove("active");
  modeLabel.textContent = "QR Code Scanner";
  qrResult.style.display = "none";
  overlay.style.display = "none";
  emotionLabel.textContent = "Scanning...";
  confidenceLabel.textContent = "Point camera at QR code";
});

function updateStatus(label, confidence, faces, timeMs) {
  emotionLabel.textContent = label;
  confidenceLabel.textContent = confidence;
  faceCountLabel.textContent = faces;
  responseTimeLabel.textContent = timeMs ? `${timeMs.toFixed(0)} ms` : "—";
}

function showError(message) {
  emotionLabel.textContent = "Error";
  confidenceLabel.textContent = message;
  faceCountLabel.textContent = 0;
  responseTimeLabel.textContent = "—";
}

function detectQRCode() {
  if (!streamActive || camera.readyState !== 4 || currentMode !== "qr") {
    return;
  }

  const width = 320;
  const height = Math.round((camera.videoHeight / camera.videoWidth) * width);
  captureCanvas.width = width;
  captureCanvas.height = height;
  captureContext.drawImage(camera, 0, 0, width, height);

  const imageData = captureContext.getImageData(0, 0, width, height);
  const code = jsQR(imageData.data, width, height);

  if (code) {
    emotionLabel.textContent = "✓ QR Found!";
    confidenceLabel.textContent = "Processing...";
    scannedQrData = code.data;
    showQRResult(code.data);
  } else {
    emotionLabel.textContent = "Scanning...";
    confidenceLabel.textContent = "Point camera at QR code";
  }
}

function showQRResult(data) {
  qrResultText.textContent = data;
  qrResult.style.display = "block";
  
  copyQrBtn.onclick = () => {
    navigator.clipboard.writeText(data).then(() => {
      copyQrBtn.textContent = "Copied!";
      setTimeout(() => {
        copyQrBtn.textContent = "Copy Link";
      }, 2000);
    });
  };
}

function captureAndSend() {
  if (!streamActive || camera.readyState !== 4) {
    return;
  }

  if (currentMode === "qr") {
    detectQRCode();
    return;
  }

  // Emotion detection mode
  const width = 320;
  const height = Math.round((camera.videoHeight / camera.videoWidth) * width);
  captureCanvas.width = width;
  captureCanvas.height = height;
  captureContext.drawImage(camera, 0, 0, width, height);

  captureCanvas.toBlob((blob) => {
    if (!blob) {
      return;
    }

    const now = performance.now();
    const formData = new FormData();
    formData.append("image", blob, "frame.jpg");

    fetch("/api/emotion", {
      method: "POST",
      body: formData,
    })
      .then((response) => response.json())
      .then((data) => {
        if (!data.success) {
          showError(data.message || "No face detected");
          return;
        }

        const faceCount = data.faceCount || 0;
        const bestPrediction = data.predictions[0] || { label: "No face", confidence: 0 };
        updateStatus(
          bestPrediction.label,
          faceCount > 0 ? `${bestPrediction.confidence}%` : "No face detected",
          faceCount,
          performance.now() - now
        );
      })
      .catch((err) => {
        showError("Camera or server unavailable");
        console.error(err);
      });
  }, "image/jpeg", 0.7);
}

function startCamera() {
  if (streamActive) {
    return;
  }

  navigator.mediaDevices
    .getUserMedia({ video: { facingMode: "user" }, audio: false })
    .then((stream) => {
      camera.srcObject = stream;
      camera.onloadedmetadata = () => {
        camera.play();
        streamActive = true;
        startButton.textContent = "Camera live";
        captureInterval = window.setInterval(captureAndSend, currentMode === "qr" ? 200 : 350);
        updateStatus("Waiting...", "Capturing video", 0, 0);
      };
    })
    .catch((err) => {
      showError("Allow camera access");
      console.error(err);
    });
}

startButton.addEventListener("click", startCamera);

if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
  startCamera();
} else {
  showError("Browser does not support camera access.");
}
