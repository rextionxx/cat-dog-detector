"""
Cat & Dog Detector - Flask App
Final Project: Deploying my YOLOv8 object detection model with Flask + Docker.

How it works:
1. The user uploads an image through the web form.
2. The YOLOv8 model (best.pt) runs detection on the image.
3. The app draws the bounding boxes and shows the result + a list of detections.
"""

import base64
import io

import cv2
from flask import Flask, render_template, request
from PIL import Image
from ultralytics import YOLO

import torch
torch.set_num_threads(1)  # keeps memory/CPU use low on small free-tier servers

app = Flask(__name__)

# Load my trained model once when the app starts (not on every request,
# because loading the model is slow and we only need to do it one time).
model = YOLO("best.pt")


def image_to_base64(bgr_array):
    """Convert an OpenCV (BGR) image array to a base64 string so we can
    show it directly inside the HTML page without saving files to disk."""
    rgb = cv2.cvtColor(bgr_array, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@app.route("/", methods=["GET", "POST"])
def index():
    result_image = None
    detections = []
    error = None

    if request.method == "POST":
        file = request.files.get("image")

        if file is None or file.filename == "":
            error = "Please choose an image first."
        else:
            try:
                # Open the uploaded image and make sure it's RGB
                img = Image.open(file.stream).convert("RGB")

                # Shrink very large photos before detection. Phone photos can
                # be 4000+ pixels wide, which uses a lot of memory - the model
                # only needs ~640px anyway, so this saves RAM without hurting
                # accuracy (important on free hosting with limited memory).
                img.thumbnail((1024, 1024))

                # Run the model (conf=0.4 means only show predictions the
                # model is at least 40% confident about; imgsz=416 matches
                # the size the model was trained at and uses less memory)
                results = model.predict(img, conf=0.4, imgsz=416, verbose=False)
                r = results[0]

                # r.plot() returns the image with boxes drawn on it (BGR)
                result_image = image_to_base64(r.plot())

                # Build a simple list of what was found
                for box in r.boxes:
                    class_name = model.names[int(box.cls)]
                    confidence = float(box.conf) * 100
                    detections.append(f"{class_name} — {confidence:.1f}% confident")

                if not detections:
                    detections.append("No cat or dog detected in this image.")

            except Exception:
                error = "That file could not be read as an image. Please try a JPG or PNG."

    return render_template(
        "index.html",
        result_image=result_image,
        detections=detections,
        error=error,
    )


if __name__ == "__main__":
    # Hosting platforms tell us which port to use via the PORT environment
    # variable (Render does this). If it's not set, default to 7860.
    import os
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port)
