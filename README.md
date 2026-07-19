# 🐱🐶 Cat & Dog Detector

A web app that detects cats and dogs in photos using a **YOLOv8 object detection model** I trained on my own dataset of 353 labeled images (annotated in Roboflow). The app is built with **Flask**, containerized with **Docker**, and deployed on **Hugging Face Spaces**.

> 🔗 **Live demo:** https://cat-dog-detector-eot9.onrender.com

## 📸 Preview

![App preview](preview.png)
<!-- Take a screenshot of your running app, name it preview.png, and put it in this folder -->

## 🧠 What the model does

- Takes any photo the user uploads (JPG or PNG)
- Detects every cat and dog in the image
- Draws a bounding box around each one with its class name
- Shows a confidence score (how sure the model is) for each detection

The model is a fine-tuned **YOLOv8s** trained for 40 epochs on my Roboflow dataset (353 unique labeled images, expanded to **1,236 training images** using three augmentation techniques applied in code: horizontal flip, brightness change, and Gaussian noise). I compared it against a smaller YOLOv8n baseline and kept the model with the better validation scores (precision, recall, mAP50, mAP50-95).

## 🚀 Run it locally with Docker

You need [Docker](https://www.docker.com/products/docker-desktop/) installed. Then:

```bash
# 1. Clone this repository
git clone https://github.com/YOUR-USERNAME/cat-dog-detector.git
cd cat-dog-detector

# 2. Build the Docker image
docker build -t cat-dog-detector .

# 3. Run the container
docker run -p 7860:7860 cat-dog-detector
```

Then open **http://localhost:7860** in your browser.

## 🖱️ How to use the interface

1. Click **Choose File** and pick a photo that contains a cat and/or a dog
2. Click **Detect**
3. The app shows your photo with boxes drawn around each detected animal, plus a list like `dog — 91.3% confident`

## 📁 Project structure

```
├── app.py              # Flask app: loads the model and handles uploads
├── templates/
│   └── index.html      # The web interface (HTML + CSS)
├── best.pt             # My trained YOLOv8 model weights
├── requirements.txt    # Python dependencies
└── Dockerfile          # Container instructions
```

## ⚠️ Known issues & limitations

- The model was trained on only ~353 images, so it can miss animals in unusual poses, dark lighting, or heavy blur
- It only knows two classes (cat, dog) — any other animal is either ignored or occasionally misdetected as one of the two
- Inference runs on CPU on the free hosting tier, so a detection takes a few seconds
- Very large images take longer to process; there is no file size limit on uploads yet
