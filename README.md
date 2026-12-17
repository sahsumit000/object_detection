# Real-Time Object Detection

Detects 80 everyday object types (person, car, phone, chair and more) using YOLO26 and OpenCV.

## Setup
You need Python 3.9 or newer. Open a terminal in this folder:

    python -m venv venv
    venv\Scripts\activate          # Windows
    source venv/bin/activate       # macOS / Linux
    pip install -r requirements.txt

## Run

    python detect.py                          # webcam
    python detect.py --source 1               # second camera
    python detect.py --source video.mp4       # video file
    python detect.py --source photo.jpg       # image
    python detect.py --save                   # save output.mp4 / output.jpg
    python detect.py --conf 0.6               # fewer, more certain detections
    python detect.py --model yolo26s.pt       # more accurate, slower

Click the video window, then press Q to quit or S for a screenshot.
For an image, any key closes the window.

The first run needs internet to download the model into this folder.

## Troubleshooting
- Camera does not open: close other apps using it, check camera permission, or try `--source 1`.
- Low FPS: use the default `yolo26n.pt` model, or a computer with an NVIDIA GPU.
# object_detection
