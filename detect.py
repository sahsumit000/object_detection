"""Real-time object detection with YOLO and OpenCV."""
import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    p = argparse.ArgumentParser(description="Real-time object detection")
    p.add_argument("--source", default="0", help="webcam number, video, image or stream URL")
    p.add_argument("--model", default="yolo26n.pt", help="YOLO model file")
    p.add_argument("--conf", type=float, default=0.4, help="minimum confidence (0-1)")
    p.add_argument("--save", action="store_true", help="save the annotated result")
    return p.parse_args()


def draw_text(frame, lines):
    for i, text in enumerate(lines):
        pos = (10, 30 + i * 28)
        cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


def video_fps(source):
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if 0 < fps <= 120 else 20


def main():
    args = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    is_image = Path(args.source).suffix.lower() in IMAGE_TYPES
    model = YOLO(str(HERE / args.model))  # downloads on first run
    fps_out = video_fps(source) if args.save and isinstance(source, str) and not is_image else 20
    writer = None
    previous = time.time()

    print("Press Q to quit, S to take a screenshot.")
    try:
        for result in model.predict(source=source, conf=args.conf, stream=True, verbose=False):
            frame = result.plot()
            now = time.time()
            fps = 1 / max(now - previous, 1e-6)
            previous = now

            counts = Counter(result.names[int(c)] for c in result.boxes.cls)
            lines = [] if is_image else [f"FPS: {fps:.1f}"]
            lines += [f"{name}: {n}" for name, n in counts.most_common()]
            draw_text(frame, lines)

            if args.save:
                if is_image:
                    cv2.imwrite(str(HERE / "output.jpg"), frame)
                else:
                    if writer is None:
                        h, w = frame.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(HERE / "output.mp4"), fourcc, fps_out, (w, h))
                    writer.write(frame)

            cv2.imshow("Object Detection", frame)
            key = cv2.waitKey(0 if is_image else 1) & 0xFF
            if key == ord("s"):
                path = HERE / f"screenshot_{int(now)}.jpg"
                cv2.imwrite(str(path), frame)
                print(f"Saved {path.name}")
            if key == ord("q"):
                break
    finally:
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
