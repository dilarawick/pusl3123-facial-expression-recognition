"""Task 3 entry point: real-time webcam facial expression recognition.

Usage:
    python scripts/realtime_demo.py --config configs/final_model.yaml \
        --checkpoint models/final_model.pth

Opens the webcam, detects faces (OpenCV Haar cascade), preprocesses each
face exactly as in training (48x48 grayscale, [0, 1] tensor), runs the final
CNN, and overlays the predicted expression + confidence on the video feed.
Press 'q' or Esc to quit. This is the application shown live in the video.
"""

# TODO: wiring only - delegate to src.webcam.run_webcam(...).
if __name__ == "__main__":
    raise SystemExit(
        "Not implemented yet: implement src/webcam.py and train the final "
        "model (configs/final_model.yaml) first."
    )
