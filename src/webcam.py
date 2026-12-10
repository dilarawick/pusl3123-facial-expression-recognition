"""Real-time webcam inference (Task 3).

Responsibilities (TODO - implement with OpenCV + the final trained CNN):
  1. Open the webcam (cv2.VideoCapture), detect faces per frame with the
     Haar cascade bundled with OpenCV
     (cv2.data.haarcascades + 'haarcascade_frontalface_default.xml') -
     no cascade file needs to be shipped in the repo.
  2. For each detected face: crop, convert to grayscale, resize to 48x48,
     scale to [0, 1] tensor (N, 1, 48, 48) - IDENTICAL preprocessing and
     CLASSES mapping (src/data.py) as training.
  3. Run the final checkpoint (models/final_model.pth, architecture from
     configs/final_model.yaml), take softmax confidence, and draw the
     bounding box + "Label: 87%" overlay on the video feed.
  4. Graceful exit on 'q'/Esc; handle "no face detected" frames.

Note: predictions classify the visible expression; they are not a definitive
assessment of a person's emotional state (state this in the report/video).
"""

# TODO: load_face_detector(), preprocess_face(...), run_webcam(...) belong here.
