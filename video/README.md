# Video demonstration (Deliverable 3 — MP4, 4–5 minutes)

Record the MP4 locally into this folder (video files are git-ignored — they
are large) and upload it via DLE. Keep the total runtime to **4–5 minutes**
with **all group members participating**.

## Required content (from the brief)

1. **Working demonstration (live, real person):** run
   `python scripts/realtime_demo.py --config configs/final_model.yaml --checkpoint models/final_model.pth`
   on a webcam and perform several expressions (e.g. Happy, Sad, Angry,
   Surprise, Neutral). Show the face-detection box, predicted label and
   confidence updating in real time. Discuss correct and incorrect
   predictions on camera.
2. **Implementation explanation:** show/explain the system components —
   CNN architecture (`src/model.py`, `configs/final_model.yaml`), training
   pipeline (`data/raw/` → preprocessing → `src/train.py`), and webcam
   integration (`src/webcam.py`: Haar cascade → 48×48 grayscale crop →
   tensor → inference → overlay).
3. **Experimental results:** baseline accuracy/precision/recall, the ablation
   comparison table (what helped, what did not), and why the final model was
   selected. Numbers must match the report and `results/metrics/`.

## Suggested timing (total ≈ 4:30)

| Time | Segment |
|------|---------|
| 0:00–0:40 | Introduction: task, FER2013, 7 classes, today's plan |
| 0:40–1:40 | Implementation: data pipeline, CNN architecture, training |
| 1:40–2:50 | Results: baseline vs ablation experiments, final-model justification |
| 2:50–4:20 | Live webcam demonstration with a real person + commentary |
| 4:20–4:50 | Limitations, conclusion, closing |

## Pre-recording checklist

- [ ] Final checkpoint `models/final_model.pth` loads with `configs/final_model.yaml`
- [ ] Demo runs from a clean state (no reliance on notebook state)
- [ ] Lighting/framing tested; expressions rehearsed, incl. likely confusions (e.g. Fear vs Surprise)
- [ ] Slides/figures match `results/` outputs exactly
- [ ] Every group member appears and speaks
- [ ] State on camera: predictions classify the *visible* expression, not a definitive emotional state
