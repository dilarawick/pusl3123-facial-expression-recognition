# Report (Deliverable 1 — PDF)

- **Final artefact:** compiled PDF placed in this folder and uploaded to DLE.
  Suggested file name: follow any DLE naming instruction; otherwise
  `PUSL3123_Assessment2_Report.pdf`. (No group/student identifiers are
  pre-filled in this skeleton — fill in your own.)
- **Source:** `main.tex` + `references.bib` (LaTeX skeleton whose sections
  follow the brief). If your group writes in Word instead, keep the same
  section structure and export the PDF into this folder; delete/ignore the
  `.tex` files in the submission ZIP.
- **Length:** 3,000 words **excluding** references, appendices and the
  Individual Contributions section. The skeleton's `% WORD BUDGET:` comments
  allocate the 3,000 words; check the final count after removing those
  excluded sections (LaTeX: `texcount main.tex`, or count in Word).
- **Required content:** dataset preparation (description, preprocessing,
  partitions, class distribution) · baseline CNN (architecture, training
  config, metrics, curves, confusion matrix, error discussion) · ablation
  study (≥4 controlled variations, comparison table/graphs, justification of
  the final model) · real-time application (webcam, face detection,
  preprocessing, inference) · discussion/conclusion (limitations,
  improvements) · Individual Contributions · Generative AI Declaration.
- **Figures:** copy the final figures from `results/figures/` into
  `report/figures/` and reference them from the text. Numbers in the report
  must match `results/metrics/` and the video.
- **Appendices (excluded from word count):** signed Generative AI Declaration
  form (form on DLE / Programme Page — scan and append the PDF) and any
  reproducibility/hyperparameter tables.
- Build: `pdflatex main && bibtex main && pdflatex main && pdflatex main`
  (or Overleaf). LaTeX build artefacts are git-ignored; the PDF is tracked.
