# Heartbeat Orchestra (iTunes version, v8)

This version focuses on clean, high-aesthetic poster-style output with refined backgrounds:

- Song title rendered as a small cursive/italic label on the top-left of the ECG artwork.
- Default background: clean white.
- Five background modes (all procedurally generated, no external images):
  1. `clean` – pure white.
  2. `dreamy` – soft pastel gradient.
  3. `sky` – pale blue sky with more visible translucent stars and snow-like white dots.
  4. `hearts` – large overlapping pastel hearts (pink / blue / purple) on a very light tinted background.
  5. `cosmos` – deep blue background with golden starfield only (no polygon nebula bands).
- Line thickness default is 1.5, adjustable in the range 0.5–3.0.
- Heartbeat frequency scale slider: 0.01–2.0.
- Tempo influence slider: 0.01–3.0.
- Color themes use low-saturation pastel palettes for an elegant look.

To run locally:

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
