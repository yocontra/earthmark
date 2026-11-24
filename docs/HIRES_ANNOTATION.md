# Hi-res polygon annotation protocol

- Draw the **filled outer footprint** of the built structure, not a wall
  centreline or annulus. Include the interior of enclosures and compounds.
- Minimum area 5 m²; minimum target dimension 10 m. Split adjacent compounds
  only when a wall or gap separates them (Cane Spring A/B).
- Work at 1:200–1:500 in QGIS over the 0.5 m DFM/hillshade; record the scale.
- Two independent annotators per sample polygon and 10% of training polygons.
  Adjudicate disagreements. Acceptance: sample boundary p95 ≤2 m and IoU ≥0.80.
- Cane Spring B must have ≥3 ortho control points and recorded residuals. If the
  ortho cannot resolve it, mark `confidence=low` and require operator sign-off;
  never silently promote it.
- Sensitive sites: `sensitive=true`; coordinates stay in `data_hires/` and are
  never committed or published.
- Freeze with `earthmark hires label-freeze`; the hash is checked by every
  evaluator. A changed polygon invalidates the run.
