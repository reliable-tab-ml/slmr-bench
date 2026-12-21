# Submitted-paper contract

The final version of the paper is the root of trust. Its SHA-256, byte size,
and page count are stored in `manifest.json`; the PDF itself is not
distributed with the release.

Routine verification uses this machine-readable contract:

- `assets.json` inventories the 11 tables and four figures that the paper
  prints, the seven result tables and three figures that the release
  generates and the paper does not print, and the separate headline audit
  record.
- `claims.json` inventories quantitative, structural, inferential, conclusion,
  and claim-boundary statements.
- `conceptual_figures/` contains the two public TikZ sources that are not
  generated from result tables.

The five data-driven figures and 18 tables are regenerated from released
result tables; the tables added in the camera-ready paper use the reference
values in `reference/camera_ready_tables/`. The conceptual sources are verified exactly by hash.
Full verification additionally recomputes every submitted result from raw
inputs and joins it to the reference by `result_id`.
