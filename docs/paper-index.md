# Paper and code index

Paths under `pipeline/outputs/` retain the original stage names. Each listed Python filename can be passed to `python -B` with the indicated arguments. Stage order and external requirements are in [workflow.md](workflow.md) and [inputs.md](inputs.md).

| Paper topic | Location | Program or entry point |
| --- | --- | --- |
| Input products and cartography | Main text §2.2, Table 1, Figure 1b | `gee/FD_V46_ONE_ENTRY_ALL_REMAINING_GEE.js` and the display mapping in the workflow. Figure 1 GIS layout is described by the paper and the present documentation. |
| Grid, RZSM and two anchors | Main text §3.1, Figures 2–3 | V40 `V40_FULL_BASIN_ERA_EXPORT.js`; V42 `code/receive_and_qc_v42.py`, `V42_MERGE_AND_QC_2016.py --part1 <file> --part2 <file>`, `V42_RUN_FULL_BASIN.py` and the detector in `references/`. Figure 2 is a conceptual diagram. |
| Reserved pilot cells | Main text §3.1 | `pipeline/reserved/select_reserved_cells.py --all-sites <csv> --previous-development <csv> --output-dir <dir>`. |
| QC, overlap, temperature baselines and physical dates | Main text §3.2, Supplementary Method S3, Table S7, Figure 4 | V441/V46 exporter; V47 `code/receive_v47.py`, then `code/audit_v47.py` and `code/phase1_v47.py` when data gates are satisfied. A1 native byte inspector `evidence/FD_V15_NATIVE_HDF_QC_REPRO.py --hdf <file> --lon <value> --lat <value>`. The locked A1 bridge sample and historical-to-direct QC audit are documented in the supplement. |
| E1/E3 and spatial inference | Main text §§3.2–3.4 and §§4.2–4.3, Tables S1, S3–S4, Figures 5–7 and 9 | V48 `code/baseline_fix_v48.py`, `effects_v48.py`, `statistics_v48.py`, `spatial_v48.py`; use A4 for cross-platform common dates. |
| C0 and E2 | Main text §§3.3–3.4 and §4.4, Figures 8–9 | V42 `code/plan_modis_from_actual_events_v42.py`; V49 `code/design_v49.py`, `e2_v49.py`, `statistics_v49.py`. |
| Window/reference sensitivities | Supplementary Tables S7–S9 and the relevant panels of S1–S4 | A2 PRE-stage reconstruction and bootstrap, A3 MIN3 common records, A4 common dates across platforms, and A5 common three-stage statistics. |
| GAMM | Main text §§3.5 and 4.5, Figure 10 | V410 `code/features_v410.py`, `code/gamm_v410.py`, `code/development_v410.py`. |
| Track A/B performance, temporal transfer | Main text §§3.6 and 4.6, Supplementary Method S2, Table S6, Figure 11 | V411 `code/features_v411.py`, `code/optimize_v411.py --endpoint E1` (also E2/E3), `code/collect_v411.py`, `code/postprocess_v411.py`. A6 `code/run_a6.py` audits existing models. |
| Capacity-matched information decomposition | Main text §§3.6 and 4.6, Table S6 Panel B, Figure 12 | V412 `code/prepare_v412.py`, `code/models_v412.py --target E1` (also E2/E3 and the two response components), `code/interpret_v412.py E1` and `code/collect_v412.py`. |
| Event-year sensitivity | Supplementary Method S2 and Table S6 Panel K | A6-YEAR `code/run_all.py` invokes `fit.py`, `separation.py`, `evaluate.py` and `verify.py`. |

The `figures/` directory holds archived renderers for Figures 3–12. The final manuscript layout and editorial adjustments may require the author's figure-production environment. Figures 1–2, locked QC evidence and the publication layout are represented by method descriptions rather than complete executable reconstruction. No manuscript tables, records, figure binaries or input archives are packaged.

