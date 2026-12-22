# Changelog

## Revised manuscript (unreleased)

The code now matches the revised manuscript. **Results differ from those of the previous version.**

### Changed methods
| Step | Previous version | Now |
|---|---|---|
| Stain deconvolution | Objects below 100 pixels removed by default | No cleaning |
| Red-minus-green, contrast stretch | 0.7% in total | 0.35% in total (0.175% at each end) |
| Red-minus-green, structures | A second, colour-based (G − B) tubule mask was added to the annotated tubules | Annotated structures only |
| Red-minus-green, thresholds | A second Otsu threshold after exclusion | One Otsu threshold per tile, before exclusion |
| Structural exclusion | Inside each tile, before the final cleaning | On the reassembled mask, as the only difference between before and after |
| Results | After exclusion only | Before and after exclusion |
| Overlapping polygons | A hole could erase a polygon drawn earlier | Union of all polygons |
| Slides without a pixel size | Areas calculated as if 1 pixel were 1 µm | Areas left empty, or `--mpp` |
| Interstitium area | Structures outside the cortex, and overlaps, subtracted too | Only glomeruli and tubules within the cortex, counted once |

### Added
- `FibrosisStatistics.py`: the statistical analyses of the manuscript.
- `FibrosisFigures.py`: Figures 3, 4 and 5 of the manuscript.
- `--tubule_offset_px`: the tubule boundary sensitivity analysis.
- `--method both`, `--mpp`, `--workers`, `--output`, `--config`; parameters in `config.yaml`.
- Synthetic example data and tests; every package version pinned.

### Changed use
- `--post_processing` was removed: cleaning is a fixed part of red-minus-green.
- One report has both methods, with new column names. Areas are in mm² instead of µm².
- Masks from annotations are saved in `Fibrosis Masks/structures/`. If you still have a `Masks/` folder from the previous version, remove it: the program stops when it finds both an annotation and a mask.
- Masks are saved without a pyramid.

### Removed
- `src/img/Under_Construction_Warning_Sign.png`: not used. The illustration of the method, `src/img/Figure1.png`, is unchanged.
- `Utils/image_utils.py`, `Utils/mask_reader.py`, `Utils/zarr_helpers.py`: no longer needed.
