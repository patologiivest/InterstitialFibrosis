# InterstitialFibrosis

Code for the manuscript "Image Analysis for Non-Neoplastic Kidney Disease: Utilizing Morphological Segmentation to Improve Quantification of Interstitial Fibrosis" (N. Mola, M. M. Barbosa Silva, S. Leh, H. Weishaupt).

It estimates interstitial fibrosis, as a percentage of the cortex, in Sirius Red-stained whole-slide images (WSI) of kidney biopsies. Two methods are used, **stain deconvolution** and **red-minus-green**, each before and after exclusion of annotated glomeruli and tubules. Two further programs run the statistical analyses of the manuscript and draw its statistical figures.

For research use only. Not a medical device.

![Semi-automated method for interstitial specific segmentation of renal fibrotic tissue](src/img/Figure1.png "Method")

*Illustration of the method: (a) Sirius Red-stained biopsy; (b) annotated cortex, without large blood vessels; (c) region of interest; (d) cortex within the region; (e) annotated glomeruli and tubules; (f) fibrosis after their exclusion. The image was made with an earlier version of the analysis and is shown to explain the steps, not as a result of the current code. Visual design adapted from [Augulis et al. (2024)](https://doi.org/10.1038/s41598-024-55936-3), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

```mermaid
flowchart LR
    S[Slide] --> T[Tiles containing cortex]
    C[Cortex annotation<br>without large vessels] --> T
    T --> D[Stain deconvolution<br>+ Otsu per tile]
    T --> R[Red-minus-green<br>+ Otsu per tile]
    D --> B[Whole-slide mask<br>before exclusion]
    R --> B
    B --> A[Whole-slide mask<br>after exclusion]
    G[Glomerulus and tubule<br>annotations] --> A
    B --> P[Fibrosis, % of cortex]
    A --> P
```

## What is included, and what you must supply

| Included | You must supply |
|---|---|
| Tiling, both fibrosis methods, reassembly of the tiles, structural exclusion, areas from the pixel size of each slide | Slides |
| Rasterising of annotations; inward offset of tubule outlines (sensitivity analysis) | **Annotations of cortex, tubules and glomeruli.** The programs do not segment these structures |
| Statistical analyses of the manuscript, and Figures 3 to 5 | Point counts and grades; optionally creatinine, age and sex |
| A generator of synthetic data and tests | |

**Not available here:**
- **Study data.** Slides, annotations, masks and values per patient cannot be shared, because the ethical approval does not cover external data sharing. The illustration above is the only study image here. The published numbers can therefore not be recalculated from this repository alone.
- **The tubule segmentation model.** In the study, tubule outlines began as predictions of a preliminary in-house model and were then reviewed and corrected manually. Neither the model nor its weights are part of this repository, and the programs do not need it: any reviewed outlines in the format below can be used.
- **The scripts for Figures 1 and 2.** They assemble images of the study slides and cannot run without them.

## Installation

Developed and tested on Linux (x86-64) with Python 3.10 and [conda](https://docs.conda.io). From the repository folder:

```bash
conda env create -f Env/FibrosisReport.yml
conda activate FibrosisReport
python -m unittest tests.test_synthetic     # under a minute, uses synthetic data only
```

`Env/requirements.lock.txt` pins every package. The main ones are HistomicsTK 1.4.0, OpenSlide 4.0.0 (openslide-python 1.4.2), OpenCV 4.10.0, scikit-image 0.24.0, NumPy 1.26.4, SciPy 1.15.3, pandas 2.2.3, tifffile 2024.12.12 and Shapely 2.1.1. Keep these versions if you need identical masks: OpenCV 4.12, for example, fills polygons slightly differently. The inward offset of the tubule sensitivity analysis also depends slightly on GEOS, the geometry library inside Shapely; with these versions it differs from the published analysis by 14 pixels in all 16 slides together, which changes no reported value. Other operating systems have not been tested.

## Try it with synthetic data

```bash
python examples/make_synthetic_data.py SyntheticProject
python FibrosisReport.py --image_path SyntheticProject -d --tubule_offset_px 5
python FibrosisStatistics.py --estimates SyntheticProject/synthetic_estimates.csv --reference SyntheticProject/synthetic_reference.csv --output SyntheticProject/statistics
python FibrosisFigures.py --estimates SyntheticProject/synthetic_estimates.csv --reference SyntheticProject/synthetic_reference.csv --output SyntheticProject/figures --dpi 150
```

The images are random shapes and the tables random numbers. The results have no biological meaning. The two tables are separate from the two images, because the statistics need several biopsies per grade.

## Input

```text
ProjectRoot/
├── Images/                 Biopsy1.svs, Biopsy2.ndpi, ...
└── Annotations/
    ├── Cortex/             Biopsy1.geojson, Biopsy2.geojson, ...
    ├── Tubules/            Biopsy1.geojson, ...
    └── Glomeruli/          Biopsy1.geojson, ...
```

**Slides.** `.svs`, `.ndpi`, `.mrxs`, `.tif` or `.tiff`, readable by [OpenSlide](https://openslide.org). The study used `.svs` and `.ndpi`. Analysis is at native resolution (level 0). File names appear in all output, so use names without patient information.

**Annotations.** One GeoJSON file per slide and structure, with the same name as the slide:
- a FeatureCollection, as exported by [QuPath](https://qupath.github.io) (*File > Export objects as GeoJSON*, with "Export as FeatureCollection"), or a list of features;
- `Polygon` and `MultiPolygon` geometries only, with holes allowed. Class names are ignored: the folder decides the structure;
- coordinates in level-0 pixels, with the origin at the top left corner of the slide as OpenSlide reads it.

| Structure | What to outline |
|---|---|
| Cortex | Cortical tissue only. **Leave out large blood vessels**, as holes or by drawing around them: there is no separate vessel class, and the cortex is the denominator |
| Tubules | All cortical tubules. The result after exclusion depends on where the border is drawn |
| Glomeruli | All glomeruli, healthy and diseased, in one class |

All three files are required. If a biopsy has no glomeruli, supply a file without features: `{"type": "FeatureCollection", "features": []}`.

Instead of an outline you can supply a ready-made mask, `Masks/<Cortex|Tubules|Glomeruli>/<slide name>.tiff`: the size of the slide, values 0 and 255 only, lossless compression. If both an outline and a mask exist, the program stops and asks you to keep one.

## 1. Fibrosis estimates: `FibrosisReport.py`

```bash
# all slides of a project
python FibrosisReport.py --image_path ProjectRoot -d --workers 8

# one slide, one method, with a table and images of every tile
python FibrosisReport.py --image_path ProjectRoot/Images/Biopsy1.svs -f -DISK --method stain_decon --report full

# including the tubule sensitivity analysis of the manuscript
python FibrosisReport.py --image_path ProjectRoot -d --tubule_offset_px 5
```

| Option | Meaning | Default |
|---|---|---|
| `--image_path` | A slide (`-f`), or a project folder or folder of slides (`-d`) | required |
| `-RAM` / `-DISK` | Keep the working array in memory (about 1 byte per slide pixel, up to a few GB), or in a temporary file. `-DISK` also saves images of every tile | `-RAM` |
| `--method` | `stain_decon`, `red_green_filtering` or `both` | `both` |
| `--report` | `full` adds a table with one row per tile | `simple` |
| `--no-mask` | Do not save whole-slide masks | masks are saved |
| `--tubule_offset_px` | Also calculate the result with tubule outlines moved inwards by this many pixels | 0 (off) |
| `--mpp` | Pixel size in µm, for slides without calibration metadata. It replaces the metadata of **all** slides in the run | slide metadata |
| `--workers` | Processes per slide | 1 |
| `--output` | Output folder | the project folder |
| `--config` | Parameter file | `config.yaml` |

A rerun overwrites the results of slides with the same name.

### Method and parameters

The parameters are in `config.yaml`. The defaults are those of the revised manuscript.

| Step | Procedure | Parameter (default) |
|---|---|---|
| Tiles | 1024 × 1024 pixels, extended by 256 pixels on every available side | `tile_size` (1024), `tile_overlap` (256) |
| Tile selection | Tiles with more than about 0.03% cortex | `cortex_rule_threshold` (25; see note) |
| Stain deconvolution | HistomicsTK with the predefined H&E vectors and a null vector; eosin-associated component; one Otsu threshold per tile; no cleaning | `stains` (hematoxylin, eosin, null), `channel` (1, counted from 0) |
| Red-minus-green | R − G in 32-bit floating point; clipped to the 0.175th and 99.825th percentiles of the whole tile; one Otsu threshold per tile; objects with a contour area below 100 pixels removed | `saturated_total_pct` (0.35), `min_object_area` (100) |
| Reassembly | A pixel is positive if it is positive in at least one of the overlapping tiles | |
| Structural exclusion | Pixels in annotated glomeruli or tubules are removed from the reassembled mask. Nothing else differs between before and after | |
| Fibrosis | Positive pixels / cortex pixels × 100. The cortex is the same before and after | |
| Areas | Pixel size read from the metadata of each slide, so scanners can be mixed. Percentages do not use it | |

*Note on the tile rule.* The threshold is compared with the sum of a three-channel 0/255 mask divided by the tile area, times 100. A value of 25 therefore means 25/765 ≈ 0.03% cortex, **not** 25%.

### Output

| File | Content |
|---|---|
| `Fibrosis Reports/FibrosisReport.csv` | One row per slide of the last run |
| `Fibrosis Reports/<slide>.csv`, `<slide>_tiles.csv` | The same for one slide; one row per tile (`--report full`). Tiles overlap and tile masks are not yet merged, so tile values do not add up to the slide value |
| `Fibrosis Masks/<method>/before_exclusion/`, `after_exclusion/` | Whole-slide masks, 0 and 255, lossless TIFF without pyramid |
| `Fibrosis Masks/<method>/after_exclusion_tubule_offset/` | With `--tubule_offset_px` |
| `Fibrosis Masks/structures/` | The rasterised annotations |
| `Fibrosis Tile Cache/<slide>/` | Tile images (`-DISK`) |

Columns of the report (`sd` = stain deconvolution, `rg` = red-minus-green):

| Column | Meaning |
|---|---|
| `sd_before`, `sd_after`, `rg_before`, `rg_after` | **Fibrosis, % of cortex**, before and after exclusion |
| `sd_after_offset`, `rg_after_offset` | After exclusion with the offset tubule outlines |
| `..._px`, `..._area_mm2` | The same as pixels and mm² |
| `cortex_px`, `cortex_area_mm2` | Cortex |
| `structures_px`, `structures_pct_of_cortex` | Glomeruli and tubules within the cortex |
| `tubules_area_mm2`, `glomeruli_area_mm2`, `interstitium_area_mm2` | Areas within the cortex. Interstitium = cortex without glomeruli and tubules |
| `mpp_x_um`, `mpp_y_um`, `mpp_source` | Pixel size and where it came from. If it is missing, areas are left empty |
| `tiles_analysed`, `tubule_outlines`, `glomerulus_outlines` | Counts |

## 2. Statistics: `FibrosisStatistics.py`

```bash
python FibrosisStatistics.py --estimates "ProjectRoot/Fibrosis Reports/FibrosisReport.csv" --reference reference.csv --output Statistics
```

The report must contain both methods. The reference table is a CSV file with one row per biopsy:

| Column | Content | Needed |
|---|---|---|
| `image` | Slide name without extension, as in the report | yes |
| `grade` | `Minimal`, `Mild`, `Moderate` or `Severe`; at least two biopsies of each | yes |
| `points_fibrosis`, `points_cortex` | Points on interstitial matrix, and all points in the cortex (points on large vessels left out) | yes |
| `creatinine_umol_l`, `age`, `sex` | µmol/L, years, `F` or `M` | for the clinical analyses |

| Output table | Analysis | In the manuscript |
|---|---|---|
| `cohort_summary.csv` | Creatinine, grades, cortical area, age | Table 1 |
| `descriptive_statistics.csv` | Mean, SD, median and range, overall and per grade | Results |
| `paired_tests.csv` | Paired t-tests between methods, and before against after | Figure 3a |
| `grade_correlation_anova.csv` | Spearman correlation with grade; one-way ANOVA | Figure 3b |
| `grade_tukey_hsd.csv` | Tukey's HSD between grades | Table S2 |
| `point_counting_agreement.csv` | Spearman correlation, regression line, Bland-Altman analysis (sample SD), mean absolute and root mean squared error | Figure 4 |
| `clinical_correlations.csv` | Spearman correlation with creatinine (all) and eGFR (adults: primary; all patients: sensitivity) | Figure 5, Table S5 |
| `exploratory_exclusion_effects.csv` | Paired bootstrap of the change produced by exclusion | Table S3 |
| `sensitivity_tubule_offset.csv`, `sensitivity_tubule_offset_tukey_hsd.csv` | Unmodified against offset tubule outlines. Needs a report made with `--tubule_offset_px` | Table S4 |

eGFR is calculated with the 2021 CKD-EPI creatinine equation. Tests are two-sided, and only Tukey's test corrects for multiple comparisons. The bootstrap, the tubule offset and the eGFR analysis that includes minors are **exploratory or sensitivity analyses**, not primary results.

## 3. Figures: `FibrosisFigures.py`

```bash
python FibrosisFigures.py --estimates "ProjectRoot/Fibrosis Reports/FibrosisReport.csv" --reference reference.csv --output Figures
```

The input tables are the same as for the statistics. Each figure is saved as PNG, PDF and SVG. `--dpi` sets the resolution of the PNG files; the default is that of the manuscript, which gives large files (up to 12,553 × 11,998 pixels).

| File | Content |
|---|---|
| `Figure3` | Fibrosis per biopsy, and by pathology grade. Biopsies are numbered by grade and, within each grade, by point counting |
| `Figure4` | Correlation and Bland-Altman agreement with point counting |
| `Figure5` | Fibrosis against creatinine (all patients) and eGFR (adults). Needs the clinical columns |
| `Figure5_sensitivity_all_patients` | The same with eGFR of all patients, if there are minors |

The layout is that of the manuscript, for 16 biopsies. Other numbers of biopsies work, but titles, legends and brackets may need adjusting. The figures show values per patient: treat them as study data.

## Limitations

- The methods were evaluated on 16 biopsies from one centre and two scanners.
- The Sirius Red component is approximated by the predefined eosin vector; no Sirius Red vector was estimated.
- Settings in pixels, such as the tile size and the 100-pixel minimum object, have slightly different physical sizes on different scanners.
- Otsu's method always splits a tile in two, so tiles with little or no collagen can contain false positive pixels.

## Repository structure

```text
├── FibrosisReport.py         fibrosis estimates and masks
├── FibrosisStatistics.py     statistical analyses
├── FibrosisFigures.py        Figures 3 to 5
├── config.yaml               parameters
├── Utils/                    methods, annotations, tiles, calibration, masks, statistics, figures
├── examples/                 generator of synthetic data
├── tests/                    tests on synthetic data
├── Env/                      conda environment and pinned packages
├── src/img/                  illustration of the method
├── CHANGELOG.md
└── LICENSE
```

## Citation and attribution

If you use this code, please cite the manuscript named above. The reference will be completed on publication.

The implementation builds on:
- stain deconvolution in [HistomicsTK](https://github.com/DigitalSlideArchive/HistomicsTK): Gutman et al., *Cancer Research* 2017, [doi:10.1158/0008-5472.CAN-17-0629](https://doi.org/10.1158/0008-5472.CAN-17-0629);
- the red-minus-green approach: based on Courtoy et al., *Biomolecules* 2020, [doi:10.3390/biom10111585](https://doi.org/10.3390/biom10111585), with a contrast stretch similar to Enhance Contrast in ImageJ;
- the 2021 CKD-EPI equation: Inker et al., *New England Journal of Medicine* 2021, [doi:10.1056/NEJMoa2102953](https://doi.org/10.1056/NEJMoa2102953).

The visual design of the illustration is adapted from Augulis et al., *Scientific Reports* 2024, [doi:10.1038/s41598-024-55936-3](https://doi.org/10.1038/s41598-024-55936-3), CC BY 4.0.

The packages used have their own licences and are not distributed here.

# License

Shield: [![CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](http://creativecommons.org/licenses/by-nc-sa/4.0/)

This work is licensed under a [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](http://creativecommons.org/licenses/by-nc-sa/4.0/).

[![CC BY-NC-SA 4.0](https://licensebuttons.net/l/by-nc-sa/4.0/88x31.png)](http://creativecommons.org/licenses/by-nc-sa/4.0/)
