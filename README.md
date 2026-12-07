# Body-length-normalized nearest-neighbor distance of broilers under cold, thermoneutral and heat treatments: code and data

Code and data for the article *"Body-Length-Normalized Nearest-Neighbor Distance for Camera-Based Assessment of Broiler Spatial Responses to Thermal Exposure"* (submitted to *Animals*, MDPI).

**Repository authors:** Igor Cristian Hübner and Allan Lincoln Rodrigues Siriani.

**Archived version (concept DOI, always resolves to the latest version):** [doi:10.5281/zenodo.24518993](https://doi.org/10.5281/zenodo.24518993)

## What is here

| Path | Content |
|---|---|
| `dados/medicao_v0/` | Per-bird detections of the segmentation model v1, one frame every 15 s, for the seven recording days. Each row gives position, projected area and ellipse axes in cm on the litter plane. The files are before the CAM2 recalibration and are the input of `corrige_cam2.py` |
| `dados/calibracao_v1.json`, `cantos_cam2_por_lote.json`, `distorcao.json` | Camera homographies, CAM2 litter corners per period (CAM2 was reframed between and within batches) and lens-distortion coefficients |
| `dados/fundos_equip/`, `dados/equipamentos_por_data.csv` | Median background frame per date and camera, and the feeder and drinker positions measured on them (px and cm) |
| `dados/registrador/` | Air temperature and relative humidity from the data logger of each compartment (Elitech RCW-800W V2, 0.20 m above the floor, 5-min interval). Only the seven recording days are included, from 07:00 to 18:00 |
| `dados/Table_S4_weekly_weights.csv`, `pesagens_peso_medio_por_ave.csv` | Weekly group weights (mean per bird) |
| `dados/quadros_figura3/` | The three video frames shown in Figure 4 and how they were selected |
| `analise/`, `figuras/` | Analysis and figure scripts |
| `analise/auditoria_segmentacao.py`, `auditoria_v1.csv` | Re-scoring of model v1 on the 48 manually corrected test frames of the companion study, by treatment and clustering (supplementary check, not reported in the article); the frames and masks belong to that study and are not redistributed here |
| `analise/revisao_irenilza.py`, `analise/tabela_s3_horaria.py` | Analyses added after the co-author review (v1.8): random placement per compartment-date with the body length of that date and the feeder and drinker areas excluded; area-normalized drinker and feeder indices with randomisation tests; Table 2 with temperature range, specific enthalpy and the Ross recommended temperature; Table S3 (hourly logger temperature and RH during each session) |
| `figuras/fig2_revisao.py`, `figuras/fig_correcao_camera.py` | Figure 3 with panel (c), batch means; Figure 5, effect of camera geometry (input from `analise/valida_distorcao.py`) |
| `validacao_manual/` | Manual validation of the distances (Section 2.6 and 4.4): 84 frames drawn by `analise/amostra_anotacao.py` (two retained and two excluded per compartment-date, seed 2029), blind file names (`imagens.zip`), pre-annotation by model v1 (`preanotacao_coco.zip`, made by `preanotar_validacao.py` on the original videos), the expert-corrected annotations exported from CVAT (`revisado_cvat.json`), the key linking blind names to compartment, date and retention status (`chave_validacao.csv`), and the comparison with the automatic measurement (`compara_manual.py`, output `resultado_validacao.txt` and `por_quadro.csv`) |
| `analise/revisao_r1.py`, `analise/tabela_s3_itu.py`, `analise/checagens_r11.py` | Analyses added in response to the reviewers (v1.8): drinker-zone radius sensitivity (Table S7), correction of the 10-bird-rule bias from the manual check, common and weight-based reference lengths, parallax (Text S3), maximum change of NND_BL with lens correction, and the hourly broiler temperature–humidity index in Table S3; rows of Tables S5a and S5b in `analise/revisao_r1_S5.csv` |
| `analise/chickenverse_transfer.py`, `chickenverse_transfer.json` | Model v1 applied without retraining to the test set of the open ChickenVerse dataset (commercial broiler house; doi:10.5281/zenodo.20672799, CC BY-NC-SA 4.0, not redistributed here); needs a GPU, the ChickenVerse test split and the model weights, so it is not part of `run_all.sh` |
| `figuras/fig_nnd_bl.py`, `dados/quadros_figura_nnd/` | Figure 2 (illustration of NND_BL) and the three source frames |
| `suplemento/` | Supplementary materials of the article: Figure S1, Tables S1–S7 and Texts S1–S4 |
| `model_v1_yolo26m_seg.pt` (Zenodo only) | Weights of the YOLO26m instance-segmentation model v1 used to produce the per-bird detections (Ultralytics 8.4.51; image size 1024; confidence 0.25) |

**Videos.** Eight of the recordings, with manual annotations and tracking outputs, are openly available in the dataset of the companion study: Hübner, Siriani and Moura, *Overhead videos, manual annotations and per-instance tracking outputs of small broiler groups*, Zenodo, [doi:10.5281/zenodo.23960761](https://doi.org/10.5281/zenodo.23960761). The remaining recordings are available from the authors on reasonable request because of their size. All analyses in this repository start from the per-bird detections in `dados/medicao_v0/`, so the videos are not needed to reproduce the results.

## How to reproduce

```bash
pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` runs all the steps and writes the outputs to `analise/`, `figuras/` and `suplemento/`:
- recalibrates CAM2;
- computes the per-frame and per-compartment-date variables;
- runs the randomisation tests and sensitivity analyses (`analise/stats_confirmatoria.txt`, `sensibilidade*.txt`);
- computes the logger temperature during the analysed frames (Table 2);
- computes the drinker and feeder zones (Table S6, `analise/zonas_teste.txt`), the area-normalized zone indices and Text S2;
- writes Table S3 (hourly logger readings) and the random-placement reference per compartment-date;
- draws Figures 1–5;
- reproduces the manual-validation comparison from the corrected annotations.

Tested with Python 3.13; the outputs were identical to those reported in the article.

## Design

- **Experiment:** three 42-day batches (L1–L3) of ten Ross broilers per compartment, three compartments per batch, in the FEAGRI/UNICAMP climate chamber. The animal study was approved by CEUA/UNICAMP (protocol 6519-1/2024).
- **Treatments:** cold, thermoneutral and heat were randomised to the compartments within each batch and applied in 8-h sessions (08:00–16:00) every 3–4 days.
- **Variable names:** the scripts use Portuguese names.

  | Portuguese | English |
  |---|---|
  | `frio` | cold |
  | `termoneutro` | thermoneutral |
  | `calor` | heat |
  | `lote` | batch |
  | `box` | compartment |
  | `idade` | age (d) |
  | `bebedouro` | drinker |
  | `comedouro` | feeder |

## Licence

- **Code:** MIT (`LICENSE`).
- **Data:** CC BY 4.0.

## Citation

See `CITATION.cff`.
