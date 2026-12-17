# Two-stage spatiotemporal learning for multilevel wind forecasting from surface meteorological fields

This repository contains the models, evaluation code and figures for hourly wind forecasts over the middle and lower Yangtze River Basin. Surface pressure, 2-m temperature and 2-m dewpoint are used to predict zonal wind (*u*), meridional wind (*v*) and pressure vertical velocity (*ω*) at 850, 925 and 1000 hPa. Separate models predict each lead from 1 to 6 h. Horizontal winds are expressed in m s⁻¹ and pressure vertical velocity in Pa s⁻¹.

DA-TransUNet combines a U-Net encoder–decoder with spatial and temporal attention. The first stage (Direct6) predicts nine wind fields from six hourly surface states. The second stage uses six successive first-stage forecasts at the same lead, together with the surface fields at their initialization times, to predict a residual. Adding this correction to the direct forecast in physical units gives the final forecast. The sequence spans eleven hours of surface inputs, which motivates the comparison with the single-stage Direct11 model.

The evaluation compares seven backbones, tests residual correction against Direct6 and Direct11, and compares the forecasts with local ridge regression and persistence. It includes spatial skill, strong-wind events, Typhoon Lekima, feature attribution for both stages and a paired experiment with gridded zenith wet delay (ZWD).

## Entry points

| Task | Start here |
| --- | --- |
| Direct forecasts | [Direct6 at 1 h](models/direct6_1h.ipynb) and the corresponding lead-specific notebooks in [models](models/). The same directory contains the other six backbones. |
| Residual correction | [Two-stage notebook](models/two_stage.ipynb). Select the lead and use the matching first-stage checkpoint. |
| Equal-history comparison | [Direct11 data preparation](direct11/direct11_data.py), [training and export](direct11/direct11_worker.py) and [comparison](direct11/direct11_compare.py). |
| Parameter-matched comparison | [Direct11_PM, training and paired evaluation](#direct11_pm-and-table-s10) · [Table S10 and Supplementary Data 1](#supplementary-data-1-and-table-s10-export) |
| Ridge regression and persistence | [Local ridge regression](experiments/ridge/run_ridge.py) and [baseline scores](figures/prepare_Fig7_S13_baseline_scores.ipynb). Persistence uses the wind at initialization. |
| Attribution | [Stagewise Expected Gradients](experiments/attribution/README.md) and [aggregation by input channel](experiments/attribution/assemble_importance.py). |
| Paired ZWD experiment | [Preparation](experiments/zwd/prepare_zwd.py), [training](experiments/zwd/train_zwd.py) and [paired comparison](experiments/zwd/compare_zwd.py). |

See the [experiment instructions](experiments/README.md) for input preparation, run order and additional experiments.

## Data and use

The study uses hourly ERA5 fields for 2000–2023 on a 49 × 73 grid covering 24–36°N and 108–126°E at 0.25° spacing. The paired ZWD experiment covers 2010–2023.

| Input | Source |
| --- | --- |
| Surface pressure, temperature and dewpoint | [ERA5 hourly single-level data](https://doi.org/10.24381/cds.adbb2d47) |
| Wind components and pressure vertical velocity | [ERA5 hourly pressure-level data](https://doi.org/10.24381/cds.bd0915c6) |
| ERA5-based gridded ZWDX | [ETH Zurich Geodetic Prediction Center](https://gpc.ethz.ch/products/Troposphere/ZWD/era5/) |

Install the packages in [requirements.txt](requirements.txt) with a PyTorch build suitable for your hardware. Supply the input data, checkpoints and intermediate products needed by each entry point. The repository includes the manuscript figures. Raw fields, trained weights and prediction arrays must be supplied or produced separately.

- Set `YANGTZE_DATA_DIR`, `YANGTZE_MODEL_DIR`, `YANGTZE_RESULTS_DIR` and `YANGTZE_WORK_DIR` to absolute directories. The surface file names are `Surface-pressure.nc`, `2m-temperature.nc` and `2m-dewpoint-temperature.nc`. Supply one pressure-level file per component and level, such as `U-component-of-wind-850hpa.nc`.
- Open each notebook with its own directory as the working directory for local imports. The [plotting path settings](figures/figure_paths.py) use `YANGTZE_FIGURE_DIR` or the `figures` subdirectory of `YANGTZE_WORK_DIR`. Keep generated output separate from the manuscript images linked below.
- The forecasting models use training-period standardization statistics for validation and testing. In the evaluation files, RMSPE denotes temporal RMSE divided by the range of the paired reference series at each grid point. It is dimensionless. Direct11 NetCDF outputs already contain pressure vertical velocity in physical units.

For the ZWD comparison, set `YANGTZE_ZWD_FILE` to the hourly input NetCDF and `YANGTZE_ZWD_RESULTS_DIR` to the comparison results directory used by the plotting notebook.

### Direct11 example

From [direct11](direct11/), prepare the hourly record from 1 January 2000 at 00:00 UTC through 31 December 2023 at 23:00 UTC. The first six hours provide context before the Direct6 time origin. Select the training device with `CUDA_VISIBLE_DEVICES`. The optional `DIRECT11_MICROBATCH` setting controls the number of samples held in memory per microbatch.

```sh
python direct11_data.py
python direct11_worker.py train --lead 1
python direct11_worker.py export --lead 1
```

Repeat training and export for leads 2–6. Once the direct and residual forecasts are available, `python direct11_compare.py run` produces paired summaries on the common times selected by that program.

For Fig. 3, use the 42,070 hourly targets from 15 March 2019 at 02:00 UTC through 31 December 2023 at 23:00 UTC. To read existing component-by-level score tables, set `SOURCE = "tables"` in the comparison notebook and point `YANGTZE_SCORE_DIR` to the tables. The notebook also supports scoring prediction files against ERA5.

### Direct11_PM and Table S10

Direct11_PM tests whether the two-stage model retains a forecast advantage when a single-stage model has the same surface history and nearly the same number of parameters. Each lead from 1 to 6 h has its own model. Counts below are per lead.

| Model | Architecture | Parameters |
| --- | --- | ---: |
| Direct11 | One 11 h DA-TransUNet, base width 16 and feed-forward width 128 | 3,277,125 |
| Direct11_PM | One 11 h DA-TransUNet, base width 22 and feed-forward width 328 | 6,553,883 |
| TwoStage | Direct6 (3,272,800) plus a residual network (3,274,240), with an effective 11 h history | 6,547,040 |

[Parameter matching](direct11/pm_parameters.py) counts both networks once, including the fixed first stage. It constructs networks on the CPU from input shapes without loading weights or evaluating forecast skill. It searches base widths 17–32 at feed-forward width 128. If the smallest absolute relative gap exceeds 1%, it fixes the closest width below the target count and searches feed-forward widths 128–512 in steps of 8. Ties favor a count at or above the target, then smaller widths. The selected model exceeds the target by 6,843 parameters (0.105%). The candidate list, match report and locked model configuration go to `YANGTZE_WORK_DIR/direct11_pm/config/`.

**Inputs.** Start in [direct11](direct11/) with the same four directory variables as above. Reuse the Direct11 cache, selected models, training and export receipts, and native prediction and reference files for all six leads. The original Direct11 run uses `YANGTZE_DIRECT11_PM=0` (the default). Keep its `YANGTZE_WORK_DIR/direct11/` and `YANGTZE_RESULTS_DIR/direct11h_single_stage/` directories in place. The two-stage inputs come from [two_stage.ipynb](models/two_stage.ipynb). For each lead `h`, supply `DA_TransUNet_{h}_24year_changjiang_residual_run.json` in `YANGTZE_MODEL_DIR` and the corrected fields `da_transunet_predicty_{u,v,w}_{h}_24year_changjiang_residual.nc` in `YANGTZE_RESULTS_DIR`. The latter contain the full forecast after residual correction.

**Training and export.** The [model constructor](direct11/direct11_model.py) uses the same [architecture](direct11/architecture.py) and [Direct11 samples](direct11/direct11_data.py). Each sample contains 11 hourly fields of sp, t2m and d2m through initialization, with nine outputs on a 49 × 73 grid. The [training worker](direct11/direct11_worker.py) uses seed 25 for each lead, FP32, Adam, a learning rate of 0.0001 and an effective batch of 500. The six study runs used microbatches of 128 with sample-weighted gradient accumulation. Each validation batch, including the last partial batch, contributes equally to validation MSE. Early stopping restores the best validation checkpoint after 100 successive epochs above the best loss. A tie refreshes the checkpoint. All six study runs stopped early. A run that reaches the 5,000-epoch cap without triggering early stopping retains the last weights.

Run the following in a shell with CUDA available to train the six PM models. Set `CUDA_VISIBLE_DEVICES` to select the device. Reissuing a training command resumes that lead from its saved state when the code and configuration are unchanged.

```sh
export YANGTZE_DIRECT11_PM=1
export DIRECT11_MICROBATCH=128
python pm_parameters.py || exit 1
for h in 1 2 3 4 5 6; do
    python direct11_worker.py train --lead "$h" || exit 1
    python direct11_worker.py export --lead "$h" || exit 1
done
python direct11_compare.py run
```

The [exporter](direct11/direct11_export.py) writes `Direct11_PM_{h}hour_predicty.nc` under `YANGTZE_RESULTS_DIR/direct11_pm/` and reuses `Direct11_{h}hour_testy.nc` read-only. The [comparison](direct11/direct11_compare.py) writes `Direct11_PM_comparison_metrics.nc` and `Direct11_PM_comparison_summary.csv` to the PM results directory. Keep the corresponding comparison cache in `YANGTZE_WORK_DIR/direct11_pm/comparison/` for table generation. Reset `YANGTZE_DIRECT11_PM=0` before returning to the original Fig. 3 workflow.

**Paired evaluation.** For the 42,070 common target hours, score each grid point over time using the same ERA5 observations and finite support, then average over valid grid points. Use candidate minus control for R and control minus candidate for RMSPE, RMSE and MAE. Positive gains favor the candidate. RMSPE uses the fixed reference range for each grid point. The three pairs are TwoStage vs Direct11_PM, Direct11_PM vs Direct11, and TwoStage vs Direct11. All models and leads share the same 1,000 draws of non-overlapping 72 h target-time blocks, including the short final block. For Table S10, average equally over the three levels and six leads within each draw before taking the 2.5th and 97.5th percentiles. These intervals describe test-period uncertainty for the fitted models.

### Supplementary Data 1 and Table S10 export

[pm_tables.py](direct11/pm_tables.py) reads the completed PM comparison, saved draws and training records. Supply the 378-row `Supplement_table` from [the seven-backbone score preparation notebook](figures/prepare_Fig5_S1_backbone_scores.ipynb) (`Supplementary_backbone_metrics_detailed.xlsx`), or a copy of Supplementary Data 1 with this sheet. Only that sheet's values are read. Choose a new output directory for each export. Omit `--backbones` in either command below to produce Table S10 without building the workbook.

```sh
export YANGTZE_DIRECT11_PM=1
python pm_tables.py --backbones /path/to/Supplementary_backbone_metrics_detailed.xlsx --out /path/to/new_tables
```

The export produces three source CSVs, `Table_S10.csv` and a new `Supplementary_Data_1.xlsx`. Table S10 and `PM_Summary` report TwoStage gains over Direct11_PM for R and RMSPE, with paired 95% intervals to six decimal places. `PM_Parameters` lists the model sizes and history lengths. `PM_Metrics` contains the detailed scores and equal-weight summaries. `PM_Differences` and `PM_Bootstrap` contain the same paired estimates and intervals, as in the submitted workbook.

To package existing comparison tables directly, put `parameter_and_training_summary.csv`, `metrics_by_lead_component_level.csv` and `paired_differences_95CI.csv` in one directory. This route reads the CSVs and the backbone sheet without training, scoring or resampling.

```sh
python pm_tables.py --tables-from /path/to/csvs --backbones /path/to/Supplementary_Data_1.xlsx --out /path/to/new_package
```

## Figure-to-code index

Each figure number links to the manuscript PNG. The source column identifies the plotting entry or editable drawing. Program names and output stems retain their original numbering. Notebook cells are counted from 1, including Markdown cells. The preparation column links to the upstream calculation or the model illustrated.

### Main text

| Figure | Description | Source script, notebook or editable file | Preparation or model |
| --- | --- | --- | --- |
| [Fig. 1](figures/main/Fig_01.png) | Overall workflow showing backbone selection, two-stage wind forecasting, reference forecasts and the matched ZWD experiment. | [Fig_01_Framework_ASOC_Editable_v2.pptx](figures/main/Fig_01_Framework_ASOC_Editable_v2.pptx) · Editable slide 1 · [TIFF](figures/main/Fig_01.tiff) | [two_stage.ipynb](models/two_stage.ipynb) |
| [Fig. 2](figures/main/Fig_02.png) | Seven backbones by lead, R and RMSPE | [Fig5_S1_backbone_skill.ipynb](figures/Fig5_S1_backbone_skill.ipynb) · Cell 2, `MAIN_BAR_PNG` → `Fig_backbone_R_RMSPE_bar_best` | [prepare_Fig5_S1_backbone_scores.ipynb](figures/prepare_Fig5_S1_backbone_scores.ipynb) |
| [Fig. 3](figures/main/Fig_03.png) | Direct6, Direct11 and two-stage forecasts | [FigS24_Direct6_Direct11_TwoStage.ipynb](figures/FigS24_Direct6_Direct11_TwoStage.ipynb) · Cells 6–7, `plot_comparison` and `save_comparison` → `FigS24` | [direct11_worker.py](direct11/direct11_worker.py) |
| [Fig. 4](figures/main/Fig_04.png) | Spatial RMSPE reduction relative to Direct6 | [Fig6_S8_residual_maps.py](figures/Fig6_S8_residual_maps.py) · `draw_six_panel_map` with `delta_rmspe_map` → `Fig_residual_vs_baseline_delta_RMSPE_1to6h` | [prepare_Fig6_S8_residual_scores.ipynb](figures/prepare_Fig6_S8_residual_scores.ipynb) |
| [Fig. 5](figures/main/Fig_05.png) | Two-stage forecasts, ridge regression and persistence | [Fig7_S13_baselines.py](figures/Fig7_S13_baselines.py) · `plot_comparison` with R and RMSPE → `Fig7` | [prepare_Fig7_S13_baseline_scores.ipynb](figures/prepare_Fig7_S13_baseline_scores.ipynb) |
| [Fig. 6](figures/main/Fig_06.png) | Spatial distributions of R and RMSPE | [Fig8_Fig9_S14_spatial_winds.py](figures/Fig8_Fig9_S14_spatial_winds.py) · `_task1_plot_maps` with `m1` → `Fig8` | [prepare_Fig8_Fig9_S14_spatial_metrics.ipynb](figures/prepare_Fig8_Fig9_S14_spatial_metrics.ipynb) |
| [Fig. 7](figures/main/Fig_07.png) | First-stage feature attribution | [Fig13_S20_shap_importance.ipynb](figures/Fig13_S20_shap_importance.ipynb) · Cell 4, `FIGURE_NAMES` stage 1 → `Fig13` | [assemble_importance.py](experiments/attribution/assemble_importance.py) |
| [Fig. 8](figures/main/Fig_08.png) | Second-stage feature attribution | [Fig13_S20_shap_importance.ipynb](figures/Fig13_S20_shap_importance.ipynb) · Cell 4, `FIGURE_NAMES` stage 2 → `FigS20` | [assemble_importance.py](experiments/attribution/assemble_importance.py) |
| [Fig. 9](figures/main/Fig_09.png) | ETS differences relative to persistence and ridge regression | [FigS21_extreme_baselines.py](figures/FigS21_extreme_baselines.py) · `ETS_gain` and `export_s21` → `FigS21` | [prepare_FigS21_extreme_scores.ipynb](figures/prepare_FigS21_extreme_scores.ipynb) |
| [Fig. 10](figures/main/Fig_10.png) | Typhoon Lekima at 850 hPa, 6 h lead | [Fig11_lekima_case.py](figures/Fig11_lekima_case.py) · `CASE_LEVELS` and `FIGURE_NAMES` → `Fig11` | [prepare_Fig11_lekima_case.ipynb](figures/prepare_Fig11_lekima_case.ipynb) |
| [Fig. 11](figures/main/Fig_11.png) | Effect of ZWD on correlation | [FigS22_S23_zwd.ipynb](figures/FigS22_S23_zwd.ipynb) · Cells 4–6, `make_interval_figure` for R → `FigS22` | [compare_zwd.py](experiments/zwd/compare_zwd.py) |

### Supplementary material

| Figure | Description | Source script, notebook or editable file | Preparation or model |
| --- | --- | --- | --- |
| [Fig. S1](figures/supplementary/Fig_S01.png) | Study region and mean and standard deviation of wind speed | [Fig1_wind_climatology.py](figures/Fig1_wind_climatology.py) · `plot_single_panel` and the two-panel composite → `Fig1` (2001–2023 climatology) | [prepare_Fig1_climatology.py](figures/prepare_Fig1_climatology.py) |
| [Fig. S2](figures/supplementary/Fig_S02.png) | ST-TransUNet architecture | [Fig_S02.pptx](figures/supplementary/Fig_S02.pptx) · Editable slide 1 | [st_transunet_1h.ipynb](models/st_transunet_1h.ipynb) |
| [Fig. S3](figures/supplementary/Fig_S03.png) | CNN-Transformer architecture | [Fig_S03.pptx](figures/supplementary/Fig_S03.pptx) · Editable slide 1, full drawing canvas | [cnn_transformer_1h.ipynb](models/cnn_transformer_1h.ipynb) |
| [Fig. S4](figures/supplementary/Fig_S04.png) | Component-wise comparison of seven backbones | [Fig5_S1_backbone_skill.ipynb](figures/Fig5_S1_backbone_skill.ipynb) · Cell 3, `get_compact_bar_ylim` → `Fig_backbone_scaled_bar_u_v_omega_best_large_font` | [prepare_Fig5_S1_backbone_scores.ipynb](figures/prepare_Fig5_S1_backbone_scores.ipynb) |
| [Fig. S5](figures/supplementary/Fig_S05.png) | Spatial change in correlation after residual correction | [Fig6_S8_residual_maps.py](figures/Fig6_S8_residual_maps.py) · `draw_six_panel_map` with `delta_r_map` → `Fig_residual_vs_baseline_delta_R_1to6h` | [prepare_Fig6_S8_residual_scores.ipynb](figures/prepare_Fig6_S8_residual_scores.ipynb) |
| [Fig. S6](figures/supplementary/Fig_S06.png) | RMSE and MAE by lead | [Fig7_S13_baselines.py](figures/Fig7_S13_baselines.py) · `plot_comparison` with RMSE and MAE → `FigS13` | [prepare_Fig7_S13_baseline_scores.ipynb](figures/prepare_Fig7_S13_baseline_scores.ipynb) |
| [Fig. S7](figures/supplementary/Fig_S07.png) | Spatial distributions of RMSE and MAE | [Fig8_Fig9_S14_spatial_winds.py](figures/Fig8_Fig9_S14_spatial_winds.py) · `_task1_plot_maps` with `m2` → `FigS14` | [prepare_Fig8_Fig9_S14_spatial_metrics.ipynb](figures/prepare_Fig8_Fig9_S14_spatial_metrics.ipynb) |
| [Fig. S8](figures/supplementary/Fig_S08.png) | Absolute equitable threat scores (ETS) | [Fig10_S15_extreme_winds.py](figures/Fig10_S15_extreme_winds.py) · `plot_extreme_ets` → `FigS15` | [prepare_Fig10_S15_extreme_metrics.ipynb](figures/prepare_Fig10_S15_extreme_metrics.ipynb) |
| [Fig. S9](figures/supplementary/Fig_S09.png) | Effect of ZWD on RMSPE | [FigS22_S23_zwd.ipynb](figures/FigS22_S23_zwd.ipynb) · Cells 4–6, `make_interval_figure` for RMSPE → `FigS23` | [compare_zwd.py](experiments/zwd/compare_zwd.py) |
| [Fig. S10](figures/supplementary/Fig_S10.png) | Conditional continuous metrics for extreme events | [Fig10_S15_extreme_winds.py](figures/Fig10_S15_extreme_winds.py) · `plot_extreme_radar` → `Fig10` | [prepare_Fig10_S15_extreme_metrics.ipynb](figures/prepare_Fig10_S15_extreme_metrics.ipynb) |
