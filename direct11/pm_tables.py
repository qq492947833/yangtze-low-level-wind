"""Export Table S10 and Supplementary Data 1 from the matched-parameter comparison.

Use the saved spatial summaries of the paired draws, or repack existing result
CSVs with --tables-from. Neither route reruns inference or samples new blocks.
"""
import argparse
import csv
from decimal import Decimal
import math
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

MODELS = ("Direct11", "Direct11_PM", "TwoStage")
COMPONENTS = ("u", "v", "omega")
LEVELS = (850, 925, 1000)
METRICS = ("R", "RMSE", "MAE", "RMSPE")
PAIRS = ((2, 1), (1, 0), (2, 0))
NREP = 1000
NA = "NA"
FILES = ("parameter_and_training_summary", "metrics_by_lead_component_level",
         "paired_differences_95CI")
SUMMARY = ("Component", "R_gain", "R_CI_lower", "R_CI_upper",
           "RMSPE_reduction", "RMSPE_CI_lower", "RMSPE_CI_upper")
SUPPORT = ("lead_h", "component", "level_hPa", "metric", "unit", "valid_times",
           "valid_grid_cells", "min_channel_grid_cells", "max_channel_grid_cells")
SCORES = SUPPORT + ("model", "value")
GAINS = SUPPORT + ("pair", "candidate", "control", "candidate_value", "control_value",
                   "gain", "ci_low", "ci_high", "includes_zero", "n_boot",
                   "error_reduction_pct", "pct_low", "pct_high")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def training(contract, match):
    """Use the model counts and training receipts, without local checkpoint paths."""
    from direct11_common import read, sha

    counts = {"Direct11": match["N_Direct11"], "Direct11_PM": match["N_Direct11_PM"],
              "TwoStage": match["N_target"]}
    need(counts["TwoStage"] == match["N_stage1"] + match["N_residual"], "Stage totals")
    rows = []
    for record in contract["records"]:
        for model in MODELS:
            two, pm = model == "TwoStage", model == "Direct11_PM"
            cfg = match["selected"] if pm else {"baselayer": 16, "dim_feedforward": 128}
            row = dict(lead_h=record["lead"], model=model, parameters=counts[model],
                       relative_gap_to_twostage=match["relative_gap"] if pm else NA,
                       baselayer=cfg["baselayer"], dim_feedforward=cfg["dim_feedforward"],
                       networks=2 if two else 1, history_hours=11,
                       stage1_parameters=match["N_stage1"] if two else NA,
                       residual_parameters=match["N_residual"] if two else NA)
            if not two:
                rec = record[model]["training_receipt"]
                need(sha(rec["path"]) == rec["sha256"], "Changed training receipt")
                tr = read(rec["path"])
                need(tr["lead"] == row["lead"] and tr["model_parameter_count"] == counts[model],
                     "Parameter count or lead does not match training")
                for key in ("training_seed", "selected_epoch", "selected_validation_mse",
                            "best_epoch", "best_validation_mse", "completed_epochs",
                            "stop_reason", "effective_batch", "final_microbatch"):
                    row[key] = tr[key]
            rows.append(row)
    return rows


def comparison_tables():
    import netCDF4 as nc
    import numpy as np
    from direct11_common import PM, ROOT, read, sha
    import direct11_compare as cmp

    need(PM and tuple(cmp.MODELS) == MODELS and tuple(cmp.PAIRS) == PAIRS,
         "Set YANGTZE_DIRECT11_PM=1 and complete the PM comparison first")
    work = cmp.WORK
    receipt = read(work / "COMPARISON_COMPLETION.json")
    digest = sha(work / "contract.json")
    need(receipt["status"] == "PASS_FINAL_COMPARISON_READBACK"
         and receipt["contract"]["sha256"] == digest, "Unverified comparison")
    contract = read(work / "contract.json")
    need(contract["block_hours"] == 72 and contract["replicates"] == NREP,
         "Expected 1,000 paired draws of 72 h blocks")
    cfg = ROOT / "config/model_config.json"
    need(sha(cfg) == contract["model_config"]["sha256"], "Changed PM configuration")
    match_file = ROOT / "config/parameter_match.json"
    need(sha(match_file) == contract["parameter_match"]["sha256"], "Changed parameter match")
    match = read(match_file)
    model_config = read(cfg)
    for field in ("parameters", "baselayer", "dim_feedforward"):
        need(model_config[field] == match["selected"][field], "Inconsistent parameter match: " + field)
    model_rows = training(contract, match)
    outputs = {Path(rec["path"]).name: rec["sha256"] for rec in receipt["outputs"]}
    nc_path = cmp.NC_PATH
    need(outputs[nc_path.name] == sha(nc_path), "Changed comparison NetCDF")
    with nc.Dataset(nc_path) as d:
        need(d.comparison_contract_sha256 == digest, "Wrong comparison contract")
        for key, expected in (("model", MODELS), ("metric", METRICS), ("level", LEVELS),
                              ("lead", range(1, 7)), ("component", COMPONENTS),
                              ("pair", [MODELS[i] + "_vs_" + MODELS[j] for i, j in PAIRS])):
            need(list(d[key][:]) == list(expected), "Unexpected axis: " + key)
        point = np.asarray(d["spatial_mean"][:])
        count = np.asarray(d["spatial_grid_count"][:])
        times = np.asarray(d["target_time"][:])
        np.testing.assert_array_equal(d["valid_time_count"][:], np.full(d["valid_time_count"].shape, len(times)))
        np.testing.assert_array_equal(count, d["shared_grid_mask"][:].sum(axis=(-2, -1)))
        native_ci = np.asarray(d["paired_gain_ci"][:])

    # Replicate 0 is the point estimate. Average scores inside each paired
    # replicate, then form intervals. Interval endpoints are never averaged.
    arr = np.empty((NREP + 1, 6, 3, 4, 3, 3))
    for i in range(9):
        c, j = divmod(i, 3)
        path = work / "channels" / f"channel_{i}.npz"
        need(cmp.accepted(path), "Missing channel summary: " + str(path))
        with np.load(path, allow_pickle=False) as z:
            arr[..., c, j] = z["means"]
    np.testing.assert_array_equal(arr[0], point)
    need(np.isfinite(arr).all(), "Nonfinite comparison summaries")

    scores, pairs = [], []
    for h in range(7):
        bylead = arr[:, h] if h < 6 else arr.mean(axis=1)
        for k, metric in enumerate(METRICS):
            channels = [(c, j) for c in range(3) for j in range(4)]
            if metric in ("R", "RMSPE"):
                channels.append((3, 3))
            for c, j in channels:
                a, cells = bylead[:, :, k], count[k]
                if c < 3:
                    a = a[:, :, c, j] if j < 3 else a[:, :, c].mean(axis=-1)
                    cells = np.atleast_1d(cells[c, j] if j < 3 else cells[c])
                else:
                    a = a.mean(axis=-1).mean(axis=-1)
                base = dict(lead_h=h + 1 if h < 6 else "mean",
                            component=COMPONENTS[c] if c < 3 else "mean",
                            level_hPa=LEVELS[j] if j < 3 else "mean", metric=metric,
                            unit="1" if k in (0, 3) else ("Pa s-1" if c == 2 else "m s-1"),
                            valid_times=len(times),
                            valid_grid_cells=int(cells.min()) if cells.min() == cells.max() else NA,
                            min_channel_grid_cells=int(cells.min()), max_channel_grid_cells=int(cells.max()))
                scores.extend(dict(**base, model=m, value=a[0, i]) for i, m in enumerate(MODELS))
                for pi, (i, b) in enumerate(PAIRS):
                    delta = a[:, i] - a[:, b] if k == 0 else a[:, b] - a[:, i]
                    lo, hi = np.quantile(delta[1:], [.025, .975])
                    if h < 6 and c < 3 and j < 3:
                        np.testing.assert_allclose([lo, hi], native_ci[:, h, pi, k, c, j], atol=1e-13)
                    pct = np.full(len(delta), np.nan)
                    if k:
                        np.divide(100 * delta, a[:, b], out=pct, where=a[:, b] != 0)
                    plo, phi = np.quantile(pct[1:], [.025, .975]) if np.isfinite(pct[1:]).all() else (NA, NA)
                    pairs.append(dict(**base, pair=MODELS[i] + "_vs_" + MODELS[b],
                                      candidate=MODELS[i], control=MODELS[b], candidate_value=a[0, i],
                                      control_value=a[0, b], gain=delta[0], ci_low=lo, ci_high=hi,
                                      includes_zero="yes" if lo <= 0 <= hi else "no", n_boot=NREP,
                                      error_reduction_pct=pct[0] if np.isfinite(pct[0]) else NA,
                                      pct_low=plo, pct_high=phi))
    return model_rows, scores, pairs


def read_tables(directory):
    tables = []
    for stem in FILES:
        with (directory / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
            tables.append(list(csv.DictReader(stream)))
    return tables


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream).writerows(rows)


def sheet_values(rows, fields):
    text = {"component", "metric", "unit", "model", "pair", "candidate", "control", "includes_zero"}

    def cell(key, value):
        if key in text or value in (NA, "mean"):
            return value
        if key in ("lead_h", "level_hPa", "valid_times", "valid_grid_cells",
                   "min_channel_grid_cells", "max_channel_grid_cells", "n_boot"):
            return int(value)
        need(math.isfinite(float(value)), "Invalid value in " + key)
        return float(value)

    return [fields] + [[cell(k, row[k]) for k in fields] for row in rows]


def publication_tables(training_rows, scores, pairs):
    params = [("Model", "Parameters", "Effective_surface_states")]
    need(len(training_rows) == 18, "Expected three models at each of six leads")
    expected = {"Direct11": 3277125, "TwoStage": 6547040, "Direct11_PM": 6553883}
    for model in ("Direct11", "TwoStage", "Direct11_PM"):
        group = [r for r in training_rows if r["model"] == model]
        counts = {(int(r["parameters"]), int(r["history_hours"])) for r in group}
        need({int(r["lead_h"]) for r in group} == set(range(1, 7)) and len(counts) == 1,
             "Inconsistent model counts for " + model)
        n, history = counts.pop()
        need(n == expected[model] and history == 11, "Unexpected architecture for " + model)
        params.append((model, n, history))

    # The same 350 strata are reported per model and per candidate/control pair.
    strata = {(str(h), c, str(j), m) for h in (*range(1, 7), "mean")
              for c in (*COMPONENTS, "mean") for j in (*LEVELS, "mean") for m in METRICS
              if c != "mean" or (j == "mean" and m in ("R", "RMSPE"))}

    def key(row):
        return tuple(str(row[x]) for x in SUPPORT[:4])

    expected_pairs = {(MODELS[i], MODELS[j]) for i, j in PAIRS}
    need(len(scores) == len(pairs) == 3 * len(strata)
         and {(key(r), r["model"]) for r in scores} == {(k, m) for k in strata for m in MODELS}
         and {(key(r), r["candidate"], r["control"]) for r in pairs}
         == {(k, a, b) for k in strata for a, b in expected_pairs}, "Incomplete or duplicate PM strata")
    need(all(int(r["valid_times"]) == 42070 for r in scores + pairs), "Unexpected common time support")
    need(all(int(r["n_boot"]) == NREP and r["pair"] == r["candidate"] + "_vs_" + r["control"]
             for r in pairs), "Inconsistent PM pairs or resample count")

    results = {(r["component"], r["metric"]): r for r in pairs
               if r["lead_h"] == r["level_hPa"] == "mean"
               and r["pair"] == "TwoStage_vs_Direct11_PM"}
    summary = [SUMMARY]
    s10 = [("Component", "R gain", "95% CI for R gain", "RMSPE reduction", "95% CI for RMSPE reduction")]
    for c in COMPONENTS:
        values = [Decimal(str(results[c, m][k])).quantize(Decimal("0.000001"))
                  for m in ("R", "RMSPE") for k in ("gain", "ci_low", "ci_high")]
        label = "ω" if c == "omega" else c
        summary.append((label, *map(float, values)))
        r, low, high, e, elo, ehi = values
        s10.append((label, f"{r:+.6f}", f"[{low:.6f}, {high:.6f}]",
                    f"{e:+.6f}", f"[{elo:.6f}, {ehi:.6f}]"))
    paired = sheet_values(pairs, GAINS)
    return s10, {"PM_Parameters": params, "PM_Summary": summary,
                 "PM_Metrics": sheet_values(scores, SCORES),
                 "PM_Differences": paired, "PM_Bootstrap": paired}


def workbook(source, target, additions):
    # Read only the original backbone sheet, even if the source already has PM tabs.
    original = load_workbook(source, read_only=True, data_only=True)
    try:
        backbones = list(original["Supplement_table"].values)
    finally:
        original.close()
    need(len(backbones) == 379 and backbones[0] == (
        "Model", "Lead_h", "Variable", "Level_hPa", "R", "RMSE", "MAE", "RMSPE"),
        "Expected the 378-row Supplement_table with its eight original columns")
    need(all(len(row) == 8 and None not in row for row in backbones), "Missing backbone data")
    book = Workbook()
    book.remove(book.active)
    for name, values in {"Supplement_table": backbones, **additions}.items():
        sheet = book.create_sheet(name)
        for row in values:
            sheet.append(row)
        sheet.freeze_panes = "C2"
        sheet.auto_filter.ref = sheet.dimensions
        for j, col in enumerate(zip(*values), 1):
            header = sheet.cell(1, j)
            header.font = Font(color="FFFFFF", bold=True)
            header.fill = PatternFill("solid", fgColor="24576C")
            sheet.column_dimensions[get_column_letter(j)].width = max(13, max(len(str(v)) for v in col) + 4)
    for row in book["PM_Summary"].iter_rows(min_row=2, min_col=2):
        for cell in row:
            cell.number_format = "0.000000"
    with target.open("xb") as stream:
        book.save(stream)
    book.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbones", type=Path,
                        help="Also create Supplementary Data 1 from this XLSX with Supplement_table")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--tables-from", type=Path,
                        help="Package the three existing comparison CSVs instead of reading comparison caches")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")
    data = read_tables(args.tables_from) if args.tables_from is not None else comparison_tables()
    s10, sheets = publication_tables(*data)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.backbones is not None:
        workbook(args.backbones, args.out / "Supplementary_Data_1.xlsx", sheets)
    write_csv(args.out / "Table_S10.csv", s10)
    if args.tables_from is None:
        for stem, rows in zip(FILES, data):
            keys = list(dict.fromkeys(k for r in rows for k in r))
            write_csv(args.out / (stem + ".csv"), [keys] + [[r.get(k, NA) for k in keys] for r in rows])


if __name__ == "__main__":
    main()
