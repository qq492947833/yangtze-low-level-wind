"""Match one 11-hour direct model to the combined parameter count of both stages.

Run with YANGTZE_DIRECT11_PM=1. This CPU-only procedure uses network shapes,
without weights, optimization, forecast data or validation scores.
"""
import csv
import io
import json
import os
import uuid

import torch
from direct11_common import PM, ROOT, atomic
from direct11_model import (DIRECT11_PARAMETERS, PM_PARAMETERS, PM_KWARGS,
                            construct)


def count(model):
    # Count each Parameter once, including the fixed first-stage network.
    return sum(p.numel() for p in model.parameters())


def candidates(target):
    def candidate(width, ffn, phase):
        n = count(construct(11, 3, width, ffn))
        return dict(phase=phase, baselayer=width, dim_feedforward=ffn,
                    parameters=n, N_target=target, signed_delta=n-target,
                    relative_gap=abs(n-target)/target)

    def rank(row):
        # Break ties in favour of a model at or above the target.
        return (abs(row['signed_delta']), row['signed_delta'] < 0,
                row['baselayer'], row['dim_feedforward'])

    rows = [candidate(c, 128, 'channels') for c in range(17, 33)]
    pick = min(rows, key=rank)
    if pick['relative_gap'] > .01:
        width = min((r for r in rows if r['signed_delta'] < 0), key=rank)['baselayer']
        ff = [candidate(width, f, 'ffn') for f in range(128, 513, 8)]
        pick = min(ff, key=rank)
        rows.extend(ff)
    return rows, pick


def main():
    if not PM:
        raise RuntimeError('Set YANGTZE_DIRECT11_PM=1 before running pm_parameters.py')
    torch.set_num_threads(2)
    # All six leads use the same three network shapes, counted per lead.
    stage1 = count(construct(6, 3))
    residual = count(construct(6, 12))
    direct = count(construct(11, 3))
    if (stage1, residual, direct) != (3272800, 3274240, DIRECT11_PARAMETERS):
        raise RuntimeError('Reference architecture counts differ from the study')
    target = stage1 + residual
    rows, pick = candidates(target)
    if (pick['relative_gap'] > .01 or pick['parameters'] != PM_PARAMETERS
            or pick['baselayer'] != PM_KWARGS['baselayer']
            or pick['dim_feedforward'] != PM_KWARGS['dim_feedforward']):
        raise RuntimeError('Parameter match differs from the published configuration')
    report = dict(N_stage1=stage1, N_residual=residual, N_target=target,
                  N_Direct11=direct, N_Direct11_PM=pick['parameters'],
                  relative_gap=pick['relative_gap'],
                  relative_gap_percent=100*pick['relative_gap'], selected=pick,
                  rule='C=17..32 at F=128. If no gap <=1%, use the closest C below '
                       'target and vary F=128..512 step 8. Prefer at/above target, '
                       'then smaller width and FFN for ties. No scores used.')
    config = dict(name='Direct11_PM', baselayer=pick['baselayer'],
                  dim_feedforward=pick['dim_feedforward'], model_kwargs=PM_KWARGS,
                  history_steps=11, input_channels=3, output_channels=9, grid=[49, 73],
                  input_order=['sp', 't2m', 'd2m'],
                  output_order=[f'{v}{level}' for v in ('u', 'v', 'w_stored')
                                for level in (850, 925, 1000)],
                  dtype='float32', parameters=pick['parameters'])
    directory = ROOT / 'config'
    directory.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=[*pick, 'chosen'], lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow(dict(row, chosen=row is pick))
    pending = directory / (uuid.uuid4().hex + '.pending')
    pending.write_text(buf.getvalue(), encoding='utf-8')
    os.replace(pending, directory / 'parameter_candidates.csv')
    atomic(directory / 'parameter_match.json', report)
    atomic(directory / 'model_config.json', config)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
