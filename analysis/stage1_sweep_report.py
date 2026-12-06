"""Plan 1, section 2.4: collect the Stage 1 sweep into one table.

Reads every finished run under log/stage1/<mode>_lam<lambda>/seed<k>_<timestamp>/:
  args.json                                    resolved settings (mode, lambda_nse, seed)
  metrics.txt                                  velocity metrics vs GT (from visualize.py)
  full_reconstruction_evaluation/metrics.txt   train/test view PSNR, SSIM, LPIPS
  momentum_prior.json                          learned beta/nu per window (boussinesq)

Note: velocity metrics compare against the staggered GT without re-centring (half-cell
offset, see ref/results/stage1_decision_memo.md). The bias is the same for every run, so
comparisons between modes are fair; absolute values are slightly pessimistic.

Run from the repo root:
    uv run --no-sync python -m analysis.stage1_sweep_report
Writes ref/results/stage1_sweep.json and ref/results/stage1_sweep.md.
"""

import json
import math
import re
from collections import defaultdict
from pathlib import Path

VEL_RE = re.compile(r'mean div: ([-\d.e]+), mean vel mse: ([-\d.e]+), mean cosine similarity: ([-\d.e]+), '
                    r'mean vor mse: ([-\d.e]+)')
VIEW_RE = re.compile(r'(Train|Test) View Metrics:.*?Mean PSNR: ([\d.]+) dB\s+Mean SSIM: ([\d.]+)\s+'
                     r'Mean LPIPS-VGG: ([\d.]+)\s+Mean LPIPS-Alex: ([\d.]+)', re.S)

# metric -> (higher is better?)
METRICS = {
    'vel_mse': False, 'vel_cosine': True, 'vor_mse': False, 'div': False,
    'test_psnr': True, 'test_ssim': True, 'test_lpips_vgg': False,
    'train_psnr': True,
}


def read_run(run: Path):
    args = json.loads((run / 'args.json').read_text())
    mode = args.get('momentum_mode', 'orig')
    if mode == 'boussinesq' and args.get('fit_beta') in (False, 'False', 'false'):
        mode = 'boussinesq_fixbeta'          # beta held at beta_init, not learned
    row = {'run': str(run), 'mode': mode,
           'lambda_nse': float(args.get('lambda_nse')), 'seed': int(args.get('fix_seed', 0))}
    vel = run / 'metrics.txt'
    if vel.exists():
        m = VEL_RE.findall(vel.read_text())
        if m:
            div, mse, cos, vor = map(float, m[-1])          # last block = final evaluation
            row.update(div=div, vel_mse=mse, vel_cosine=cos, vor_mse=vor)
    views = run / 'full_reconstruction_evaluation' / 'metrics.txt'
    if views.exists():
        for split, psnr, ssim, lv, la in VIEW_RE.findall(views.read_text()):
            s = split.lower()
            row.update({f'{s}_psnr': float(psnr), f'{s}_ssim': float(ssim),
                        f'{s}_lpips_vgg': float(lv), f'{s}_lpips_alex': float(la)})
    prior = run / 'momentum_prior.json'
    if prior.exists():
        hist = json.loads(prior.read_text())
        if hist and 'beta' in hist[-1]:
            row['beta_final'] = hist[-1]['beta']
            row['nu_final'] = hist[-1].get('nu')
    row['complete'] = 'test_psnr' in row and 'vel_mse' in row
    return row


def mean_sd(values):
    values = [v for v in values if v is not None and not math.isnan(v)]
    if not values:
        return None, None, 0
    m = sum(values) / len(values)
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else None
    return m, sd, len(values)


def main():
    runs = sorted(p.parent for p in Path('log/stage1').glob('*/seed*_*/args.json'))
    rows = [read_run(r) for r in runs]
    groups = defaultdict(list)
    for r in rows:
        if r['complete']:
            groups[(r['mode'], r['lambda_nse'])].append(r)

    table = []
    for (mode, lam), rs in sorted(groups.items()):
        entry = {'mode': mode, 'lambda_nse': lam, 'seeds': len(rs)}
        for key in list(METRICS) + ['beta_final']:
            m, sd, n = mean_sd([r.get(key) for r in rs])
            entry[key] = m
            entry[f'{key}_sd'] = sd
        table.append(entry)

    out = {'runs': rows, 'table': table,
           'incomplete_runs': [r['run'] for r in rows if not r['complete']]}
    Path('ref/results').mkdir(parents=True, exist_ok=True)
    Path('ref/results/stage1_sweep.json').write_text(json.dumps(out, indent=2))

    fmt = lambda v, d=4: '–' if v is None else f'{v:.{d}f}'
    lines = ['# Stage 1 sweep (ScalarSyn)', '',
             f'{len([r for r in rows if r["complete"]])} complete runs, '
             f'{len(out["incomplete_runs"])} incomplete. Values are means over seeds (± sd when >1 seed).', '',
             '| mode | λ_nse | seeds | vel MSE ↓ | vel cos ↑ | vor MSE ↓ | div ↓ | test PSNR ↑ | test SSIM ↑ '
             '| test LPIPS ↓ | train PSNR ↑ | β final |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for e in table:
        cell = lambda k, d=4: fmt(e[k], d) + ('' if e.get(f'{k}_sd') is None else f' ± {e[f"{k}_sd"]:.{d}f}')
        lines.append(f"| {e['mode']} | {e['lambda_nse']:g} | {e['seeds']} | {cell('vel_mse')} | {cell('vel_cosine')} | "
                     f"{cell('vor_mse')} | {cell('div', 6)} | {cell('test_psnr', 2)} | {cell('test_ssim')} | "
                     f"{cell('test_lpips_vgg')} | {cell('train_psnr', 2)} | {fmt(e['beta_final'], 5)} |")
    # Each Boussinesq variant against each A baseline run at the same lambda.
    by_key = {(e['mode'], e['lambda_nse']): e for e in table}
    deltas = []
    for e in table:
        if not e['mode'].startswith('boussinesq'):
            continue
        for base in ('orig_fixed', 'orig'):
            b = by_key.get((base, e['lambda_nse']))
            if b:
                deltas.append(f"- {e['mode']} vs {base}, λ={e['lambda_nse']:g}: "
                              f"vel MSE {fmt(e['vel_mse'])} vs {fmt(b['vel_mse'])} "
                              f"({100 * (e['vel_mse'] / b['vel_mse'] - 1):+.1f}%), "
                              f"vel cos {fmt(e['vel_cosine'])} vs {fmt(b['vel_cosine'])}, "
                              f"test PSNR {fmt(e['test_psnr'], 2)} vs {fmt(b['test_psnr'], 2)} dB "
                              f"({e['test_psnr'] - b['test_psnr']:+.2f} dB)")
    if deltas:
        lines += ['', '## Boussinesq variants vs A baselines at equal λ', '',
                  'Compare differences with the seed spread (± sd) where a row has more than one seed.', ''] + deltas
    if out['incomplete_runs']:
        lines += ['', '## Incomplete runs', ''] + [f'- {r}' for r in out['incomplete_runs']]
    Path('ref/results/stage1_sweep.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
