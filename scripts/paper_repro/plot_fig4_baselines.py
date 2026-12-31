"""Figure 4 with all four systems: Single, +query expansion, +re-ranking (MMR), AMER. 3 seeds, full 25.86M index, MRecall@100.

1. Picks the MMR lambda per LM x dataset on the tuning questions only (highest 3-seed mean; ties go to the larger lambda,
   i.e. closer to Single). lambda 1.0 is a control and is never picked.
2. Writes the numbers to <out_dir>/fig4_baselines.json, prints markdown tables, and draws the figure twice: AMER merged with
   round robin (the paper's method) and with RRF.
usage: python plot_fig4_baselines.py <out_dir>
"""
import json, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

E = '/scratch/hc3337/projects/autoregressive/paper_repro_data/eval'
LMS = {'llama-1b': 'Llama-1B', 'llama-3b': 'Llama-3B', 'qwen3-4b': 'Qwen3-4B', 'llama-8b': 'Llama-8B'}
DATASETS = {'ambiguous_qe': 'AmbigQA', 'qampari': 'QAMPARI'}
AMER = {'ambiguous_qe': 'multi_SS', 'qampari': 'multi_SS_srm10'}
SETS = {'all': 'Whole Set', 'lowsim': 'Low Similarity Set'}
LAMBDAS, RELS, SEEDS = (0.5, 0.75, 0.9), ('code', 'cos'), (0, 1, 2)
rng = np.random.default_rng(0)


def runs(lm, ds, f, key):
    """The three seeds' score dicts; key is the run name with {s} for the seed, plus the fusion."""
    d = json.load(open(f'{E}/{lm}/{ds}/{f}'))
    return [d[next(k for k in d if k.endswith('|' + key.format(s=s)))] for s in SEEDS]


def ms(rs, m):
    v = np.array([r[m] for r in rs])
    return float(v.mean()), float(v.std(ddof=1))


def gain(a, b):
    """a - b on per-question scores averaged over seeds: mean, 95% interval, one-sided p (paired bootstrap, 10k)."""
    d = 100 * (np.mean([r['per_q_mrecall@100'] for r in a], 0) - np.mean([r['per_q_mrecall@100'] for r in b], 0))
    bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return dict(mean=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=float((bs <= 0).mean()))


out = sys.argv[1]
os.makedirs(out, exist_ok=True)
res, bars = {}, {}
for ds in DATASETS:
    for lm in LMS:
        S = runs(lm, ds, 'scores.json', f'{lm}_single_{{s}}|rr')
        sysm = {'single': S, 'qe': runs(lm, ds, 'baselines/scores_qe.json', f'{lm}_single_{{s}}__qe|rr'),
                'amer_rr': runs(lm, ds, 'scores.json', f'{lm}_{AMER[ds]}_{{s}}|rr'),
                'amer_rrf': runs(lm, ds, 'scores.json', f'{lm}_{AMER[ds]}_{{s}}|rrf')}
        ctrl = runs(lm, ds, 'baselines/scores_mmr_test.json', f'{lm}_single_{{s}}__mmr-code-l1.0|rr')
        assert all(c['per_q_mrecall@100'] == s['per_q_mrecall@100'] for c, s in zip(ctrl, S)), f'{lm} {ds}: lambda 1 != Single'
        r = {'dev': {'l1.0': ms(runs(lm, ds, 'baselines/scores_mmr_dev.json', f'{lm}_single_{{s}}__dev__mmr-code-l1.0|rr'), 'mrecall@100_all')}, 'test_by_lambda': {}}
        for rel in RELS:
            dev = {l: ms(runs(lm, ds, 'baselines/scores_mmr_dev.json', f'{lm}_single_{{s}}__dev__mmr-{rel}-l{l}|rr'), 'mrecall@100_all') for l in LAMBDAS}
            best = max(LAMBDAS, key=lambda l: (round(dev[l][0], 6), l))
            r['dev'].update({f'{rel}-l{l}': v for l, v in dev.items()}); r[f'lambda_{rel}'] = best
            for l in LAMBDAS:
                t = runs(lm, ds, 'baselines/scores_mmr_test.json', f'{lm}_single_{{s}}__mmr-{rel}-l{l}|rr')
                r['test_by_lambda'][f'{rel}-l{l}'] = {k: ms(t, f'mrecall@100_{k}') for k in SETS}
                if l == best: sysm[f'mmr_{rel}'] = t
        r['systems'] = {n: dict({k: ms(v, f'mrecall@100_{k}') for k in SETS}, gain=None if n == 'single' else gain(v, S)) for n, v in sysm.items()}
        res[f'{ds}/{lm}'] = r
json.dump(res, open(f'{out}/fig4_baselines.json', 'w'), indent=1)

cols = [('single', 'Single'), ('qe', '+Query expansion'), ('mmr_code', '+Re-ranking (code)'), ('mmr_cos', '+Re-ranking (paper formula)'), ('amer_rr', 'AMER RR'), ('amer_rrf', 'AMER RRF')]
for k, name in SETS.items():
    print(f'\n### {name}, MRecall@100, mean ± sd over 3 seeds\n\n| | ' + ' | '.join(c for _, c in cols) + ' |\n|' + '---|' * (len(cols) + 1))
    for ds, dn in DATASETS.items():
        for lm, ln in LMS.items():
            s = res[f'{ds}/{lm}']['systems']
            print(f'| {dn} {ln} | ' + ' | '.join('%.2f ± %.2f' % s[c][k] for c, _ in cols) + ' |')
print('\n### Gain over Single, whole set (95% interval; one-sided p)\n\n| | ' + ' | '.join(c for _, c in cols[1:]) + ' |\n|' + '---|' * len(cols))
for ds, dn in DATASETS.items():
    for lm, ln in LMS.items():
        s = res[f'{ds}/{lm}']['systems']
        print(f'| {dn} {ln} | ' + ' | '.join('{mean:+.2f} [{lo:+.2f}, {hi:+.2f}] p {p:.3f}'.format(**s[c]['gain']) for c, _ in cols[1:]) + ' |')
print('\n### Average relative gain over Single (mean over LMs of (system - Single)/Single, as in the paper\'s Table 2)\n\n| | ' + ' | '.join(c for _, c in cols[1:]) + ' |\n|' + '---|' * len(cols))
for ds, dn in DATASETS.items():
    for k, name in SETS.items():
        print(f'| {dn}, {name} | ' + ' | '.join('%+.2f%%' % (100 * np.mean([res[f'{ds}/{lm}']['systems'][c][k][0] / res[f'{ds}/{lm}']['systems']['single'][k][0] - 1 for lm in LMS])) for c, _ in cols[1:]) + ' |')
for split in ('dev', 'test_by_lambda'):
    ks = [f'{r}-l{l}' for r in RELS for l in LAMBDAS]
    print(f'\n### MMR by lambda, {"tuning questions" if split == "dev" else "test, whole / low-sim"}\n\n| | no re-ranking | ' + ' | '.join(ks) + ' | picked (code / formula) |\n|' + '---|' * (len(ks) + 3))
    for ds, dn in DATASETS.items():
        for lm, ln in LMS.items():
            r = res[f'{ds}/{lm}']; s = r['systems']['single']
            base = '%.2f' % r['dev']['l1.0'][0] if split == 'dev' else '%.2f / %.2f' % (s['all'][0], s['lowsim'][0])
            f = (lambda x: '%.2f' % r['dev'][x][0]) if split == 'dev' else (lambda x: '%.2f / %.2f' % (r['test_by_lambda'][x]['all'][0], r['test_by_lambda'][x]['lowsim'][0]))
            print(f'| {dn} {ln} | {base} | ' + ' | '.join(f(x) for x in ks) + f' | {r["lambda_code"]} / {r["lambda_cos"]} |')

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'axes.linewidth': 0.8,
                     'axes.edgecolor': '#cccccc', 'axes.grid': True, 'grid.color': '#dddddd', 'grid.linewidth': 0.5, 'axes.spines.top': False,
                     'axes.spines.right': False, 'xtick.major.size': 0, 'ytick.major.size': 0})
SANS = {'fontfamily': ['Arial', 'DejaVu Sans']}
for fus, fname in (('rr', 'round robin'), ('rrf', 'RRF')):
    systems = [('single', '#1f77b4', 'Single-query'), ('qe', '#ff7f0e', '+Query expansion'), ('mmr_code', '#2ca02c', '+Re-ranking'), (f'amer_{fus}', '#d62728', f'AMER ({fname})')]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    xp, bw = np.arange(len(LMS)), 0.2
    for i, (ds, dn) in enumerate(DATASETS.items()):
        for j, (k, name) in enumerate(SETS.items()):
            ax = axes[i, j]
            for n, (c, color, label) in enumerate(systems):
                mu, sd = np.array([res[f'{ds}/{lm}']['systems'][c][k] for lm in LMS]).T
                x = xp + (n - 1.5) * bw
                ax.bar(x, mu, bw, yerr=sd, color=color, label=label, alpha=0.85, edgecolor='white', linewidth=0.8, error_kw=dict(ecolor='#333333', elinewidth=0.9, capsize=2))
                for a, b, m in zip(x, mu + sd, mu):
                    ax.annotate(f'{m:.1f}', (a, b), xytext=(0, 2), textcoords='offset points', ha='center', va='bottom', fontsize=8)
            ax.set_title(f'{dn}, {name}', fontsize=17, fontweight='bold', pad=12)
            if j == 0: ax.set_ylabel('MRecall@100', fontsize=15, **SANS)
            ax.set_xticks(xp); ax.set_xticklabels(LMS.values(), fontsize=12, **SANS)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.1); ax.set_axisbelow(True); ax.set_facecolor('#fafafa')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 1.045), ncol=4, fontsize=14, frameon=True)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out}/fig4_baselines_{fus}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
