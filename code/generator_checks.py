"""Checks that need the generator, not only the released files.

1. Agreement. The generator has its own streaming implementation of two linkage rules
   (exact match, and normalise with time check and single-digit repair). This script runs
   them on the test seeds and compares recall, precision and the share of repaired typos
   with validation/baselines_by_seed.csv, which validate_dataset.py computed from the
   released files alone.
2. Closed loop. Mean tardiness on the test seeds when dispatching uses the faulty records:
   a naive merge of the records, and the generator's three data-layer functions
   (identifier repair, clock alignment, source reliability scoring).

  python generator_checks.py --validation ../validation [--jobs 4]

Writes generator_agreement.csv, closed_loop_by_seed.csv and closed_loop.csv to the validation folder.
"""
import os, sys, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dt_experiment as dt

SCEN = [s[0] for s in dt.SETTINGS + dt.HELDOUT]
LOOP = ['joint10', 'joint20', 'joint30', 'joint40']
RULES = {'exact': 'C0', 'repair': 'C1'}          # baseline name -> generator configuration
TEST = list(range(30))


def one_seed(seed):
    dt.set_plant()
    T = dt.gen_truth(seed); orc = dt.run_sim(T, oracle=True)
    link, loop = [], []
    ref = dt.dec_metrics(T, orc)['tard']
    for name in SCEN:
        P = dt.make_plan(T, seed, name)
        for rule, cfg in RULES.items():
            _, info = dt.features(T, orc, P, cfg)
            link.append(dict(scenario=name, seed=seed, rule=rule, recall=info['recall'],
                             precision=info['precision'], typo_fixed=info['typo_fixed']))
        if name in LOOP:
            loop.append(dict(scenario=name, seed=seed, clean_reference=ref,
                             naive_merge=dt.dec_metrics(T, dt.run_sim(T, P, 'C0'))['tard'],
                             data_layer=dt.dec_metrics(T, dt.run_sim(T, P, 'C3'))['tard']))
    return link, loop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--validation', default='../validation'); ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    link, loop = [], []
    with Pool(a.jobs) as pool:
        for i, (x, y) in enumerate(pool.imap(one_seed, TEST, chunksize=1)):
            link += x; loop += y
            print('seed', i, 'done', flush=True)
    g = pd.DataFrame(link)
    b = pd.read_csv(os.path.join(a.validation, 'baselines_by_seed.csv'))
    rows = []
    for rule in RULES:
        f = b[['scenario', 'seed', f'recall_{rule}', f'precision_{rule}', f'typo_fixed_{rule}']]
        f.columns = ['scenario', 'seed', 'recall_files', 'precision_files', 'typo_fixed_files']
        m = g[g.rule == rule].merge(f, on=['scenario', 'seed'], validate='one_to_one')
        assert len(m) == len(SCEN) * len(TEST)
        for k in ('recall', 'precision', 'typo_fixed'):
            m['d_' + k] = (m[k] - m[k + '_files']).abs()
        for sc, x in m.groupby('scenario', sort=False):
            rows.append(dict(scenario=sc, rule=rule, seeds=len(x), recall_generator=x.recall.mean(), recall_files=x.recall_files.mean(),
                             max_diff_recall=x.d_recall.max(), max_diff_precision=x.d_precision.max(),
                             max_diff_typo_fixed=x.d_typo_fixed.max()))
    agree = pd.DataFrame(rows)
    agree.round(6).to_csv(os.path.join(a.validation, 'generator_agreement.csv'), index=False)
    worst = float(np.nanmax(agree[['max_diff_recall', 'max_diff_precision', 'max_diff_typo_fixed']].to_numpy()))
    lp = pd.DataFrame(loop)
    lp.round(4).to_csv(os.path.join(a.validation, 'closed_loop_by_seed.csv'), index=False)
    mean = lp.drop(columns='seed').groupby('scenario', sort=False).mean()
    # paired differences over the test seeds: every rule runs on the same physical histories
    T975 = 2.045                                     # t quantile, 29 degrees of freedom (30 test seeds)
    for name, x, y in (('naive_vs_ref', 'naive_merge', 'clean_reference'), ('layer_vs_ref', 'data_layer', 'clean_reference'),
                       ('naive_vs_layer', 'naive_merge', 'data_layer')):
        d = (lp[x] - lp[y]).groupby(lp.scenario, sort=False)
        mean[name] = d.mean(); mean[name + '_ci95'] = T975 * d.std(ddof=1) / np.sqrt(d.count())
    mean.round(4).to_csv(os.path.join(a.validation, 'closed_loop.csv'))
    print(f'largest difference between generator and released files: {worst:.6f}')
    print(mean.round(3).to_string())


if __name__ == '__main__':
    main()
