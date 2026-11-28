"""Figures of the CrossSysMfg data descriptor. Reads the validation outputs only.

  python make_figures.py --validation ../validation --out ../figures
"""
import os, argparse
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

_ap = argparse.ArgumentParser(); _ap.add_argument('--validation', default='../validation'); _ap.add_argument('--out', default='../figures')
_a = _ap.parse_args(); os.makedirs(_a.out, exist_ok=True)

BLUE, ORANGE, AQUA, VIOLET = '#2a78d6', '#eb6834', '#1baf7a', '#6250d6'
INK, MUTED, PALE, EDGE = '#0b0b0b', '#52514e', '#cde2fb', '#184f95'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.6, 'savefig.dpi': 600})
V = _a.validation.rstrip('/') + '/'
b = pd.read_csv(V + 'baselines.csv').set_index('scenario'); fr = pd.read_csv(V + 'fault_rates.csv').set_index('scenario')


def save(fig, name):
    fig.savefig(os.path.join(_a.out, name + '.png'), bbox_inches='tight', pad_inches=0.04); fig.savefig(os.path.join(_a.out, name + '.pdf'), bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)


# ---- Figure 1: how the dataset is generated
fig, ax = plt.subplots(figsize=(7.0, 3.1)); ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis('off')


def group(x, w, title):
    ax.add_patch(FancyBboxPatch((x, 1), w, 40, boxstyle='round,pad=0,rounding_size=1.2', fc='white', ec=EDGE, lw=0.9))
    ax.add_patch(FancyBboxPatch((x, 35), w, 6, boxstyle='round,pad=0,rounding_size=1.2', fc=PALE, ec=EDGE, lw=0.9))
    ax.text(x + w / 2, 38, title, ha='center', va='center', fontsize=7.6, fontweight='bold', color=INK)


def item(x, w, y, h, head, body=None):
    ax.add_patch(FancyBboxPatch((x + 1.2, y), w - 2.4, h, boxstyle='round,pad=0,rounding_size=0.8', fc='#f6f9fe', ec=BLUE, lw=0.7))
    if body:
        ax.text(x + w / 2, y + h - 2.1, head, ha='center', va='center', fontsize=7.0, fontweight='bold', color=INK)
        ax.text(x + w / 2, y + (h - 3.4) / 2, body, ha='center', va='center', fontsize=6.3, color=MUTED, linespacing=1.15)
    else:
        ax.text(x + w / 2, y + h / 2, head, ha='center', va='center', fontsize=7.0, fontweight='bold', color=INK)


def arrow(x0, x1, y=21):
    ax.annotate('', xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle='-|>', lw=1.0, color=EDGE, mutation_scale=9))


group(0.5, 18, 'Simulated plant')
item(0.5, 18, 26.5, 6.5, 'Stage 1', '3 machines'); item(0.5, 18, 17.5, 6.5, 'Inspection', '15% fail'); item(0.5, 18, 8.5, 6.5, 'Stage 2', '3 machines')
for y in (26.5, 17.5):
    ax.annotate('', xy=(9.5, y - 2.5), xytext=(9.5, y), arrowprops=dict(arrowstyle='-|>', lw=0.8, color=EDGE, mutation_scale=7))
ax.text(9.5, 4.3, '1,500 jobs per seed\none history per seed', ha='center', va='center', fontsize=6.3, color=MUTED, linespacing=1.15)
group(23, 24, 'Source systems')
item(23, 24, 26.2, 7.6, 'ERP', 'release: due date,\nstandard times'); item(23, 24, 17.7, 7.6, 'MES', 'arrival, stage-1 start,\nstage-1 finish')
item(23, 24, 10.2, 6.6, 'QMS', 'inspection result'); item(23, 24, 1.9, 7.4, 'Controller', 'cycle start,\nreference clock')
group(51.5, 24, 'Fault injection')
item(51.5, 24, 25.6, 8.2, 'Identifier', 'format variant,\ntypo, lost'); item(51.5, 24, 15.6, 8.8, 'Timing', 'clock offset, jitter,\nlatency')
item(51.5, 24, 5.6, 8.8, 'Value', 'due date, standard time,\ninspection result')
ax.text(63.5, 3.2, '27 scenarios', ha='center', va='center', fontsize=6.3, color=MUTED)
group(80, 19.5, 'Released files')
item(80, 19.5, 26.5, 6.5, 'records/', 'as delivered'); item(80, 19.5, 17.5, 6.5, 'labels/', 'fault per record'); item(80, 19.5, 8.5, 6.5, 'truth/', 'jobs and schedule')
ax.text(89.75, 4.3, 'scenarios, clocks,\nsplits', ha='center', va='center', fontsize=6.3, color=MUTED, linespacing=1.15)
arrow(18.7, 22.8); arrow(47.2, 51.3); arrow(75.7, 79.8)
save(fig, 'Figure_1')

# ---- Figure 2: realised against designed fault rates
pairs = [('id_any_nominal', 'id_any'), ('value_error_ERP_nominal', 'due_error_ERP'), ('value_error_ERP_nominal', 'std_error_ERP'),
         ('value_error_MES_nominal', 'due_error_MES'), ('value_error_MES_nominal', 'std_error_MES'),
         ('result_fault_nominal', 'result_flipped'), ('result_fault_nominal', 'result_undelivered')]
x = np.concatenate([fr[a].to_numpy() for a, _ in pairs]); y = np.concatenate([fr[c].to_numpy() for _, c in pairs])
dev = float(np.abs(x - y).max())
fig, ax = plt.subplots(figsize=(3.4, 3.2))
ax.plot([0, 0.45], [0, 0.45], color=MUTED, lw=0.8, zorder=1)
ax.scatter(x * 100, y * 100, s=16, color=BLUE, edgecolor='white', linewidth=0.6, zorder=2)
ax.plot([0, 45], [0, 45], color=MUTED, lw=0.8, zorder=1)
ax.set_xlim(-2, 45); ax.set_ylim(-2, 45); ax.set_aspect('equal'); ax.set_xticks(range(0, 50, 10)); ax.set_yticks(range(0, 50, 10))
ax.set_xlabel('Designed fault rate (%)'); ax.set_ylabel('Realised fault rate (%)')
ax.text(2, 41, f'{len(x)} scenario and fault-type pairs\nlargest gap {dev * 100:.1f} points', fontsize=7, color=INK, va='top')
save(fig, 'Figure_2')

# ---- Figure 3: two baseline views
lv = [0, 10, 20, 30, 40]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw=dict(wspace=0.72))
ax = axs[0]; sc = ['clean'] + [f'sem{l}' for l in lv[1:]]
for col, lab, c, mk, dy, ls in (('recall_exact', 'Exact match', ORANGE, 'o', 0, '-'), ('recall_normalise', 'Normalised', AQUA, 's', 0, '-'),
                               ('recall_repair', 'Normalised\n+ repair', BLUE, 'D', 0, '-'), ('recall_time', 'Time only', MUTED, 'v', 0, '--'),
                               ('recall_combined', 'Repair + time', EDGE, '^', 1.5, '-')):
    v = b.loc[sc, col].to_numpy() * 100
    ax.plot(lv, v, color=c, lw=2, ls=ls, marker=mk, ms=5, mec='white', mew=0.8, clip_on=False)
    ax.text(41.5, v[-1] + dy, lab, color=INK, fontsize=7, va='center', linespacing=1.0)
ax.set_xlim(-1, 40); ax.set_ylim(55, 101); ax.set_xticks(lv); ax.set_xlabel('Records with an identifier fault (%)'); ax.set_ylabel('Records linked to the right job (%)')
ax.set_title('(a) Record linkage', loc='left', fontsize=8, fontweight='bold', color=INK)
ax = axs[1]; sc = ['clean'] + [f'rel{l}' for l in lv[1:]]
for col, lab, c, mk in (('due_ok_ERP', 'ERP copy', VIOLET, 'o'), ('due_ok_MES', 'MES copy', BLUE, 'D'), ('recon_due_ok', 'Reconciled', AQUA, 's')):
    v = b.loc[sc, col].to_numpy() * 100
    ax.plot(lv, v, color=c, lw=2, marker=mk, ms=5, mec='white', mew=0.8, clip_on=False)
    ax.text(41.5, v[-1], lab, color=INK, fontsize=7, va='center')
ax.set_xlim(-1, 40); ax.set_ylim(55, 101); ax.set_xticks(lv); ax.set_xlabel('Value-fault level (%)'); ax.set_ylabel('Due dates within 5 min of truth (%)')
ax.set_title('(b) Due dates by source and reconciled', loc='left', fontsize=8, fontweight='bold', color=INK)
save(fig, 'Figure_3')
print('max deviation', round(dev, 4), 'pairs', len(x))
