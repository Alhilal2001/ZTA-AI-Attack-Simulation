import json, os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mt_common import load, mci
FIG = '/tmp/zta/paper/figures'
C = {'blue': '#0072B2', 'orange': '#E69F00', 'green': '#009E73', 'red': '#D55E00', 'purple': '#CC79A7', 'sky': '#56B4E9', 'grey': '#666666', 'yellow': '#F0E442'}
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 200, 'font.family': 'DejaVu Sans'})
def save(fig, name): fig.savefig(f'{FIG}/{name}.png', dpi=200, bbox_inches='tight'); plt.close(fig); print('saved', name)
def ms(v):
    r = mci(v); return (r[0], r[1] if r[2] > 1 else 0) if r else (np.nan, 0)
