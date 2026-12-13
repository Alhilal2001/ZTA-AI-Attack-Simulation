import json, collections, numpy as np, os
from scipy import stats
R = '/tmp/zta/results'; OUT = '/tmp/zta/paper/tables'
def load(name):
    p = f'{R}/{name}.jsonl'
    rows = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
    if name == 'x1_indist': rows = [r for r in rows if r['seed'] <= 5]   # the paper reports five seeds (seeds 6-8 of the random protocol were incomplete and are excluded)
    return rows
def mci(v, nd=2):
    v = np.asarray([x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))], float)
    if len(v) == 0: return None
    m = v.mean(); h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float('nan')
    return m, h, len(v)
def fmt(v, nd=2, ci=True):
    r = mci(v)
    if r is None: return '--'
    m, h, n = r
    return f'{m:.{nd}f}' + (f'\\,$\\pm$\\,{h:.{nd}f}' if ci and n > 1 else '')
def num(v, nd=2):
    r = mci(v); return '--' if r is None else f'{r[0]:.{nd}f}'
class Macros:
    def __init__(s): s.d = {}
    def add(s, name, val): s.d[name] = val
    def write(s, path):
        with open(path, 'w') as f:
            for k, v in sorted(s.d.items()): f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
def write(name, text):
    open(f'{OUT}/{name}.tex', 'w').write(text)
def booktab(cols, rows, header, align=None, caption_fn=None):
    a = align or ('l' + 'c' * (cols - 1))
    s = '{\\footnotesize\\setlength{\\tabcolsep}{3pt}\\renewcommand{\\arraystretch}{1.1}\n\\begin{tabular}{' + a + '}\n\\toprule\n' + ' & '.join(header) + ' \\\\ \\midrule\n'
    for r in rows: s += ' & '.join(r) + ' \\\\\n' if r != 'MID' else '\\midrule\n'
    return s + '\\bottomrule\n\\end{tabular}}\n'
