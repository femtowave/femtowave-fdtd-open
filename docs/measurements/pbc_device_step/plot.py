"""Reproduce figures from the unmodified P27 timing JSON files."""
import json
from pathlib import Path
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
single = json.loads((root / 'single.json').read_text())
four = json.loads((root / 'four.json').read_text())
cases = [('1 GPU / graph / 40 nm', single['40']),
         ('1 GPU / graph / 20 nm', single['20'])]
cases += [(f'4 GPUs / {"graph" if g else "direct"} / {dx} nm', four[f'g{g}_dx{dx}'])
          for g in (0, 1) for dx in (40, 20)]
fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
colors = ['#637381', '#919ca6', '#c7a75a', '#4255a1', '#14806b']
for ax, (label, item) in zip(axes.flat, cases):
    for i, mode in enumerate(('ctrl_a', 'ctrl_b', 'main', 'off', 'on')):
        values = item['wall_s'][mode]
        ax.scatter([i + (j-(len(values)-1)/2)*.055 for j in range(len(values))],
                   values, s=27, color=colors[i])
        ax.plot([i-.19, i+.19], [min(values)]*2, color=colors[i], linewidth=2)
    ax.set_xticks(range(5), ['Control A', 'Control B', 'Main', 'Opt-out', 'Opt-in'], rotation=20)
    ax.set_ylabel('Whole-process wall time (s)')
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', alpha=.2)
    ax.set_title(label + '\n' + ('PASS' if item['speed_gate'] else 'NOT PASSED') +
                 f" | paired wins {item['wins']}/5")
fig.suptitle('P27: all measured configurations; dots = individual runs, bars = minima\n'
             'Same-binary controls retained; only 4-GPU graph / 20 nm passes the frozen speed gate', fontsize=13)
fig.savefig(root / 'all_configurations.png', dpi=170)
plt.close(fig)

item = four['g1_dx20']
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
for ax, title, values in (
    (axes[0], 'Whole-process wall time', item['wall_s']),
    (axes[1], 'Core time loop', {m: [row[1] for row in rows]
                               for m, rows in item['wall_splits'].items()})):
    for i in range(5):
        ax.plot([0, 1], [values['main'][i], values['on'][i]], '-o', alpha=.65)
    ax.set_xticks([0, 1], ['Main', 'Device counter'])
    ax.set_xlim(-.3, 1.3)
    ax.set_ylabel('Seconds')
    ax.grid(axis='y', alpha=.2)
    gain_min = 100*(1-min(values['on'])/min(values['main']))
    gain_med = 100*(1-st.median(values['on'])/st.median(values['main']))
    ax.set_title(f'{title}\nMinimum reduction {gain_min:.2f}%\nMedian reduction {gain_med:.2f}%', fontsize=11)
fig.suptitle('4 V100s / CUDA Graph / 20 nm / 500 frequencies / 2,000 steps', fontsize=12)
fig.savefig(root / 'qualified_configuration.png', dpi=170)
plt.close(fig)
