"""Figures for the comparison step. Every value is read from comparison.json or a result file."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path('/workspace/nlp_out')
FIG = Path('/downloads/nlp_project/figures')
FIG.mkdir(parents=True, exist_ok=True)

INK, INK2, TEAL, HAIR = '#251f21', '#585254', '#73a89a', '#eae9ea'
COLOR = {'tfidf': INK2, 'distilbert': TEAL, 'deberta': INK}
LABEL = {'tfidf': 'TF-IDF + logistic regression',
         'distilbert': 'DistilBERT',
         'deberta': 'DeBERTa-v3-base'}
ORDER = ['tfidf', 'distilbert', 'deberta']

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 13,
    'axes.edgecolor': HAIR,
    'axes.labelcolor': INK2,
    'text.color': INK,
    'xtick.color': INK2,
    'ytick.color': INK2,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

C = json.loads((OUT / 'comparison.json').read_text())
M = {m['model']: m for m in C['models']}


def bar_macro_f1():
    fig, ax = plt.subplots(figsize=(13, 5.7), dpi=200)
    vals = [M[m]['five_class']['macro_f1'] for m in ORDER]
    lo = [M[m]['five_class']['macro_f1'] - M[m]['five_class']['macro_f1_ci95'][0] for m in ORDER]
    hi = [M[m]['five_class']['macro_f1_ci95'][1] - M[m]['five_class']['macro_f1'] for m in ORDER]
    x = np.arange(len(ORDER))
    bars = ax.bar(x, vals, width=0.55, color=[COLOR[m] for m in ORDER])
    ax.errorbar(x, vals, yerr=[lo, hi], fmt='none', ecolor=INK, elinewidth=1.4, capsize=7, capthick=1.4)
    for xi, v in zip(x, vals):
        ax.text(xi, v / 2, f'{v:.3f}', ha='center', va='center', color='white',
                fontsize=17, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[m] for m in ORDER], fontsize=13)
    ax.set_ylim(0, 0.65)
    ax.set_ylabel('Macro F1, five classes')
    ax.axhline(0.2, color=HAIR, lw=1, ls=':')
    ax.text(-0.02, 0.615, 'Dotted line: always-5-stars classifier, macro F1 0.156',
            ha='left', va='center', fontsize=11, color=INK2)
    ax.set_title('Five-class macro F1 with 95% bootstrap intervals (39,358 test reviews)',
                 fontsize=14, loc='left', pad=14)
    ax.grid(axis='y', color=HAIR, lw=0.8)
    ax.set_axisbelow(True)
    fig.text(0.01, 0.01,
             'Source: comparison.json, built from the three result files. Error bars are the 1,000-sample bootstrap '
             'intervals stored in those files.\nDeBERTa-v3 bar comes from its stored result file and was not '
             're-verified: preds_deberta.npz was not delivered.',
             fontsize=9, color=INK2, va='bottom')
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / 'fig1_macro_f1_comparison.png', facecolor='white')
    plt.close(fig)


def bar_per_class():
    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=200)
    classes = ['1', '2', '3', '4', '5']
    x = np.arange(len(classes))
    w = 0.26
    for i, m in enumerate(ORDER):
        vals = [M[m]['five_class']['per_class_f1'][c] for c in classes]
        ax.bar(x + (i - 1) * w, vals, width=w, color=COLOR[m], label=LABEL[m])
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + 0.012, f'{v:.2f}', ha='center', va='bottom', fontsize=9.5, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{c} star' for c in classes])
    ax.set_ylabel('F1')
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, ncol=3, loc='upper left', fontsize=11)
    ax.set_title('Per-class F1, five-class view', fontsize=14, loc='left', pad=14)
    ax.grid(axis='y', color=HAIR, lw=0.8)
    ax.set_axisbelow(True)
    fig.text(0.01, 0.01, 'Source: comparison.json (per-class F1 and support from the three result files). '
                         'Support: 3,628 / 2,079 / 2,975 / 5,604 / 25,072.',
             fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / 'fig2_per_class_f1.png', facecolor='white')
    plt.close(fig)


def confusion_row():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), dpi=200)
    for ax, m in zip(axes, ORDER):
        cm = np.array(M[m]['five_class']['confusion_matrix'])
        share = cm / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(share, cmap='Greys', vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                v = cm[i, j]
                ax.text(j, i, f'{v:,}', ha='center', va='center', fontsize=9,
                        color='white' if share[i, j] > 0.55 else INK)
        ax.set_xticks(range(5)); ax.set_yticks(range(5))
        ax.set_xticklabels([1, 2, 3, 4, 5]); ax.set_yticklabels([1, 2, 3, 4, 5])
        ax.set_xlabel('predicted star'); ax.set_ylabel('true star')
        ax.set_title(f'{LABEL[m]}\nmacro F1 {M[m]["five_class"]["macro_f1"]:.3f}  ·  '
                     f'accuracy {M[m]["five_class"]["accuracy"]:.3f}', fontsize=12, loc='left')
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle('Five-class confusion matrices, counts shaded by row share', fontsize=14, x=0.01, ha='left')
    fig.text(0.01, 0.01, 'Source: comparison.json (confusion matrices from the three result files). '
                         'DeBERTa-v3 matrix is from its stored result file, not re-verified.',
             fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.10, 1, 0.92))
    fig.savefig(FIG / 'fig3_confusion_matrices_five_class.png', facecolor='white')
    plt.close(fig)


def error_categories():
    d = pd.read_csv('/workspace/afs_drive/errors_60.csv')
    counts = d['error_type'].value_counts()
    order = ['rating_text_mismatch', 'negation_or_flip', 'mixed_opinion',
             'sarcasm_or_irony', 'too_short_or_ambiguous', 'noise_or_non_english']
    counts = counts.reindex(order).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=200)
    y = np.arange(len(order))[::-1]
    ax.barh(y, counts.values, color=[TEAL if c else HAIR for c in counts.values], height=0.6)
    for yi, c in zip(y, counts.values):
        ax.text(c + 0.6, yi, f'{c}  ({c/60:.0%})', va='center', fontsize=12, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=12)
    ax.set_xlim(0, 52)
    ax.set_xlabel('errors in the 60-row sample')
    ax.set_title('Error categories, TF-IDF baseline (60 sampled errors, 12 per true star)',
                 fontsize=14, loc='left', pad=14)
    ax.grid(axis='x', color=HAIR, lw=0.8)
    ax.set_axisbelow(True)
    fig.text(0.01, 0.01,
             'Source: errors_60.csv, the only labelled error file. errors_distilbert.csv and errors_deberta.csv '
             'have an empty error_type column,\nso the same figure cannot be drawn for the two transformers. '
             'Categories as defined in error_taxonomy.md.',
             fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / 'fig4_error_categories_tfidf.png', facecolor='white')
    plt.close(fig)


def errors_4_5():
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
    shares = []
    for m in ORDER:
        cm = np.array(M[m]['five_class']['confusion_matrix'])
        shares.append((cm[3, 4] + cm[4, 3]) / (cm.sum() - np.trace(cm)))
    x = np.arange(len(ORDER))
    ax.bar(x, shares, width=0.5, color=[COLOR[m] for m in ORDER])
    for xi, v in zip(x, shares):
        ax.text(xi, v / 2, f'{v:.1%}', ha='center', va='center', color='white',
                fontsize=16, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels([LABEL[m] for m in ORDER])
    ax.set_ylim(0, 0.6)
    ax.set_ylabel('share of five-class errors')
    ax.set_title('Errors that are 4 stars read as 5, or 5 read as 4', fontsize=14, loc='left', pad=14)
    ax.grid(axis='y', color=HAIR, lw=0.8); ax.set_axisbelow(True)
    fig.text(0.01, 0.01, 'Source: comparison.json, computed from the confusion matrices in the three result files.',
             fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / 'fig5_errors_four_five.png', facecolor='white')
    plt.close(fig)


for fn in (bar_macro_f1, bar_per_class, confusion_row, error_categories, errors_4_5):
    fn()
    print('ok', fn.__name__)
