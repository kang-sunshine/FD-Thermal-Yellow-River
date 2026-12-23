#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 6 V4 | Matched daytime and nighttime thermal components.

This revision keeps the locked data, cohort definitions, and scientific
structure of V3, but redraws panels (a) and (c) to remove the misleading
errorbar-marker artifacts created by capped error bars overlapping the circles.

Key V4 display changes:
  * Panel (a): redraw as a clean dumbbell plot.
    - solid circles for daytime and nighttime point estimates
    - uncapped nominal 95% CI horizontal whiskers behind circles
    - gray connector directly joins the two point-estimate centers
  * Panel (c): redraw Terra/Aqua E3 asymmetry as clean paired estimates.
    - solid circles for Terra and Aqua point estimates
    - uncapped nominal 95% CI whiskers behind circles
    - no within-row connector, because Terra/Aqua strata have overlapping but
      non-identical event support and should not imply strict one-to-one pairing
  * Custom marker-only legends so the legend no longer inherits errorbar caps.

Scientific constraints remain unchanged:
  * Day/night are paired within each event/satellite/physical day (E3 cohort).
  * Three recovery windows have DIFFERENT eligible cohorts.
  * Component & satellite nominal 95% CIs are frozen grid-site cluster CIs.
  * Terra/Aqua strata have overlapping but non-identical event support.
  * Night LST support includes conditional QC recovery; not strict native-only QC.
  * No refitting, resampling, or image smoothing.
"""
from __future__ import annotations
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[1]))
import release_config as _fd_config

import argparse
import io
import json
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

DEFAULT_ZIP = Path('./outputs/FD_PAPER_FIGURE_DATA_F1/FD_PAPER_FIGURE_DATA_F1.zip')
DEFAULT_OUT = Path(__file__).resolve().parent / 'Figure6_V4_Output'
PFX = 'FD_PAPER_FIGURE_DATA_F1/'
ROOT = '03_E1_E3_THERMAL_RESPONSE/'
COMP = ROOT + 'V48_PAIRED_COMPONENT_ESTIMATES.csv'
MAIN = ROOT + 'V48_MAIN_EFFECT_ESTIMATES.csv'
SENSOR = ROOT + 'V48_SATELLITE_STRATIFIED_RESULTS.csv'
PHASES = ['POST4_10', 'POST11_30', 'POST31_60']
LABELS = ['4–10 d', '11–30 d', '31–60 d']
DAY = '#377FBC'
NIGHT = '#DD7B54'
E3 = '#338B7E'
AQUA = '#8C74B8'
TERRA = '#4A8577'
INK = '#000000'
GRID = '#DDE4E6'
CONNECT = '#B8C5CA'


def font_style():
    fonts = {x.name for x in font_manager.fontManager.ttflist}
    family = 'Times New Roman' if 'Times New Roman' in fonts else 'Liberation Serif'
    if family != 'Times New Roman':
        warnings.warn('Times New Roman not installed in this renderer; Windows will use Times New Roman.')
    plt.rcParams.update({
        'font.family': family, 'font.size': 15.4,
        'axes.titlesize': 18.2, 'axes.titleweight': 'bold',
        'axes.labelsize': 15.2, 'xtick.labelsize': 14.0, 'ytick.labelsize': 14.0,
        'text.color': INK, 'axes.labelcolor': INK, 'axes.titlecolor': INK,
        'xtick.color': INK, 'ytick.color': INK,
        'axes.edgecolor': '#C6D0D2', 'axes.linewidth': 0.8,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white',
        'axes.facecolor': 'white', 'grid.color': GRID, 'grid.linewidth': 0.8,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'axes.unicode_minus': False,
    })
    return family


def read_csv(z, name):
    key = PFX + name
    if key not in z.namelist():
        raise FileNotFoundError(f'Missing locked F1 source: {key}')
    return pd.read_csv(io.BytesIO(z.read(key)), encoding='utf-8-sig')


def prepare(z):
    paired = read_csv(z, COMP)
    main = read_csv(z, MAIN)
    sat = read_csv(z, SENSOR)
    comp, endpoint, sensors = {}, {}, {}
    for phase in PHASES:
        for kind in ['paired_day_change', 'paired_night_change']:
            rec = paired[(paired.phase == phase) & (paired.component == kind)]
            if len(rec) != 1:
                raise AssertionError(f'Missing/duplicate {phase}, {kind}')
            comp[(phase, kind)] = rec.iloc[0]
        n1 = int(comp[(phase, 'paired_day_change')].n_events)
        n2 = int(comp[(phase, 'paired_night_change')].n_events)
        if n1 != n2:
            raise AssertionError('Paired day/night sample differs')
        rec = main[(main.endpoint == 'E3') & (main.phase == phase)]
        if len(rec) != 1 or n1 != int(rec.iloc[0].n_events):
            raise AssertionError('E3/main cohort mismatch')
        endpoint[phase] = rec.iloc[0]
        a = float(comp[(phase, 'paired_night_change')].estimate)
        b = float(comp[(phase, 'paired_day_change')].estimate)
        c = float(rec.iloc[0].estimate)
        if not np.isclose(a - b, c, atol=1e-5, rtol=0):
            raise AssertionError(f'NIGHT - DAY is not frozen E3 for {phase}: {a-b}, {c}')
        for source in ['TERRA', 'AQUA']:
            s = sat[(sat.source == source) & (sat.endpoint == 'E3') & (sat.phase == phase)]
            if len(s) != 1:
                raise AssertionError(f'Missing satellite {source}, {phase}')
            sensors[(phase, source)] = s.iloc[0]
    early = comp[('POST4_10', 'paired_day_change')]
    assert int(early.n_events) == _fd_config.expected("primary_e3_events") and int(early.n_sites) == _fd_config.expected("primary_e3_cells")
    assert abs(float(early.estimate) + _fd_config.expected("post1_e3_day_magnitude")) < 1e-4
    assert abs(float(comp[('POST4_10', 'paired_night_change')].estimate) + _fd_config.expected("post1_e3_night_magnitude")) < 1e-4
    assert abs(float(endpoint['POST4_10'].estimate) - _fd_config.expected("post1_e3_mean_rounded_checkpoint")) < 1e-4
    return comp, endpoint, sensors


def frame(ax, axis='x'):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, alpha=0.8, linestyle='-', zorder=0)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(length=3.6, pad=5)


def phase_bands(ax, rows=(2, 1, 0), alpha=1):
    for yy in rows:
        ax.axhspan(yy - 0.39, yy + 0.39, color='#F5F8F8', alpha=alpha, lw=0, zorder=0)


def draw_ci_point(ax, x, y, lo, hi, color, ms=14.0, lw=2.2, z_line=3, z_mark=6):
    """Draw uncapped horizontal CI whisker plus clean filled circle."""
    ax.hlines(y, lo, hi, color=color, lw=lw, zorder=z_line)
    ax.scatter([x], [y], s=ms**2, color=color, edgecolor='white', linewidth=1.2, zorder=z_mark)


def marker_handle(color, label, ms=10.5):
    return Line2D([0], [0], marker='o', lw=0, markersize=ms,
                  markerfacecolor=color, markeredgecolor='white',
                  markeredgewidth=1.1, color=color, label=label)


def panel_a(ax, comp, endpoint):
    y = np.array([2., 1., 0.])
    off = 0.14
    phase_bands(ax)

    # Connector joins the paired day/night point-estimate centers only.
    for phase, yy in zip(PHASES, y):
        dv = float(comp[(phase, 'paired_day_change')].estimate)
        nv = float(comp[(phase, 'paired_night_change')].estimate)
        ax.plot([dv, nv], [yy, yy], color=CONNECT, lw=3.6, solid_capstyle='round', zorder=2)

    specs = [
        ('paired_day_change', DAY, +off, 'Daytime change'),
        ('paired_night_change', NIGHT, -off, 'Nighttime change'),
    ]
    for kind, color, delta, _label in specs:
        vals = np.array([float(comp[(p, kind)].estimate) for p in PHASES])
        lo = np.array([float(comp[(p, kind)].ci_low) for p in PHASES])
        hi = np.array([float(comp[(p, kind)].ci_high) for p in PHASES])
        ypos = y + delta
        for xx, yy, ll, hh in zip(vals, ypos, lo, hi):
            draw_ci_point(ax, xx, yy, ll, hh, color, ms=13.2)
            if kind == 'paired_day_change':
                ax.text(xx - 0.10, yy, f'{xx:+.2f}', ha='right', va='center',
                        fontsize=14.0, fontweight='bold', color=INK, zorder=7)
            else:
                ax.text(xx + 0.12, yy, f'{xx:+.2f}', ha='left', va='center',
                        fontsize=14.0, fontweight='bold', color=INK, zorder=7)

    ax.axvline(0, color='#9BA7AC', lw=1.3, ls=(0, (4, 3)), zorder=1)
    ax.set_xlim(-3.65, 2.24)
    ax.set_ylim(-0.52, 2.85)
    ax.set_yticks(y, LABELS)
    ax.set_xlabel('Change in LST anomaly (°C)', labelpad=9)
    ax.set_title('(a) Matched day and night changes', loc='left', pad=12)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    frame(ax, 'x')
    ax.legend(handles=[marker_handle(DAY, 'Daytime change'), marker_handle(NIGHT, 'Nighttime change')],
              loc='upper left', bbox_to_anchor=(0.012, 0.985), ncol=2,
              frameon=False, fontsize=13.1, columnspacing=0.95,
              handlelength=0.9, handletextpad=0.45, labelspacing=0.25)

    for phase, yy in zip(PHASES, y):
        e = endpoint[phase]
        ax.text(2.07, yy + 0.15, f'E3 {float(e.estimate):+.2f}°C',
                ha='right', va='center', fontsize=14.0, fontweight='bold', color=INK)
        ax.text(2.07, yy - 0.15, f'n = {int(e.n_events):,}',
                ha='right', va='center', fontsize=13.0, color=INK)


def panel_b(ax, comp, endpoint):
    y = np.array([2., 1., 0.])
    phase_bands(ax)
    schemes = [('Daytime cooling', DAY, .19), ('Nighttime cooling', NIGHT, 0),
               ('Positive E3', E3, -.19)]
    for legend, color, offset in schemes:
        values = []
        for phase in PHASES:
            if legend == 'Daytime cooling':
                v = comp[(phase, 'paired_day_change')].event_fraction_negative
            elif legend == 'Nighttime cooling':
                v = comp[(phase, 'paired_night_change')].event_fraction_negative
            else:
                v = endpoint[phase].event_fraction_positive
            values.append(100 * float(v))
        for x, yy in zip(values, y + offset):
            ax.scatter(x, yy, s=135, color=color, edgecolor='white', linewidth=1.1, zorder=6)
            ax.text(x + 1.1, yy, f'{x:.0f}%', ha='left', va='center', fontsize=13.1, color=INK, zorder=7)
    ax.set_xlim(38, 91)
    ax.set_xticks([40, 50, 60, 70, 80, 90])
    ax.set_xlabel('Share of matched events (%)', labelpad=8)
    ax.set_yticks(y, LABELS)
    ax.set_ylim(-0.50, 2.89)
    ax.set_title('(b) Event-level response directions', loc='left', pad=12)
    frame(ax, 'x')
    handles = [marker_handle(color, name, ms=9.7) for name, color, _ in schemes]
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.015, 0.99),
              ncol=2, fontsize=12.1, frameon=False,
              columnspacing=0.65, handletextpad=0.3, handlelength=0.8,
              borderaxespad=0.0, labelspacing=0.1)


def panel_c(ax, sensors):
    y = np.array([2., 1., 0.])
    phase_bands(ax)

    specs = [('TERRA', TERRA, +0.14, 'Terra'), ('AQUA', AQUA, -0.14, 'Aqua')]
    for source, color, offset, _lab in specs:
        vals = np.array([float(sensors[(p, source)].estimate) for p in PHASES])
        lo = np.array([float(sensors[(p, source)].ci_low) for p in PHASES])
        hi = np.array([float(sensors[(p, source)].ci_high) for p in PHASES])
        ypos = y + offset
        for xx, yy, ll, hh in zip(vals, ypos, lo, hi):
            draw_ci_point(ax, xx, yy, ll, hh, color, ms=12.8, lw=2.1)
            if source == 'TERRA':
                ax.text(xx - 0.08, yy, f'{xx:.2f}', ha='right', va='center',
                        color=INK, fontsize=13.4, fontweight='bold', zorder=7)
            else:
                ax.text(xx + 0.08, yy, f'{xx:.2f}', ha='left', va='center',
                        color=INK, fontsize=13.4, fontweight='bold', zorder=7)

    ax.set_ylim(-0.50, 2.88)
    ax.set_xlim(0.45, 3.03)
    ax.set_yticks(y, LABELS)
    ax.xaxis.set_major_locator(MultipleLocator(.5))
    ax.set_xlabel('Night − day change, E3 (°C)', labelpad=8)
    ax.set_title('(c) Satellite-specific asymmetry', loc='left', pad=12)
    frame(ax, 'x')
    ax.legend(handles=[marker_handle(TERRA, 'Terra'), marker_handle(AQUA, 'Aqua')],
              loc='upper left', bbox_to_anchor=(0.025, 0.985), ncol=2,
              fontsize=13.1, frameon=False, handlelength=0.9,
              handletextpad=0.45, columnspacing=1.25, labelspacing=0.25)


def draw(zip_path, out):
    font = font_style()
    with zipfile.ZipFile(zip_path, 'r') as z:
        bad = z.testzip()
        if bad:
            raise RuntimeError(f'F1 ZIP CRC failed: {bad}')
        comp, endpoint, sensors = prepare(z)
    fig = plt.figure(figsize=(13.4, 7.2))
    gs = fig.add_gridspec(2, 2, left=.075, right=.974, top=.927, bottom=.145,
                          width_ratios=[1.26, 1], hspace=.50, wspace=.28)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])
    panel_a(ax_a, comp, endpoint)
    panel_b(ax_b, comp, endpoint)
    panel_c(ax_c, sensors)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / 'Figure6_Matched_DayNight_Components_V4'
    fig.savefig(str(stem) + '.png', dpi=600, bbox_inches='tight', pad_inches=.16)
    fig.savefig(str(stem) + '.pdf', bbox_inches='tight', pad_inches=.16)
    fig.savefig(str(stem) + '.svg', bbox_inches='tight', pad_inches=.16)
    plt.close(fig)

    qc = {
        'source_zip': str(zip_path),
        'plot_version': 'V4',
        'font_used': font,
        'display_revision': {
            'panel_a_style': 'dumbbell with uncapped CI whiskers and clean solid circles',
            'panel_c_style': 'uncapped CI whiskers with clean solid circles; no Terra-Aqua connector',
            'legends': 'custom marker-only handles',
            'data_changed': False,
        },
        'phases': {},
        'intervals': 'V48 frozen grid-site cluster nominal 95% for paired components and satellite strata; no new inference',
        'stage_cohorts_vary': True,
        'terra_aqua_cohorts_overlap': True,
        'nighttime_qc': 'conditional recovery, not strict native-only QC',
        'outputs': [str(stem) + ext for ext in ('.png', '.pdf', '.svg')],
    }
    for phase in PHASES:
        d = comp[(phase, 'paired_day_change')]
        n = comp[(phase, 'paired_night_change')]
        e = endpoint[phase]
        qc['phases'][phase] = {
            'n_events': int(e.n_events),
            'n_sites': int(e.n_sites),
            'paired_day_change_C': float(d.estimate),
            'paired_night_change_C': float(n.estimate),
            'night_minus_day_E3_C': float(e.estimate),
            'E3_identity_error': float(float(n.estimate) - float(d.estimate) - float(e.estimate)),
            'day_cooling_event_fraction': float(d.event_fraction_negative),
            'night_cooling_event_fraction': float(n.event_fraction_negative),
            'positive_E3_event_fraction': float(e.event_fraction_positive),
            'terra_E3_C': float(sensors[(phase, 'TERRA')].estimate),
            'aqua_E3_C': float(sensors[(phase, 'AQUA')].estimate),
        }
    (out / 'Figure6_V4_QC.json').write_text(json.dumps(qc, indent=2, ensure_ascii=False), encoding='utf-8')
    print('FIGURE 6 V4 SUCCESS:', stem)
    print(json.dumps(qc, indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description='Figure 6 | matched day and night thermal responses')
    p.add_argument('--zip', type=Path, default=DEFAULT_ZIP, help='F1 ZIP location')
    p.add_argument('--out', type=Path, default=DEFAULT_OUT, help='Output directory')
    args = p.parse_args()
    zip_path = args.zip
    if not zip_path.exists() and Path('FD_PAPER_FIGURE_DATA_F1.zip').exists():
        zip_path = Path('FD_PAPER_FIGURE_DATA_F1.zip')
    if not zip_path.is_file():
        raise FileNotFoundError(f'F1 ZIP not found: {zip_path}')
    draw(zip_path, args.out)


if __name__ == '__main__':
    main()
