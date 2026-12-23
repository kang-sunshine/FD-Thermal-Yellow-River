#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FD-THERMAL | Figure 9 V2: spatial-inference scale sensitivity and direction consistency.

Reads previously frozen tables from the F1 ZIP. No inference is refitted or recomputed.

Directly run in VS Code on the research computer, or customize input/output:
    python Figure9_FD_THERMAL_V1.py
    python Figure9_FD_THERMAL_V1.py --zip "./FD_PAPER_FIGURE_DATA_F1.zip" --out "./Figure9_V1_Output"

Requirements: numpy, pandas, matplotlib; no geopandas, rasterio, or pyarrow.
"""
from __future__ import annotations
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[1]))
import release_config as _fd_config

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

ZIP_DEFAULT = Path(
    r'.'
    r'\outputs\FD_PAPER_FIGURE_DATA_F1\FD_PAPER_FIGURE_DATA_F1.zip'
)
ZIP_FALLBACK = Path('FD_PAPER_FIGURE_DATA_F1.zip')
ROOT = 'FD_PAPER_FIGURE_DATA_F1/'
CI_FILE = ('04_E2_C0_COMPARISON/'
           'V49_E1_E3_E2_SPATIAL_BLOCK_CI.csv')
DIRECTION_FILE = ('03_E1_E3_THERMAL_RESPONSE/'
                  'V48_SPATIAL_DIRECTION_CONSISTENCY.csv')
C = {
    'blue': '#347FAC',      # E1 cool-side primary
    'blue_light': '#96C0D7',
    'orange': '#DB825B',    # E3 positive daytime-vs-nighttime divergence
    'orange_light': '#F0BCA8',
    'teal': '#438B81',      # E2 reference contrast
    'plum': '#AD6A90',      # MIN3, a nested sensitivity sample
    'gray': '#96A6A8',
    'soft': '#EDF3F4',
    'line': '#C6D0D3',
    'ink': '#000000',
}
FAMILY_E1_E3 = 'SIMULTANEOUS95_E1_E3_MAX_STANDARDIZED_ERROR'
FAMILY_E2 = 'NOMINAL95_INDEPENDENT_E2_NOT_SIMULTANEOUS'
STAGES = [('POST4_10', '4–10 d'), ('POST11_30', '11–30 d'),
          ('POST31_60', '31–60 d')]


def configure_fonts():
    from matplotlib import font_manager
    names = {x.name for x in font_manager.fontManager.ttflist}
    font = 'Times New Roman' if 'Times New Roman' in names else 'Liberation Serif'
    plt.rcParams.update({
        'font.family': font, 'font.size': 14.5,
        'axes.titlesize': 17.3, 'axes.titleweight': 'bold',
        'axes.labelsize': 15.1, 'xtick.labelsize': 13.5,
        'ytick.labelsize': 13.2,
        'axes.labelcolor': 'black', 'text.color': 'black',
        'xtick.color': 'black', 'ytick.color': 'black',
        'axes.edgecolor': '#7A888C', 'axes.linewidth': 0.9,
        'savefig.facecolor': 'white', 'figure.facecolor': 'white',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'mathtext.fontset': 'stix',
    })
    return font


def read_frozen(zip_file):
    with zipfile.ZipFile(zip_file, 'r') as z:
        for rel in (CI_FILE, DIRECTION_FILE):
            if ROOT + rel not in z.namelist():
                raise FileNotFoundError(f'ZIP member not found: {ROOT + rel}')
        ci = pd.read_csv(io.BytesIO(z.read(ROOT + CI_FILE)), encoding='utf-8-sig')
        dire = pd.read_csv(io.BytesIO(z.read(ROOT + DIRECTION_FILE)), encoding='utf-8-sig')
    # Strictly preserve existing CI types and main estimands.
    assert len(ci) == 24, f'Expected 24 frozen block-CI rows, got {len(ci)}'
    assert len(dire) == 6, f'Expected 6 directional consistency rows, got {len(dire)}'
    assert set(ci.scale_km.astype(int).unique()) == {100, 200, 300}
    specs = [
        ('E1', 'V48_EARLY_FIXED', FAMILY_E1_E3, _fd_config.expected("primary_e1_events"), -_fd_config.expected("post1_e1_magnitude")),
        ('E3', 'V48_EARLY_FIXED', FAMILY_E1_E3, _fd_config.expected("primary_e3_events"), _fd_config.expected("post1_e3_mean")),
        ('E2', 'MAIN_COMMON_MIN1', FAMILY_E2, _fd_config.expected("primary_e2_events"), -_fd_config.expected("primary_e2_magnitude")),
        ('E2', 'MIN3', FAMILY_E2, _fd_config.expected("min3_e2_events"), -_fd_config.expected("min3_e2_magnitude")),
    ]
    table = {}
    for endpoint, analysis, interval, n_events, value in specs:
        d = ci[(ci.endpoint == endpoint) & (ci.analysis == analysis) &
               (ci.interval == interval)].sort_values('scale_km').copy()
        assert d.shape[0] == 3, (endpoint, analysis, d.shape)
        assert np.allclose(d.estimate, value, atol=1e-9)
        assert (d.n_events == n_events).all()
        assert (d.ci_low < d.estimate).all() and (d.ci_high > d.estimate).all()
        assert ((d.ci_low > 0) | (d.ci_high < 0)).all()
        table[(endpoint, analysis)] = d
    expected = {'E1': (_fd_config.expected("primary_e1_cells"), _fd_config.expected("e1_grid_expected_sign_fraction")), 'E3': (_fd_config.expected("primary_e3_cells"), _fd_config.expected("e3_grid_expected_sign_fraction"))}
    for ep, (site_count, fraction) in expected.items():
        r = dire[(dire.endpoint == ep) & (dire.phase == 'POST4_10')]
        assert len(r) == 1
        assert int(r.iloc[0].supported_sites) == site_count
        fraction_actual = (r.iloc[0].mean_negative_fraction if ep == 'E1'
                           else r.iloc[0].mean_positive_fraction)
        assert abs(fraction_actual - fraction) < 1e-5
    return table, dire


def tidy_axes(ax, xlabel='Effect (°C)'):
    ax.set_facecolor('white')
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.grid(axis='x', color='#DCE5E8', lw=0.7, zorder=0)
    ax.tick_params(axis='y', left=False, pad=7)
    ax.tick_params(axis='x', direction='out', length=3.0, pad=5)
    ax.set_xlabel(xlabel, labelpad=7)


def ci_marker(ax, x, low, high, y, col, strong=False, marker='o'):
    ax.plot([low, high], [y, y], lw=3.0 if strong else 2.3,
            c=col, zorder=4, solid_capstyle='round')
    cap = 0.14 if strong else 0.11
    ax.plot([low, low], [y-cap, y+cap], lw=1.65, color=col, zorder=4)
    ax.plot([high, high], [y-cap, y+cap], lw=1.65, color=col, zorder=4)
    ax.scatter(x, y, s=120 if strong else 87, marker=marker, facecolor=col,
               edgecolor='white', linewidth=1.2, zorder=6)


def panel_single(ax, data, title, color, xlim, ticks):
    tidy_axes(ax)
    ax.set_title(title, loc='left', pad=17)
    yy = [2, 1, 0]
    ax.axhspan(0.63, 1.37, color='#F1F5F5', zorder=0)
    estimate = float(data.iloc[0].estimate)
    ax.axvline(estimate, color=color, lw=1.1, ls=(0, (2, 3)), alpha=0.55, zorder=1)
    for y, (_, row) in zip(yy, data.iterrows()):
        ismain = row.scale_km == 200
        ci_marker(ax, row.estimate, row.ci_low, row.ci_high, y, color, ismain)
    ax.set_yticks(yy, [f'{int(s)} km' for s in data.scale_km])
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.set_ylim(-0.65, 2.75)
    ax.text(.97, .92, f'Effect = {estimate:+.2f}°C',
            transform=ax.transAxes, ha='right', va='top', fontsize=13.0,
            weight='bold')
    # E1/E3 simultaneous confidence intervals are defined in the figure caption.


def panel_e2(ax, main, min3):
    tidy_axes(ax)
    ax.set_title('(c) Reference contrast (E2)', loc='left', pad=17)
    ax.axhspan(2.5, 4.5, color='#F1F5F5', zorder=0)
    # main and MIN3 may share some events; never interpret the two means as independent.
    y_positions = [5.1, 4.3, 3.1, 2.3, 1.1, .3]
    for i, scale in enumerate((100, 200, 300)):
        a = main.loc[main.scale_km.eq(scale)].iloc[0]
        b = min3.loc[min3.scale_km.eq(scale)].iloc[0]
        posA, posB = y_positions[2*i:2*i+2]
        ci_marker(ax, a.estimate, a.ci_low, a.ci_high, posA, C['teal'], scale==200)
        ci_marker(ax, b.estimate, b.ci_low, b.ci_high, posB, C['plum'], scale==200, marker='D')
    ax.set_yticks(y_positions,
                  ['100 km  Main','100 km  MIN3','200 km  Main','200 km  MIN3',
                   '300 km  Main','300 km  MIN3'])
    ax.set_xlim(-4.4, -2.2)
    ax.set_xticks([-4.2, -3.8, -3.4, -3.0, -2.6, -2.2])
    ax.set_ylim(-.35, 5.8)
    # Sample counts belong in the figure caption.
    # E2 nominal 95% intervals are defined in the figure caption.


def panel_direction(ax, dire):
    tidy_axes(ax, xlabel='Post-recovery window')
    ax.set_title('(d) Spatial direction consistency', loc='left', pad=17)
    ax.grid(False)
    ax.yaxis.grid(True, color='#DCE5E8', linewidth=.7)
    xs=np.array([0,1,2]);
    for ep,color,metric,legend in [
        ('E1', C['blue'], 'mean_negative_fraction', 'E1  negative'),
        ('E3', C['orange'], 'mean_positive_fraction', 'E3  positive')]:
        vals=[]; counts=[]
        for phase,_ in STAGES:
            t=dire[(dire.endpoint==ep)&(dire.phase==phase)]
            assert len(t)==1
            vals.append(100 * float(t.iloc[0][metric])); counts.append(int(t.iloc[0].supported_sites))
        vals=np.array(vals)
        ax.plot(xs,vals,color=color,lw=2.5,marker='o',markersize=10.3,
                markeredgecolor='white',markeredgewidth=1.1,zorder=5,label=legend)
        for x,v in zip(xs,vals):
            dy = 3.3 if ep=='E1' else -4.3
            ax.text(x,v+dy,f'{v:.1f}%',ha='center',va='center',
                    fontsize=13.0,weight='bold',color='black')
    ax.set_ylim(73,101)
    ax.set_yticks([75,80,85,90,95,100])
    ax.set_ylabel('Supported sites (%)', labelpad=9)
    ax.set_xticks(xs, [label for _,label in STAGES])
    ax.set_xlim(-.25, 2.25)
    ax.legend(loc='lower left',bbox_to_anchor=(0.02,.02),ncol=2,
              frameon=False,fontsize=12.4,handlelength=1.6,columnspacing=1.0)
    # Each stage uses its own supported site population (described in caption).


def produce_figure(zip_path, out_dir):
    font=configure_fonts()
    table,direction=read_frozen(zip_path)
    fig=plt.figure(figsize=(13.6, 9.3),facecolor='white')
    grid=fig.add_gridspec(2,2,left=.115,right=.975,top=.945,bottom=.095,
                          wspace=.38,hspace=.45,height_ratios=[.95,1.10])
    axs=[fig.add_subplot(grid[i,j]) for i in range(2) for j in range(2)]
    panel_single(axs[0],table[('E1','V48_EARLY_FIXED')],
                 '(a) Daytime change (E1)',C['blue'],(-3.15,-2.10),
                 [-3.1,-2.9,-2.7,-2.5,-2.3,-2.1])
    panel_single(axs[1],table[('E3','V48_EARLY_FIXED')],
                 '(b) Day–night asymmetry (E3)',C['orange'],(1.62,2.78),
                 [1.6,1.8,2.0,2.2,2.4,2.6])
    panel_e2(axs[2],table[('E2','MAIN_COMMON_MIN1')],table[('E2','MIN3')])
    panel_direction(axs[3],direction)
    out_dir=Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    stem=out_dir/'Figure9_Spatial_Robustness_V2'
    for suffix,kwargs in [('.png',dict(dpi=600)),('.pdf',{}),('.svg',{})]:
        fig.savefig(str(stem)+suffix,bbox_inches='tight',pad_inches=.13,
                    facecolor='white',**kwargs)
    plt.close(fig)

    rows=[]
    for (ep,an),df in table.items():
        for _,r in df.iterrows():
            rows.append(dict(endpoint=ep,analysis=an,scale_km=int(r.scale_km),
                             interval=r.interval,estimate=float(r.estimate),
                             ci_low=float(r.ci_low),ci_high=float(r.ci_high),
                             n_events=int(r.n_events),n_sites=int(r.n_sites),
                             n_blocks=int(r.n_resampling_clusters if pd.notna(r.n_resampling_clusters)
                                          else r.n_clusters)))
    pd.DataFrame(rows).to_csv(out_dir/'Figure9_V2_PLOTTED_INTERVALS.csv',index=False)
    qc={
        'figure':'Figure9_Spatial_Robustness_V2',
        'original_zip':str(zip_path), 'font':font,
        'CI_E1_E3':'simultaneous95_joint_E1_E3_max_standardized_error',
        'CI_E2':'independent_nominal95_not_in_joint_family',
        'bootstrap_draws':1000,
        'scales_km':[100,200,300],
        'frozen_endpoint_events':{'E1':_fd_config.expected("primary_e1_events"),'E3':_fd_config.expected("primary_e3_events"),'E2_main':_fd_config.expected("primary_e2_events"),'E2_MIN3':_fd_config.expected("min3_e2_events")},
        'direction_support_definition':'fraction of stage-specific supported grid cells whose mean E1 is negative or mean E3 is positive',
        'no_new_inference':True,
        'cautions':[
            'Each map/stage uses its own supported sample; site direction proportion is descriptive.',
            'E2 MIN3 is nested, not independent, and geographically selected.',
            'Simultaneous family includes E1/E3 only; E2 intervals are nominal.',
            '95% intervals are from frozen fixed-block bootstrap; not weather-cluster inference.',
            'Main intervals remain away from zero at all 3 tested spatial scales.',
        ],
        'outputs':[str(stem)+x for x in ('.png','.pdf','.svg')]
    }
    (out_dir/'Figure9_V2_QC.json').write_text(json.dumps(qc,ensure_ascii=False,indent=2),encoding='utf-8')
    print('FIGURE 9 V2 SUCCESS:',stem)
    print(json.dumps({k:qc[k] for k in ['scales_km','frozen_endpoint_events','CI_E1_E3','CI_E2','no_new_inference']},indent=2))
    return stem


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--zip',dest='zip_path',default=None,help='Path to the F1 ZIP file')
    ap.add_argument('--out',default=None,help='Output directory')
    args=ap.parse_args()
    zip_path=Path(args.zip_path) if args.zip_path else (ZIP_DEFAULT if ZIP_DEFAULT.exists() else ZIP_FALLBACK)
    if not zip_path.is_file():
        ap.error('Cannot find F1 ZIP; pass --zip "full_path_to_F1.zip"')
    out_dir=Path(args.out) if args.out else Path(__file__).resolve().parent/'Figure9_V2_Output'
    produce_figure(zip_path,out_dir)

if __name__=='__main__':
    main()
