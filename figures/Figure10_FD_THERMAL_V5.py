#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 10 V5 — Antecedent hydroclimatic conditioning of E1/E3 (GAMM).

Original frozen data: F1 ZIP, V4.10 GAMM outputs. No model refitting.
Default Windows paths are set so VS Code's Run works without CLI arguments.

Run:
    python Figure10_FD_THERMAL_V4.py
    python Figure10_FD_THERMAL_V4.py --zip "./FD_PAPER_FIGURE_DATA_F1.zip"
    python Figure10_FD_THERMAL_V4.py --root "./FD_PAPER_FIGURE_DATA_F1"

Dependencies: numpy, pandas, matplotlib. No shapefile or parquet dependency.
V4: identical V3 axes and original 12x12 supported-cell values.
Unsupported cells are solid light gray (no hatch, no interpolation).
No interpolation, smoothing or extrapolation is performed.
Notes: Smooths are conditional effects relative to a reference value, not
absolute endpoint effects. Smooth 95% bands are pointwise block-sandwich CIs.
Interaction maps represent four-corner contrasts against marginal medians,
not causal response surfaces or unconditional temperature changes.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

DEFAULT_ZIP = Path('./outputs/FD_PAPER_FIGURE_DATA_F1/FD_PAPER_FIGURE_DATA_F1.zip')
DEFAULT_OUT = Path(__file__).resolve().parent / 'Figure10_V5_Output'
PREFIX = 'FD_PAPER_FIGURE_DATA_F1/'
DIR = '05_GAMM_AND_MODEL_VALIDATION/'
S_FILE = DIR + 'V410_GAMM_SMOOTH_EFFECTS.csv'
I_FILE = DIR + 'V410_GAMM_INTERACTIONS.csv'
C_FILE = DIR + 'V410_GAMM_IQR_INTERACTION_CONTRASTS.csv'
N_FILE = DIR + 'V410_GAMM_NONLINEARITY_CONTRASTS.csv'
M_FILE = DIR + 'V410_GAMM_MODEL_SUMMARY.csv'

PALETTE = {
    'blue': '#347BA9', 'teal': '#378E8B', 'orange': '#E08052',
    'dark_orange': '#CA654C', 'text': '#000000', 'grid': '#DFE5E6',
    'zero': '#4F5D65', 'missing': '#E9ECED', 'band_blue': '#D2E7EE',
    'band_orange': '#F4D9CA'
}


class FrozenData:
    def __init__(self, zip_path=None, root=None):
        if bool(zip_path) == bool(root):
            raise ValueError('Specify either ZIP or extracted root, not both')
        self.root = Path(root) if root else None
        self.zip = zipfile.ZipFile(zip_path) if zip_path else None
        if self.zip and self.zip.testzip():
            raise ValueError('F1 ZIP integrity check failed')

    def csv(self, name):
        if self.zip:
            return pd.read_csv(io.BytesIO(self.zip.read(PREFIX + name)), encoding='utf-8-sig')
        return pd.read_csv(self.root / name, encoding='utf-8-sig')

    def close(self):
        if self.zip:
            self.zip.close()


def configure_fonts():
    from matplotlib.font_manager import fontManager
    available = {f.name for f in fontManager.ttflist}
    face = 'Times New Roman' if 'Times New Roman' in available else 'Liberation Serif'
    if face not in available:
        face = 'DejaVu Serif'
    plt.rcParams.update({
        'font.family': face, 'font.size': 13.8,
        'axes.titlesize': 15.0, 'axes.titleweight': 'bold',
        'axes.labelsize': 13.5, 'xtick.labelsize': 12.4,
        'ytick.labelsize': 12.4, 'axes.labelcolor': 'black',
        'xtick.color': 'black', 'ytick.color': 'black',
        'text.color': 'black', 'axes.edgecolor': '#AEB8BC',
        'axes.linewidth': .8, 'figure.facecolor': 'white',
        'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'grid.color': PALETTE['grid'], 'grid.linewidth': .72,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'none', 'mathtext.fontset': 'stix'
    })
    return face


def get_records(data):
    s, inter, contrasts, curv, models = (data.csv(x) for x in
        (S_FILE, I_FILE, C_FILE, N_FILE, M_FILE))
    assert len(s) == 750 and len(inter) == 864, 'Unexpected GAMM tables'
    assert set(s.endpoint) == {'E1', 'E2', 'E3'}
    assert s.groupby(['endpoint', 'variable']).size().eq(50).all()
    assert inter.groupby(['endpoint', 'variable2']).size().eq(144).all()
    assert s[['effect_C','CI_low','CI_high']].notna().all().all()
    assert ((s.CI_low <= s.effect_C) & (s.effect_C <= s.CI_high)).all()
    supported = inter[~inter.unsupported.astype(bool)]
    assert supported.interaction_C.notna().all()
    assert (supported.n_local_events >= 20).all()
    assert models.converged.dropna().astype(bool).all()
    # Freeze-consistency checks: never silently print a value/sign from a wrong table.
    assert ((curv.CI_low <= curv.curvature_contrast_C) &
            (curv.curvature_contrast_C <= curv.CI_high)).all(), 'Curvature CI invalid'
    support = contrasts[contrasts.supported_corners.astype(bool)]
    assert ((support.CI_low <= support.interaction_difference_C) &
            (support.interaction_difference_C <= support.CI_high)).all(), 'Interaction CI invalid'
    for ep, var, val, lo, hi in [
        ('E1', 'pre_RootSM_32', 2.0440, 1.0019, 3.0861),
        ('E3', 'pre_vpd_hourly_mean_kPa_32', -2.7573, -4.4449, -1.0696),
    ]:
        row = curv[(curv.endpoint == ep) & (curv.variable == var)]
        assert len(row) == 1, f'Missing {ep}/{var} curvature'
        actual = row.iloc[0]
        assert all(np.isclose(float(v), exp, atol=.012) for v, exp in
                   [(actual.curvature_contrast_C,val),(actual.CI_low,lo),(actual.CI_high,hi)]), \
            f'Curvature mismatch: {ep}/{var}'
    for ep, var, val, lo, hi in [
        ('E1', 'pre_vpd_hourly_mean_kPa_32', 1.8422, .6507, 3.0337),
        ('E3', 'pre_swdown_Wm2_32', 1.2908, .4385, 2.1431),
    ]:
        row = contrasts[(contrasts.endpoint == ep) & (contrasts.variable2 == var)]
        assert len(row) == 1, f'Missing {ep}/{var} interaction'
        actual = row.iloc[0]
        assert all(np.isclose(float(v), exp, atol=.012) for v, exp in
                   [(actual.interaction_difference_C,val),(actual.CI_low,lo),(actual.CI_high,hi)]), \
            f'Interaction mismatch: {ep}/{var}'
    return s, inter, contrasts, curv, models


def curve_panel(ax, s, c, endpoint, variable, title, xlabel, color, ylabel):
    g = s[(s.endpoint == endpoint) & (s.variable == variable)].sort_values('x')
    if len(g) != 50:
        raise ValueError('Expected 50 frozen smooth points: ' + endpoint + '/' + variable)
    x = g.x.to_numpy(float)
    y = g.effect_C.to_numpy(float)
    lo = g.CI_low.to_numpy(float)
    hi = g.CI_high.to_numpy(float)
    ref = float(g.reference.iloc[0])
    ax.axhline(0, color=PALETTE['zero'], lw=1.2, ls=(0,(4,3)), zorder=1)
    ax.fill_between(x, lo, hi, color=color, alpha=.19, linewidth=0, zorder=2)
    ax.plot(x, y, color=color, lw=3.0, zorder=4, solid_capstyle='round')
    ax.scatter([ref], [0], s=72, color='white', edgecolor=color,
               linewidth=2.2, zorder=6)
    ax.set_xlim(x.min(), x.max())
    ymin = min(lo.min(), -0.4)
    ymax = max(hi.max(), .4)
    pad = .07*(ymax-ymin)
    ax.set_ylim(ymin-pad, ymax+pad)
    ax.set_title(title, loc='left', pad=27)
    ax.set_xlabel(xlabel, labelpad=8)
    if ylabel:
        ax.set_ylabel('GAMM conditional effect (°C)', labelpad=7)
    ax.grid(axis='y', zorder=0, alpha=.85)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.tick_params(direction='out', length=3.5, pad=5)
    row = c[(c.endpoint == endpoint) & (c.variable == variable)].iloc[0]
    k, low, high = float(row.curvature_contrast_C), float(row.CI_low), float(row.CI_high)
    # Annotation above axes; no overlap with observations or pointwise interval band.
    ax.text(0, 1.016, f'Curvature contrast: {k:+.2f} °C  [{low:+.2f}, {high:+.2f}]',
            transform=ax.transAxes, fontsize=12.2, ha='left', va='bottom',
            color='black')
    return dict(endpoint=endpoint, variable=variable, reference=ref,
                curvature=k, curvature_low=low, curvature_high=high)


def cell_edges(nodes):
    nodes = np.asarray(sorted(np.unique(nodes)), dtype=float)
    if len(nodes) != 12:
        raise ValueError('Expected a 12 × 12 grid')
    mid = (nodes[:-1] + nodes[1:]) / 2
    return np.r_[nodes[0] - (mid[0]-nodes[0]), mid,
                 nodes[-1] + (nodes[-1]-mid[-1])]


def heatmap_panel(ax, s, inter, contrasts, endpoint, var2, title, ylabel, clim):
    d = inter[(inter.endpoint == endpoint) & (inter.variable1 == 'pre_RootSM_32') &
              (inter.variable2 == var2)].copy()
    c = contrasts[(contrasts.endpoint == endpoint) & (contrasts.variable2 == var2)].iloc[0]
    if len(d) != 144 or not bool(c.supported_corners):
        raise ValueError('Invalid interaction surface or IQR corner support')
    x = np.sort(d.x.unique())
    y = np.sort(d.y.unique())
    xx, yy = cell_edges(x), cell_edges(y)
    surface = d.pivot(index='y', columns='x', values='interaction_C').loc[y,x].to_numpy(float)
    counts = d.pivot(index='y', columns='x', values='n_local_events').loc[y,x].to_numpy(float)
    unsupported = d.pivot(index='y', columns='x', values='unsupported').loc[y,x].to_numpy(bool)
    if not np.array_equal(np.isnan(surface), unsupported):
        raise ValueError('GAMM unsupported mask does not match NA cells')
    cmap = LinearSegmentedColormap.from_list(
        'FD_TemperatureInteraction',
        ['#27699F','#6EA9C6','#EEF2F2','#F5B99A','#CD6954'], N=256)
    cmap.set_bad(PALETTE['missing'])
    norm = TwoSlopeNorm(vmin=-clim,vcenter=0,vmax=clim)
    im = ax.pcolormesh(xx, yy, np.ma.masked_invalid(surface),
                       cmap=cmap, norm=norm, shading='flat',
                       edgecolors='#FCFCFC', linewidth=.65, rasterized=True,
                       zorder=2)
    # V4: unsupported cells remain NA, displayed as solid light gray only.
    # This is a display overlay, not a statistical estimate or an interpolation.
    for i, j in np.argwhere(unsupported):
        ax.add_patch(Rectangle(
            (xx[j], yy[i]), xx[j+1]-xx[j], yy[i+1]-yy[i],
            facecolor=PALETTE['missing'], edgecolor='#FCFCFC',
            linewidth=.65, fill=True, zorder=4
        ))
    ax.set_xlim(xx[0],xx[-1]); ax.set_ylim(yy[0],yy[-1])
    ax.set_title(title, loc='left', pad=27)
    ax.set_xlabel(r'Antecedent RootSM, 32-day mean (m$^{3}$ m$^{-3}$)', labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=7)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.tick_params(direction='out', length=3.5, pad=5)
    ax.spines[['top','right']].set_visible(False)
    # A compact colorbar belongs to its panel because ranges differ by endpoint.
    cb = ax.figure.colorbar(im, ax=ax, orientation='vertical',
                            fraction=.044, pad=.022, shrink=.91,
                            ticks=np.linspace(-clim,clim,5))
    cb.ax.tick_params(labelsize=12.0, length=2)
    cb.outline.set_edgecolor('#BEC6C8')
    cb.set_label('Interaction contrast (°C)', fontsize=12.5, labelpad=6)
    k, low, high = float(c.interaction_difference_C), float(c.CI_low), float(c.CI_high)
    ax.text(0, 1.016, f'IQR interaction: {k:+.2f} °C  [{low:+.2f}, {high:+.2f}]',
            transform=ax.transAxes, fontsize=12.2, ha='left', va='bottom')
    return dict(endpoint=endpoint, variable=var2,
                interaction_contrast=k, ci_low=low, ci_high=high,
                min_IQR_corner_support=int(c.minimum_corner_local_support),
                plotted_cells=int(np.isfinite(surface).sum()),
                masked_cells=int(unsupported.sum()),
                support_count_min=int(np.nanmin(counts)),
                support_count_max=int(np.nanmax(counts)))


def create_figure(source, out_dir):
    font = configure_fonts()
    s, inter, contrasts, curv, models = get_records(source)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Four readable panels: more appropriate for journal reproduction than 6 miniature panels.
    fig = plt.figure(figsize=(10.9,8.0), facecolor='white')
    gs = fig.add_gridspec(2,2, left=.103, right=.950, bottom=.095, top=.924,
                          hspace=.51,wspace=.37, height_ratios=[1.0,1.03])
    axs = [fig.add_subplot(gs[i,j]) for i in range(2) for j in range(2)]
    qc = {'source':'F1 frozen V4.10 GAMM; no refitting',
          'font':font, 'n_smooth_rows':int(len(s)),
          'n_interaction_rows':int(len(inter)), 'panels':{}}
    qc['panels']['a'] = curve_panel(
        axs[0],s,curv,'E1','pre_RootSM_32',
        '(a) E1 · Root-zone soil moisture',
        r'Antecedent RootSM, 32-day mean (m$^{3}$ m$^{-3}$)',PALETTE['blue'],True)
    qc['panels']['b'] = curve_panel(
        axs[1],s,curv,'E3','pre_vpd_hourly_mean_kPa_32',
        '(b) E3 · Vapor pressure deficit',
        'Antecedent VPD, 32-day mean (kPa)',PALETTE['dark_orange'],True)
    qc['panels']['c'] = heatmap_panel(
        axs[2],s,inter,contrasts,'E1','pre_vpd_hourly_mean_kPa_32',
        '(c) E1 · RootSM × VPD','Antecedent VPD, 32-day mean (kPa)',2.5)
    qc['panels']['d'] = heatmap_panel(
        axs[3],s,inter,contrasts,'E3','pre_swdown_Wm2_32',
        '(d) E3 · RootSM × radiation',
        r'Antecedent shortwave, 32-day mean (W m$^{-2}$)',1.25)
    # No overall title or lengthy footer, matching Figures 3–9.
    stem = out_dir / 'Figure10_Antecedent_GAMM_Nonlinearity_V5'
    for ext in ['png','pdf','svg']:
        fig.savefig(str(stem)+'.'+ext,
                    dpi=600 if ext=='png' else 250,
                    facecolor='white',bbox_inches='tight',pad_inches=.14)
    plt.close(fig)
    qc['outputs'] = [str(stem)+'.'+x for x in ('png','pdf','svg')]
    qc['interpretation'] = [
        'Curves show marginal conditional GAMM effects relative to reference values, not E1/E3 absolute mean estimates.',
        'Curvature and IQR four-corner contrasts are exploratory; CIs are pointwise block-sandwich, not simultaneous.',
        'Interaction cells need >=20 local events; solid light-gray cells remain missing (NA), not zero; no interpolation or hatching.',
        'Year and 200-km-block random intercepts held at zero for plotted smooths.',
        'Antecedent-state association is not a causal or universal threshold estimate.',
        '32-day variables refer to antecedent conditions, not contemporaneous Track B processes.',
    ]
    qc_file=out_dir / 'Figure10_V5_QC.json'
    qc_file.write_text(json.dumps(qc,ensure_ascii=False,indent=2),encoding='utf-8')
    print('FIGURE 10 V5 SUCCESS\n'+json.dumps(qc,ensure_ascii=False,indent=2))
    return stem


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument('--zip', dest='zip_path', default=None, help='F1 original ZIP')
    src.add_argument('--root', default=None, help='Extracted F1 root directory')
    p.add_argument('--out', default=str(DEFAULT_OUT), help='Output folder')
    args = p.parse_args()
    if args.root:
        source = FrozenData(root=args.root)
    else:
        path = args.zip_path or str(DEFAULT_ZIP)
        if not Path(path).is_file():
            local = Path(__file__).resolve().parent / 'FD_PAPER_FIGURE_DATA_F1.zip'
            if args.zip_path is None and local.is_file():
                path = str(local)
            else:
                raise FileNotFoundError('F1 ZIP not found: '+str(path)+'\nUse --zip or place ZIP beside this script.')
        source = FrozenData(zip_path=path)
    try:
        create_figure(source, args.out)
    finally:
        source.close()


if __name__ == '__main__':
    main()
