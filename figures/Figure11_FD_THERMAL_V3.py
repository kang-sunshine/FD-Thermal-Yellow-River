#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 11 V3 | Antecedent predictive skill versus retrospective process fit.

Source: frozen FD_PAPER_FIGURE_DATA_F1.zip (V4.10/V4.11), no model fitting.
Outputs: 600-dpi PNG, vector PDF/SVG, plotted metrics, QC JSON.

Run in VS Code with no arguments, or:
    python Figure11_FD_THERMAL_V3.py --zip "./FD_PAPER_FIGURE_DATA_F1.zip"
    python Figure11_FD_THERMAL_V3.py --root "./FD_PAPER_FIGURE_DATA_F1"

Dependencies: numpy, pandas, matplotlib. No geopandas/pyarrow/shapefile required.
IMPORTANT: Track A is conditional on a retrospectively confirmed recovery date;
Track B includes contemporaneous conditions and is retrospective, NOT forecasting.
2021-2024 is a previously used historical test period, NOT independent blind data.
Panel yearly scores must NOT be averaged to obtain pooled R².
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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

DEFAULT_ZIP = Path('./FD_PAPER_FIGURE_DATA_F1/FD_PAPER_FIGURE_DATA_F1.zip')
DEFAULT_OUT = Path(__file__).resolve().parent / 'Figure11_V3_Output'
PREFIX = 'FD_PAPER_FIGURE_DATA_F1/'
MODEL = '05_GAMM_AND_MODEL_VALIDATION/V411_DIRECT_V410_V411_COMPARISON.csv'
YEARLY = '05_GAMM_AND_MODEL_VALIDATION/V411_YEARLY_TEST_RESULTS.csv'
ORDER = ['E1', 'E3', 'E2']
MODELS = ('A_P1_LGB', 'B_P1_LGB')
LABELS = {'A_P1_LGB': 'Track A · antecedent',
          'B_P1_LGB': 'Track B · contemporaneous'}
COLORS = {'A_P1_LGB': '#377DA8', 'B_P1_LGB': '#D57B55'}
MARKERS = {'A_P1_LGB': 'D', 'B_P1_LGB': 's'}
Y_OFF = {'A_P1_LGB': 0, 'B_P1_LGB': -.20}
GRAY = '#DFE5E7'

class Frozen:
    def __init__(self, zip_path=None, root=None):
        if bool(zip_path) == bool(root):
            raise ValueError('Provide one of --zip or --root')
        self.zf = zipfile.ZipFile(zip_path) if zip_path else None
        self.root = Path(root) if root else None
    def read(self, relative):
        if self.zf:
            return pd.read_csv(io.BytesIO(self.zf.read(PREFIX + relative)), encoding='utf-8-sig')
        return pd.read_csv(self.root / relative, encoding='utf-8-sig')
    def close(self):
        if self.zf:
            self.zf.close()


def setup_font():
    from matplotlib import font_manager
    fonts = {x.name for x in font_manager.fontManager.ttflist}
    face = next((x for x in ('Times New Roman', 'Liberation Serif', 'DejaVu Serif') if x in fonts),
                'DejaVu Serif')
    plt.rcParams.update({
        'font.family': face, 'font.size': 13.1, 'axes.titlesize': 15.3,
        'axes.titleweight': 'bold', 'axes.labelsize': 13.3,
        'xtick.labelsize': 12.5, 'ytick.labelsize': 12.5,
        'text.color': 'black', 'axes.labelcolor': 'black',
        'xtick.color': 'black', 'ytick.color': 'black',
        'axes.edgecolor': '#B7C1C5', 'axes.linewidth': .8,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.facecolor': 'white', 'axes.unicode_minus': True,
    })
    return face


def validate_and_select(ds):
    tab, year = ds.read(MODEL), ds.read(YEARLY)
    req = {'endpoint','validation','model','R2','n_test'}
    assert req.issubset(tab.columns), 'V411 comparison schema changed'
    assert {'endpoint','validation','model','event_year','R2','n_test'}.issubset(year.columns)
    tab = tab[tab.model.isin(MODELS) & tab.endpoint.isin(ORDER) &
              tab.validation.isin(['spatial','temporal_reused'])].copy()
    assert len(tab) == 12, f'Expected 12 pooled Track A/B records, got {len(tab)}'
    assert set(tab.model) == set(MODELS)
    assert tab.groupby(['endpoint','validation','model']).size().eq(1).all()
    year = year[(year.model.isin(['A_P1_LGB','B_P1_LGB'])) &
                (year.validation == 'temporal_reused') &
                year.endpoint.isin(ORDER)].copy()
    assert len(year) == 24, f'Expected 24 annual records, got {len(year)}'
    assert set(year.event_year.astype(int)) == {2021,2022,2023,2024}
    assert year.groupby(['endpoint','model']).size().eq(4).all()
    for ep, n_space, n_time in [('E1',_fd_config.expected("primary_e1_events"),_fd_config.expected("temporal_e1_events")),('E3',_fd_config.expected("primary_e3_events"),_fd_config.expected("temporal_e3_events")),('E2',_fd_config.expected("primary_e2_events"),_fd_config.expected("temporal_e2_events"))]:
        assert set(tab[(tab.endpoint==ep)&(tab.validation=='spatial')].n_test) == {n_space}
        assert set(tab[(tab.endpoint==ep)&(tab.validation=='temporal_reused')].n_test) == {n_time}
        for mod in ['A_P1_LGB','B_P1_LGB']:
            assert int(year[(year.endpoint==ep)&(year.model==mod)].n_test.sum()) == n_time
    # Frozen V4.10/V4.11 spot-checks with explicit distinct validation labels.
    checks = [('E1','spatial','A_P1_LGB',_fd_config.expected("e1_spatial_a_r2")),
              ('E3','spatial','B_P1_LGB',_fd_config.expected("e3_spatial_b_r2")),
              ('E2','temporal_reused','A_P1_LGB',-_fd_config.expected("e2_temporal_a_r2_magnitude")),
              ('E1','temporal_reused','B_P1_LGB',_fd_config.expected("e1_temporal_b_r2"))]
    for ep,scope,model,expect in checks:
        value = float(tab.query('endpoint == @ep and validation == @scope and model == @model').R2.iloc[0])
        assert np.isclose(value, expect, atol=1e-7), (ep,scope,model,value,expect)
    return tab, year


def skill_panel(ax, tab, validation, title, subtitle, xmin, xmax, *, show_legend=False):
    sub=tab[tab.validation==validation].set_index(['endpoint','model'])
    for i in range(3):
        if i % 2 == 0:
            ax.axhspan(i-.43,i+.43,facecolor='#F5F7F7',zorder=0)
    ax.axvline(0, lw=1.25, ls=(0,(4,3)), c='#65767C',zorder=1)
    for i,ep in enumerate(ORDER):
        for model in LABELS:
            r=sub.loc[(ep,model)]
            xx=float(r.R2); y=i+Y_OFF[model]
            ax.scatter(xx,y,s=105,c=COLORS[model],marker=MARKERS[model],
                       linewidths=.9,edgecolors='white',zorder=4)
            # Leave labels away from the plotted point; value displayed to three decimals.
            ax.annotate(f'{xx:+.3f}' if xx<0 else f'{xx:.3f}',(xx,y),xytext=(9,0),
                        textcoords='offset points',va='center',ha='left',fontsize=11.8,
                        color='black',zorder=5)
    ax.set_yticks([0,1,2],ORDER,fontweight='bold')
    ax.set_ylim(2.53,-.56)
    ax.set_xlim(xmin,xmax)
    ax.set_xlabel('Event-level $R^2$',labelpad=7)
    ax.set_title(title, loc='left',pad=13)
    # Validation context is documented in the figure caption, not small panel footnotes.
    ax.grid(axis='x',alpha=.55,c=GRAY,lw=.85)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MultipleLocator(.2))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.tick_params(axis='y',length=0,pad=8)
    ax.tick_params(axis='x',length=3.5,pad=5)
    ax.spines[['top','right','left']].set_visible(False)


def annual_heatmap(ax, year, model, title, title_note, cmap, norm):
    sub=year[year.model.eq(model)]
    vv=np.array([[float(sub[(sub.endpoint==ep)&(sub.event_year==yr)].R2.iloc[0])
                  for yr in range(2021,2025)] for ep in ORDER])
    img=ax.imshow(vv,cmap=cmap,norm=norm,aspect='auto',interpolation='nearest')
    ax.set_title(title,loc='left',pad=14)
    ax.set_xticks(range(4),['2021','2022','2023','2024'],fontsize=12.2)
    ax.set_yticks(range(3),ORDER,fontweight='bold',fontsize=12.7)
    ax.tick_params(axis='both',length=0,pad=9)
    for i in range(3):
        for j in range(4):
            value=vv[i,j]
            # White labels on sufficiently dark blue/orange cells, otherwise black.
            fg='white' if (value>=.38 or value<=-.21) else 'black'
            ax.text(j,i,(f'{value:+.3f}' if abs(value)<.01 else f'{value:+.2f}'),fontsize=12.8,color=fg,
                    ha='center',va='center',fontweight='bold')
    ax.set_xticks(np.arange(-.5,4,1),minor=True)
    ax.set_yticks(np.arange(-.5,3,1),minor=True)
    ax.grid(which='minor',color='white',lw=2.0)
    ax.tick_params(which='minor',bottom=False,left=False)
    ax.spines[:].set_visible(False)
    return img


def plot(ds, out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    font=setup_font()
    tab, year=validate_and_select(ds)
    fig=plt.figure(figsize=(11.0,7.8),facecolor='white')
    # Manually specified axes keep top and bottom panels aligned at journal width.
    axa=fig.add_axes([.095,.575,.360,.293])
    axb=fig.add_axes([.575,.575,.360,.293])
    axc=fig.add_axes([.095,.187,.360,.255])
    axd=fig.add_axes([.575,.187,.360,.255])
    skill_panel(axa,tab,'spatial','(a) Spatially blocked validation',
                '200 km spatial CV',-.11,.73)
    skill_panel(axb,tab,'temporal_reused','(b) Historical-period re-evaluation',
                'Historical evaluation (2021–2024)',-.23,.73)
    handles=[Line2D([],[],color=COLORS[m],marker=MARKERS[m],linestyle='none',
                    markeredgecolor='white',markeredgewidth=.8,markersize=10,
                    label=LABELS[m]) for m in LABELS]
    fig.legend(handles=handles,loc='upper center',ncol=2,bbox_to_anchor=(.5,.985),
               fontsize=12.3,frameon=False,columnspacing=1.35,handletextpad=.45)
    cmap=LinearSegmentedColormap.from_list('r2_skill',[
        '#C76E57','#E6AE91','#F6F6F3','#B9DBD5','#70B2B1','#23798B'],N=256)
    norm=TwoSlopeNorm(vmin=-.30,vcenter=0,vmax=.60)
    im=annual_heatmap(axc,year,'A_P1_LGB','(c) Track A · annual stability',
                      'Antecedent information only',cmap,norm)
    annual_heatmap(axd,year,'B_P1_LGB','(d) Track B · annual stability',
                   'Contemporaneous hydroclimatic information',cmap,norm)
    cbar_ax=fig.add_axes([.25,.078,.50,.025])
    cb=fig.colorbar(im,cax=cbar_ax,orientation='horizontal',
                    ticks=[-.3,-.2,-.1,0,.1,.2,.3,.4,.5,.6])
    cb.set_label('Annual event-level $R^2$',labelpad=5,fontsize=12.3)
    cb.ax.tick_params(labelsize=12.0,length=3)
    cb.outline.set_edgecolor('#C4CDCF')
    stem=out/'Figure11_ModelValidation_Antecedent_vs_Contemporaneous_V3'
    fig.savefig(str(stem)+'.png',dpi=600,facecolor='white')
    fig.savefig(str(stem)+'.pdf',facecolor='white')
    fig.savefig(str(stem)+'.svg',facecolor='white')
    plt.close(fig)
    tab.to_csv(out/'Figure11_V3_PLOTTED_MODEL_PERFORMANCE.csv',index=False,encoding='utf-8-sig')
    year.to_csv(out/'Figure11_V3_PLOTTED_ANNUAL_SCORES.csv',index=False,encoding='utf-8-sig')
    qc = dict(status='PASS', frozen_reuse_only=True, font=font,
              source_tables=[MODEL,YEARLY],
              spatial_fold='200 km blocked GroupKFold pooled OOF',
              temporal_status='2021–2024 reused historical test, not independent blind',
              track_A='Antecedent predictors; recovery date retrospectively confirmed',
              track_B='Retrospective association with contemporaneous environmental variables',
              pooled_R2_is_not_mean_annual_R2=True,
              displayed_models=list(MODELS),
              fitted_models=[], models_trained=0,
              plotted_model_records=len(tab), annual_heatmap_records=len(year),
              hidden_historical_model='P0_M3 (source records untouched)',
              layout_font_and_track_AB_positions_unchanged=True,
              endpoints={ep:{scope:{model:{'R2':float(tab[(tab.endpoint==ep)&(tab.validation==scope)&(tab.model==model)].R2.iloc[0]),
                                                     'n_events':int(tab[(tab.endpoint==ep)&(tab.validation==scope)&(tab.model==model)].n_test.iloc[0])}
                                for model in LABELS} for scope in ['spatial','temporal_reused']}
                        for ep in ORDER},
              files=[str(stem)+ext for ext in ['.png','.pdf','.svg']])
    (out/'Figure11_V3_QC.json').write_text(json.dumps(qc,indent=2,ensure_ascii=False),encoding='utf-8')
    print('FIGURE 11 V3 SUCCESS:',stem)
    print('Font:',font)
    for ep in ORDER:
        print(ep, 'Spatial [A, B]', [round(qc['endpoints'][ep]['spatial'][m]['R2'],3) for m in LABELS],
              'Time [A, B]', [round(qc['endpoints'][ep]['temporal_reused'][m]['R2'],3) for m in LABELS])


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--zip',dest='zip_path',default=None)
    group.add_argument('--root',default=None)
    parser.add_argument('--out',default=str(DEFAULT_OUT))
    args=parser.parse_args()
    if args.root:
        ds=Frozen(root=args.root)
    else:
        candidate=Path(args.zip_path) if args.zip_path else DEFAULT_ZIP
        if not candidate.exists() and not args.zip_path:
            search=[Path(__file__).resolve().parent/'FD_PAPER_FIGURE_DATA_F1.zip',
                    Path('FD_PAPER_FIGURE_DATA_F1.zip')]
            candidate=next((p for p in search if p.exists()),candidate)
        if not candidate.exists():
            raise FileNotFoundError(f'F1 ZIP missing: {candidate}\nPass --zip with its actual location.')
        ds=Frozen(zip_path=candidate)
    try:
        plot(ds,args.out)
    finally:
        ds.close()

if __name__=='__main__':
    main()
