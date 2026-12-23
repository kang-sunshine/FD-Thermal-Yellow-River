#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FD-THERMAL | Figure 12 V2 | Conditional hydroclimatic information.

Reads ONLY frozen V4.12 tables from FD_PAPER_FIGURE_DATA_F1.zip (or its
extracted root). No model fitting, data interpolation or re-estimation.

Four panels:
  (a) Spatial blocked OOF: T given R, R given T (delta R^2 + paired CI)
  (b) 2021–2024 reused historical test: identical conditional contrasts
  (c) Nested information sets B0–B4, spatial blocked OOF R^2
  (d) Matched day/night component reduction in MSE on same E3 events

Run with no arguments on the author's Windows machine, or override:
    python Figure12_FD_THERMAL_V1.py --zip /path/to/FD_PAPER_FIGURE_DATA_F1.zip
    python Figure12_FD_THERMAL_V1.py --root /path/to/FD_PAPER_FIGURE_DATA_F1

Requirements: numpy, pandas, matplotlib. No geopandas/rasterio/pyarrow.
Scientific limits: These are retrospective conditional predictive associations;
net radiation includes land surface feedback. Historical 2021–2024 was reused.
Bootstrap CIs are nominal paired 200-km blocks, not independent-year CIs.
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
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

DEFAULT_ZIP = Path('./FD_PAPER_FIGURE_DATA_F1/FD_PAPER_FIGURE_DATA_F1.zip')
DEFAULT_OUT = Path(__file__).resolve().parent / 'Figure12_V2_Output'
ROOT_NAME = 'FD_PAPER_FIGURE_DATA_F1/'
SRC_DIR = '06_V412_INFORMATION_DECOMPOSITION/'
INCREMENT_CSV = SRC_DIR + 'V412_SPATIAL_BLOCK_BOOTSTRAP.csv'
PERFORMANCE_CSV = SRC_DIR + 'V412_ALL_MODEL_PERFORMANCE.csv'
PAIR_CSV = SRC_DIR + 'V412_DAY_NIGHT_INFORMATION_CONTRAST.csv'

ENDPOINTS = ('E1', 'E3', 'E2')
MODEL_SETS = ('B0', 'B1', 'B2', 'B3', 'B4')
COLOR = {
    'T': '#D47851',       # contemporaneous air temperature
    'R': '#308887',       # radiation / net-energy state
    'E1': '#397DAA',
    'E3': '#C47850',
    'E2': '#438C82',
    'DAY': '#387FA9',
    'NIGHT': '#D47E54',
    'stripe': '#F5F7F6',
    'grid': '#DCE3E3',
    'spine': '#B6C0C1'
}
CONTRAST = {
    'TEMPERATURE_GIVEN_RADIATION': {'short':'T | R', 'color': COLOR['T'], 'marker':'o'},
    'RADIATION_GIVEN_TEMPERATURE': {'short':'R | T', 'color': COLOR['R'], 'marker':'D'},
}

class FrozenData:
    def __init__(self, zip_path=None, root=None):
        if (zip_path is None) == (root is None):
            raise ValueError('Specify one of ZIP or extracted root directory.')
        self.zipf = zipfile.ZipFile(zip_path, 'r') if zip_path else None
        self.root = Path(root) if root else None
        if self.zipf:
            faulty = self.zipf.testzip()
            if faulty:
                raise ValueError(f'Corrupted ZIP member: {faulty}')
    def csv(self, rel):
        if self.zipf is not None:
            return pd.read_csv(io.BytesIO(self.zipf.read(ROOT_NAME + rel)), encoding='utf-8-sig')
        return pd.read_csv(self.root / rel, encoding='utf-8-sig')
    def close(self):
        if self.zipf is not None:
            self.zipf.close()

def fonts():
    from matplotlib import font_manager
    all_fonts = {f.name for f in font_manager.fontManager.ttflist}
    name = next((v for v in ('Times New Roman', 'Liberation Serif', 'DejaVu Serif')
                 if v in all_fonts), 'DejaVu Serif')
    plt.rcParams.update({
        'font.family': name, 'font.size': 13.2, 'axes.titlesize': 15.0,
        'axes.titleweight': 'bold', 'axes.labelsize': 13.1,
        'xtick.labelsize': 12.5, 'ytick.labelsize': 12.5,
        'text.color': 'black', 'axes.labelcolor': 'black',
        'xtick.color': 'black', 'ytick.color': 'black',
        'axes.edgecolor': COLOR['spine'], 'axes.linewidth': 0.85,
        'axes.facecolor': 'white', 'figure.facecolor': 'white',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.facecolor': 'white', 'axes.unicode_minus': True
    })
    return name

def take_one(df, endpoint=None, scope=None, contrast=None, model=None, validation=None):
    tmp = df.copy()
    for key, value in [('target',endpoint),('scope',scope),('contrast',contrast),
                       ('model',model),('validation',validation)]:
        if value is not None:
            tmp = tmp[tmp[key].eq(value)]
    if len(tmp) != 1:
        raise AssertionError(f'Expected a unique frozen record but found {len(tmp)}: '
                             f'{endpoint}, {scope}, {contrast}, {model}, {validation}')
    return tmp.iloc[0]

def load_validate(data):
    boot = data.csv(INCREMENT_CSV)
    perf = data.csv(PERFORMANCE_CSV)
    pairs = data.csv(PAIR_CSV)
    assert {'target','scope','contrast','delta_R2','delta_R2_CI_low','delta_R2_CI_high',
            'n_events','n_blocks','new_model','reference_model'}.issubset(boot.columns)
    assert {'target','validation','model','R2','n_events'}.issubset(perf.columns)
    assert {'scope','contrast','n_events','DAY_delta_MSE_C2','NIGHT_delta_MSE_C2',
            'night_minus_day_delta_MSE_C2_CI_low',
            'night_minus_day_delta_MSE_C2_CI_high'}.issubset(pairs.columns)

    boot_sel = boot[
        boot.target.isin(ENDPOINTS) & boot.scope.isin(('spatial','temporal_reused')) &
        boot.contrast.isin(CONTRAST)
    ].copy()
    assert len(boot_sel) == 12, f'Expected 12 predeclared conditional contrasts, got {len(boot_sel)}'
    perf_sel = perf[
        perf.target.isin(ENDPOINTS) & perf.validation.eq('spatial') &
        perf.model.isin(MODEL_SETS)
    ].copy()
    assert len(perf_sel) == 15, f'Expected 15 blocked OOF ablation scores, got {len(perf_sel)}'
    pair_sel = pairs[
        pairs.scope.eq('spatial') & pairs.contrast.isin(CONTRAST)
    ].copy()
    assert len(pair_sel) == 2

    expected = {'E1':(_fd_config.expected("primary_e1_events"),_fd_config.expected("temporal_e1_events")),'E3':(_fd_config.expected("primary_e3_events"),_fd_config.expected("temporal_e3_events")),'E2':(_fd_config.expected("primary_e2_events"),_fd_config.expected("temporal_e2_events"))}
    for endpoint in ENDPOINTS:
        expected_spatial, expected_temporal = expected[endpoint]
        p = perf_sel[perf_sel.target.eq(endpoint)]
        assert len(p) == 5 and p.n_events.eq(expected_spatial).all()
        for key in CONTRAST:
            s = take_one(boot_sel,endpoint=endpoint,scope='spatial',contrast=key)
            t = take_one(boot_sel,endpoint=endpoint,scope='temporal_reused',contrast=key)
            assert int(s.n_events) == expected_spatial
            assert int(t.n_events) == expected_temporal
            assert int(s.n_blocks) == 42
            assert s.delta_R2_CI_low <= s.delta_R2 <= s.delta_R2_CI_high
            assert t.delta_R2_CI_low <= t.delta_R2 <= t.delta_R2_CI_high
            assert s.new_model == 'B3' and t.new_model == 'B3'
            ref = 'B2' if key == 'TEMPERATURE_GIVEN_RADIATION' else 'B1'
            assert s.reference_model == t.reference_model == ref
            calc = float(take_one(perf_sel,endpoint=endpoint,model='B3').R2-
                         take_one(perf_sel,endpoint=endpoint,model=ref).R2)
            assert abs(calc - float(s.delta_R2)) < 1e-9, (endpoint,key,calc,s.delta_R2)

    assert pair_sel.n_events.eq(_fd_config.expected("primary_e3_events")).all()
    for key in CONTRAST:
        r = take_one(pair_sel, scope='spatial', contrast=key)
        assert float(r.DAY_delta_MSE_C2)>0 and float(r.NIGHT_delta_MSE_C2)>0
        assert (r.night_minus_day_delta_MSE_C2_CI_low
                <= r.night_minus_day_delta_MSE_C2
                <= r.night_minus_day_delta_MSE_C2_CI_high)
    assert np.isclose(float(take_one(boot_sel,'E3','spatial','RADIATION_GIVEN_TEMPERATURE').delta_R2),_fd_config.expected("e3_spatial_r_given_t_r2"),atol=1e-7)
    assert np.isclose(float(take_one(boot_sel,'E1','spatial','TEMPERATURE_GIVEN_RADIATION').delta_R2),_fd_config.expected("e1_spatial_t_given_r_r2"),atol=1e-7)
    assert np.isclose(float(take_one(boot_sel,'E2','spatial','TEMPERATURE_GIVEN_RADIATION').delta_R2),_fd_config.expected("e2_spatial_t_given_r_r2"),atol=1e-7)
    # Additional E3 sign-and-magnitude locks: prevents wrong tables/versions.
    for scope, expected in [('spatial', .01219), ('temporal_reused', .04163)]:
        rec = take_one(boot_sel, endpoint='E3', scope=scope,
                       contrast='TEMPERATURE_GIVEN_RADIATION')
        assert np.isclose(float(rec.delta_R2), expected, atol=.00012), \
            f'E3 T|R sign or estimate mismatch in {scope}'
        assert float(rec.delta_R2) > 0
    return boot_sel, perf_sel, pair_sel

def format_gain(x):
    return f'{x:+.3f}' if abs(x)>=.0005 else f'{x:+.4f}'

def conditional_panel(ax, df, scope, panel, sub, lim, ticks):
    assert scope in ('spatial','temporal_reused')
    positions = {'E1':2,'E3':1,'E2':0}
    offsets = {'TEMPERATURE_GIVEN_RADIATION': +.17,
               'RADIATION_GIVEN_TEMPERATURE': -.17}
    for y in positions.values():
        ax.axhspan(y-.42,y+.42,color=COLOR['stripe'],zorder=0)
    ax.axvline(0,color='#626F73',lw=1.15,ls=(0,(4,3)),zorder=1)
    for endpoint in ENDPOINTS:
        y0=positions[endpoint]
        for key, cfg in CONTRAST.items():
            row = take_one(df,endpoint=endpoint,scope=scope,contrast=key)
            value=float(row.delta_R2)
            low=float(row.delta_R2_CI_low)
            high=float(row.delta_R2_CI_high)
            y=y0+offsets[key]
            ax.plot([low,high],[y,y],color=cfg['color'],lw=3.1,solid_capstyle='round',zorder=3)
            ax.plot([low,low],[y-.060,y+.060],color=cfg['color'],lw=1.6,zorder=3)
            ax.plot([high,high],[y-.060,y+.060],color=cfg['color'],lw=1.6,zorder=3)
            ax.scatter(value,y,s=115,marker=cfg['marker'],c=cfg['color'],edgecolors='white',linewidths=0.85,zorder=5)
            # Right of the CI for readable values; no x-axis displacement from the reported estimate.
            ax.annotate(format_gain(value),(high,y),xytext=(6,0),textcoords='offset points',
                        fontsize=11.8,va='center',ha='left',color='black',zorder=6)
    ax.set_yticks([2,1,0],['E1 · daytime','E3 · day–night','E2 · vs C0'],fontweight='bold')
    ax.set_ylim(-.53,2.55)
    ax.set_xlim(*lim)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.grid(axis='x',color=COLOR['grid'],lw=.8,zorder=0)
    ax.set_axisbelow(True)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=8)
    ax.tick_params(axis='x',length=3,pad=5)
    ax.set_xlabel(r'Conditional $\Delta R^2$',labelpad=6)
    ax.set_title(panel,loc='left',pad=13)

def series_panel(ax, perf):
    # B1 and B2 are parallel information sets, not a cumulative B1 -> B2 path.
    # A discrete point plot avoids falsely implying a nested sequence.
    x=np.arange(5)
    for j in range(5):
        if j%2==0:
            ax.axvspan(j-.42,j+.42,color=COLOR['stripe'],zorder=0)
    for ep in ENDPOINTS:
        v=np.array([float(take_one(perf,endpoint=ep,model=m).R2) for m in MODEL_SETS])
        ax.scatter(x,v,color=COLOR[ep],s=115,marker={'E1':'o','E3':'D','E2':'s'}[ep],
                   edgecolors='white',linewidths=1.15,zorder=5)
        # Prevent nearly equal E1/E2 B4 values from visually colliding.
        yoff={'E1':.030,'E3':0,'E2':-.028}[ep]
        ax.text(4.20,v[-1]+yoff,f'{ep} {v[-1]:.3f}',fontsize=12.0,fontweight='bold',
                color=COLOR[ep],va='center',ha='left')
    ax.set_ylim(.16,.64)
    ax.set_xlim(-.42,5.25)
    ax.set_xticks(x, ['B0\nP1','B1\n+T','B2\n+R','B3\n+T+R','B4\n+Q'])
    ax.set_yticks([.2,.3,.4,.5,.6])
    ax.grid(axis='y',color=COLOR['grid'],lw=.83)
    ax.set_axisbelow(True)
    ax.set_ylabel('Spatial CV $R^2$')
    ax.set_title('(c) Hydroclimatic information sets',loc='left',pad=13)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(axis='both',length=3,pad=6)

def paired_panel(ax, pairs):
    label_map = {
        'TEMPERATURE_GIVEN_RADIATION':'T | R',
        'RADIATION_GIVEN_TEMPERATURE':'R | T'
    }
    ymap={'TEMPERATURE_GIVEN_RADIATION':1,'RADIATION_GIVEN_TEMPERATURE':0}
    for i in range(2):
        ax.axhspan(i-.37,i+.37,color=COLOR['stripe'],zorder=0)
    for key in label_map:
        r=take_one(pairs,scope='spatial',contrast=key)
        i=ymap[key]
        for name, off, field in [('DAY',+.14,'DAY_delta_MSE_C2'),
                                 ('NIGHT',-.14,'NIGHT_delta_MSE_C2')]:
            value=float(r[field]);y=i+off
            ax.plot([0,value],[y,y],lw=3.0,color=COLOR[name],solid_capstyle='round',zorder=3)
            ax.scatter(value,y,s=130,marker=('o' if name=='DAY' else 'D'),
                       facecolors=COLOR[name],edgecolors='white',lw=1.0,zorder=4)
            ax.annotate(f'{value:.3f}',(value,y),xytext=(7,0),textcoords='offset points',
                        ha='left',va='center',fontsize=12.3,color='black')
    ax.set_ylim(-.52,1.55)
    ax.set_xlim(0,2.23)
    ax.set_xticks(np.arange(0,2.26,.5))
    ax.set_yticks([1,0],list(label_map.values()),fontweight='bold')
    ax.set_xlabel('MSE reduction (°C²)',labelpad=6)
    ax.grid(axis='x',color=COLOR['grid'],lw=.83)
    ax.set_axisbelow(True)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=9)
    ax.tick_params(axis='x',length=3,pad=5)
    ax.set_title('(d) Paired day/night components',loc='left',pad=13)
    handles=[Line2D([],[],marker='o',markersize=10,linestyle='none',color=COLOR['DAY'],
                    markeredgecolor='white',label='Daytime'),
             Line2D([],[],marker='D',markersize=10,linestyle='none',color=COLOR['NIGHT'],
                    markeredgecolor='white',label='Nighttime')]
    ax.legend(handles=handles,loc='upper right',bbox_to_anchor=(.99,1.12),
              ncol=2,frameon=False,fontsize=11.8,columnspacing=1.4,handletextpad=.35)

def make_plot(source, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    font=fonts()
    boot,perf,pairs=load_validate(source)
    fig=plt.figure(figsize=(11.0,7.8),facecolor='white')
    # Keep axes aligned; the four panels occupy the paper width without a figure headline.
    ax_a=fig.add_axes([.116,.572,.345,.288])
    ax_b=fig.add_axes([.580,.572,.345,.288])
    ax_c=fig.add_axes([.116,.135,.345,.296])
    ax_d=fig.add_axes([.580,.135,.345,.296])
    conditional_panel(ax_a,boot,'spatial','(a) Spatially blocked information',
                      'Spatial cross-validation',(-.028,.320),[0,.1,.2,.3])
    conditional_panel(ax_b,boot,'temporal_reused','(b) Historical-period information',
                      'Historical evaluation (2021–2024)',(-.052,.575),[0,.1,.2,.3,.4,.5])
    series_panel(ax_c,perf)
    paired_panel(ax_d,pairs)
    handles=[Line2D([],[],color=COLOR['T'],marker='o',markersize=9,lw=2.7,
                    markeredgecolor='white',label='T | R: temperature given radiation'),
             Line2D([],[],color=COLOR['R'],marker='D',markersize=9,lw=2.7,
                    markeredgecolor='white',label='R | T: radiation given temperature')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.992),
               ncol=2,frameon=False,fontsize=12.5,columnspacing=1.6,handletextpad=.45)
    stem=output/'Figure12_Hydroclimatic_Information_Decomposition_V2'
    for suffix, opts in (('.png',{'dpi':600}),('.pdf',{}),('.svg',{})):
        fig.savefig(str(stem)+suffix,facecolor='white',**opts)
    plt.close(fig)
    boot.to_csv(output/'Figure12_V2_PLOTTED_CONDITIONAL_INTERVALS.csv',index=False,encoding='utf-8-sig')
    perf.to_csv(output/'Figure12_V2_PLOTTED_SPATIAL_MODEL_SCORES.csv',index=False,encoding='utf-8-sig')
    pairs.to_csv(output/'Figure12_V2_PLOTTED_MATCHED_COMPONENTS.csv',index=False,encoding='utf-8-sig')
    qc={
        'status':'PASS', 'version':'Figure12_V2','font_used':font,
        'input_tables':[INCREMENT_CSV,PERFORMANCE_CSV,PAIR_CSV],
        'models_fitted':0,'scientific_estimates_recalculated':0,
        'conditional_contrast_records':len(boot),
        'spatial_nested_model_records':len(perf),
        'paired_day_night_records':len(pairs),
        'matched_day_night_events':_fd_config.expected("primary_e3_events"),
        'target_events_spatial':{'E1':_fd_config.expected("primary_e1_events"),'E3':_fd_config.expected("primary_e3_events"),'E2':_fd_config.expected("primary_e2_events")},
        'bootstrap':'Paired 200 km block, nominal per-comparison 95% CI, 1000 resamples',
        'time_limit':'2021–2024 reused historical test; CIs are geographic composition, not independent-year uncertainty',
        'inference_limit':'Predictive association, not causal independent physical contribution',
        'radiation_limit':'Net radiation variables can contain surface feedback',
        'paired_component_limit':'Day and night targets have different variance; ΔMSE is an absolute error reduction not a causal effect',
        'outputs':[str(stem)+suffix for suffix in ('.png','.pdf','.svg')]
    }
    (output/'Figure12_V2_QC.json').write_text(json.dumps(qc,indent=2,ensure_ascii=False),encoding='utf-8')
    print('FIGURE 12 V2 SUCCESS:',stem)
    print('Font:',font)
    print('Records:',len(boot),'conditional contrasts;',len(perf),'model scores;',len(pairs),'day/night')
    for endpoint in ENDPOINTS:
        a=take_one(boot,endpoint=endpoint,scope='spatial',contrast='TEMPERATURE_GIVEN_RADIATION')
        b=take_one(boot,endpoint=endpoint,scope='spatial',contrast='RADIATION_GIVEN_TEMPERATURE')
        print(endpoint,'Spatial ΔR² T|R =',round(a.delta_R2,5),'R|T =',round(b.delta_R2,5))
    return qc

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--zip',dest='zip_path',type=Path,help='Original F1 ZIP archive')
    group.add_argument('--root',type=Path,help='Extracted FD_PAPER_FIGURE_DATA_F1 root directory')
    p.add_argument('--out',type=Path,default=DEFAULT_OUT,help='Output directory')
    args=p.parse_args()
    chosen_zip=args.zip_path if args.zip_path is not None else (None if args.root is not None else DEFAULT_ZIP)
    if chosen_zip is not None and not chosen_zip.is_file():
        p.error(f'F1 ZIP not found: {chosen_zip}. Use --zip to specify its location.')
    if args.root is not None and not args.root.is_dir():
        p.error(f'Extracted F1 root not found: {args.root}')
    f=FrozenData(zip_path=chosen_zip,root=args.root)
    try:
        make_plot(f,args.out)
    finally:
        f.close()

if __name__ == '__main__':
    main()
