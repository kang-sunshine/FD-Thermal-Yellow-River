#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FD-THERMAL Figure 7 V2 | Event-matched attenuation and interannual stage variation.

Paper-science rules:
  (a,b) Fixed V4.8 pairwise COMMON_EVENT_SATELLITE_EARLY_LATE estimates.
        Each comparison has its OWN matched cohort, not one 3-stage cohort.
        Confidence intervals are nominal 95% site-ID cluster bootstrap,
        not the V4.9 200-km E1/E3 simultaneous inference family.
  (c,d) Fixed annual PHASE-SPECIFIC estimates, with varying eligible cohorts.
        These are observational year-by-stage patterns, NOT event trajectories.
  No re-estimation, refitting, interpolation, smoothing, or invented CI.

VS Code click-to-run: the local Windows F1 ZIP path is configured below.
CLI alternative: python Figure7_FD_THERMAL_V1.py --zip '...zip' --out '...'
Dependencies: numpy pandas matplotlib; no pyarrow/geopandas required.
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
from matplotlib import colors, font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

DEFAULT_ZIP = Path('./outputs/FD_PAPER_FIGURE_DATA_F1/FD_PAPER_FIGURE_DATA_F1.zip')
DEFAULT_OUT = Path(__file__).resolve().parent / 'Figure7_V2_Output'
BASE = 'FD_PAPER_FIGURE_DATA_F1/03_E1_E3_THERMAL_RESPONSE/'
PAIRED = BASE + 'V48_WITHIN_EVENT_EARLY_LATE_STAGE_DIFFERENCES.csv'
ANNUAL = BASE + 'V48_TEMPORAL_STAGE_RESULTS.csv'
INK = '#000000'
BLUE = '#357DB5'
ORANGE = '#D97851'
SAGE = '#367C70'
NAVY = '#254F7B'
GRID = '#E4E9EB'
PHASES = ['POST4_10','POST11_30','POST31_60']
PHASE_LABELS = ['4–10 d','11–30 d','31–60 d']
COMPARISONS = ['POST11_30_MINUS_POST4_10','POST31_60_MINUS_POST4_10']


def read_frozen_csv(z, name):
    if name not in z.namelist():
        raise FileNotFoundError(f'F1 source absent: {name}')
    return pd.read_csv(io.BytesIO(z.read(name)),encoding='utf-8-sig')


def configure_font():
    installed={f.name for f in font_manager.fontManager.ttflist}
    family='Times New Roman' if 'Times New Roman' in installed else 'Liberation Serif'
    if family!='Times New Roman':
        warnings.warn('Times New Roman unavailable here; Windows uses Times New Roman.')
    plt.rcParams.update({
        'font.family': family, 'font.size': 15.0,
        'axes.titlesize': 18.1, 'axes.titleweight':'bold',
        'axes.labelsize': 14.7, 'xtick.labelsize': 13.2, 'ytick.labelsize': 13.4,
        'text.color':INK,'axes.labelcolor':INK,'axes.titlecolor':INK,
        'xtick.color':INK,'ytick.color':INK,
        'axes.edgecolor':'#BBC5C9','axes.linewidth':0.8,
        'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
        'grid.color':GRID,'grid.linewidth':0.75,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'axes.unicode_minus':False,
    })
    return family


def read_and_verify(z):
    paired=read_frozen_csv(z,PAIRED)
    annual=read_frozen_csv(z,ANNUAL)
    if len(paired)!=4:
        raise AssertionError(f'Expected 4 frozen matched comparisons, got {len(paired)}')
    data={}
    expected={
      ('E1','POST11_30_MINUS_POST4_10'):(_fd_config.expected("e1_matched_post2"),_fd_config.expected("paired_e1_post2_events")),
      ('E1','POST31_60_MINUS_POST4_10'):(_fd_config.expected("e1_matched_post3"),_fd_config.expected("paired_e1_post3_events")),
      ('E3','POST11_30_MINUS_POST4_10'):(-_fd_config.expected("e3_matched_post2_magnitude"),_fd_config.expected("paired_e3_post2_events")),
      ('E3','POST31_60_MINUS_POST4_10'):(-_fd_config.expected("e3_matched_post3_magnitude"),_fd_config.expected("paired_e3_post3_events")),
    }
    for key,(value,n) in expected.items():
        row=paired[(paired.endpoint==key[0])&(paired.comparison==key[1])]
        if len(row)!=1:
            raise AssertionError(f'Unexpected matched comparison: {key}')
        row=row.iloc[0]
        if abs(float(row.estimate)-value)>1e-5 or int(row.n_events)!=n:
            raise AssertionError(f'Frozen value or support differs: {key}')
        if str(row.support)!='COMMON_EVENT_SATELLITE_EARLY_LATE':
            raise AssertionError('Paired cohort definition differs')
        if not (float(row.ci_low)<float(row.estimate)<float(row.ci_high)):
            raise AssertionError('CI containment failure')
        data[key]=row
    years=[str(i) for i in range(2001,2025)]
    matrices={}
    annual_year=annual[annual.period.astype(str).isin(years)].copy()
    for ep in ['E1','E3']:
        sample=annual_year[annual_year.endpoint.eq(ep)]
        if len(sample)!=72:
            raise AssertionError(f'Expected 72 annual stage records for {ep}, got {len(sample)}')
        for yy in years:
            for ph in PHASES:
                if len(sample[(sample.period.astype(str)==yy)&(sample.phase==ph)])!=1:
                    raise AssertionError(f'Missing or duplicate annual record: {ep} {yy} {ph}')
        mat=np.vstack([
            sample.set_index(['phase','period']).loc[[(ph,yy) for yy in years],'estimate'].to_numpy(dtype=float)
            for ph in PHASES
        ])
        if not np.isfinite(mat).all():
            raise AssertionError(f'Nonfinite annual means: {ep}')
        matrices[ep]=mat
    return paired,annual_year,data,matrices


def simplify(ax,axis='x'):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,ls='-',lw=.8,alpha=.8,zorder=0)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(length=3.2,pad=5)


def rows():
    # Visually separated E1 and E3 groups; no crossover of scientific meaning.
    return [('E1',COMPARISONS[0],3.3,'11–30 vs 4–10 d'),
            ('E1',COMPARISONS[1],2.4,'31–60 vs 4–10 d'),
            ('E3',COMPARISONS[0],1.0,'11–30 vs 4–10 d'),
            ('E3',COMPARISONS[1],0.1,'31–60 vs 4–10 d')]


def row_shading(ax):
    ax.axhspan(1.98,3.79,facecolor='#F2F7FA',alpha=.82,edgecolor='none',zorder=0)
    ax.axhspan(-.34,1.49,facecolor='#FBF5F1',alpha=.90,edgecolor='none',zorder=0)
    ax.axhline(1.74,color='#BEC8CA',lw=1.1,zorder=1)


def panel_a(ax, rec):
    row_shading(ax)
    for ep,comparison,y,label in rows():
        r=rec[(ep,comparison)];v=float(r.estimate)
        color=BLUE if ep=='E1' else ORANGE
        ax.plot([float(r.ci_low),float(r.ci_high)],[y,y],lw=3.5,color=color,
                solid_capstyle='round',zorder=4)
        ax.vlines([float(r.ci_low),float(r.ci_high)],y-.095,y+.095,
                  color=color,lw=2,zorder=4)
        ax.scatter([v],[y],s=155,c=[color],edgecolors='white',linewidths=1.2,zorder=5)
        txt=f'{v:+.2f}'
        if ep=='E1':
            ax.text(v+.17,y,txt,ha='left',va='center',fontsize=14.2,fontweight='bold')
        else:
            ax.text(v-.17,y,txt,ha='right',va='center',fontsize=14.2,fontweight='bold')
    ax.axvline(0,color='#88969D',lw=1.15,ls=(0,(4,4)),zorder=2)
    ax.set_ylim(-.55,3.87);ax.set_xlim(-2.15,2.25)
    ax.set_yticks([p[2] for p in rows()],[p[3] for p in rows()],fontsize=12.8)
    ax.set_xlabel('Matched later − early response (°C)',labelpad=9)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.set_title('(a) Matched-response attenuation',loc='left',pad=13)
    simplify(ax,'x')
    ax.text(-2.11,3.76,'E1  |  daytime cooling',fontsize=12.8,weight='bold',va='bottom',ha='left',color=INK)
    ax.text(-2.11,1.44,'E3  |  day–night asymmetry',fontsize=12.8,weight='bold',va='bottom',ha='left',color=INK)


def panel_b(ax, rec):
    row_shading(ax)
    for ep,comparison,y,_ in rows():
        r=rec[(ep,comparison)]
        # 'Same direction' means positive attenuation for E1, negative for E3.
        p=100*float(r.event_fraction_same_direction)
        s=100*float(r.grid_fraction_same_direction)
        ax.plot([p,s],[y,y],color='#AEBBC0',lw=3.2,solid_capstyle='round',zorder=3)
        ax.scatter([p],[y],s=165,c=[BLUE if ep=='E1' else ORANGE],
                   marker='o',edgecolors='white',linewidths=1.0,zorder=5)
        ax.scatter([s],[y],s=170,c=['#3B8275'],marker='D',
                   edgecolors='white',linewidths=1.0,zorder=5)
        ax.text(p-.95,y-.22,f'{p:.1f}%',ha='center',va='top',fontsize=12.0)
        ax.text(s+.30,y+.20,f'{s:.1f}%',ha='center',va='bottom',fontsize=12.0)
    ax.set_xlim(52,97);ax.set_ylim(-.55,3.87)
    ax.set_yticks([p[2] for p in rows()],[f'n = {int(rec[(p[0],p[1])].n_events):,}' for p in rows()],fontsize=12.6)
    ax.set_xlabel('Share showing attenuation (%)',labelpad=9)
    ax.set_title('(b) Event and grid-cell agreement',loc='left',pad=13)
    ax.set_xticks([55,65,75,85,95])
    simplify(ax,'x')
    legend=[Line2D([0],[0],color=BLUE,marker='o',lw=0,ms=9,label='Events'),
            Line2D([0],[0],color='#3B8275',marker='D',lw=0,ms=9,label='Sites')]
    ax.legend(handles=legend,frameon=False,ncol=2,fontsize=12.4,loc='upper left',
              bbox_to_anchor=(.015,.985),borderaxespad=0,handletextpad=.35,columnspacing=.8)


def thermal_cmap(ep):
    # Common zero is meaningful, and color limits are FIXED across all 24 years
    # and all three phases WITHIN an endpoint; no per-row/column rescaling.
    if ep=='E1':
        cols=['#1F5784','#5896C2','#B7D8E8','#F7F7F3','#E4A28C','#C66A54']
        cm=colors.LinearSegmentedColormap.from_list('E1_annual',cols,N=256)
        norm=colors.TwoSlopeNorm(vmin=-3.6,vcenter=0,vmax=+2.0)
    else:
        cols=['#5275A7','#A9C6DA','#F7F6EE','#F6C79E','#E89666','#BD5746']
        cm=colors.LinearSegmentedColormap.from_list('E3_annual',cols,N=256)
        norm=colors.TwoSlopeNorm(vmin=-1.5,vcenter=0,vmax=+4.0)
    return cm,norm


def panel_heatmap(fig,ax,mat,ep,label):
    cmap,norm=thermal_cmap(ep)
    img=ax.imshow(mat,origin='upper',aspect='auto',cmap=cmap,norm=norm,interpolation='nearest')
    # Subtle cell boundaries retain original annual values; no smoothing.
    ax.set_xticks(np.arange(-.5,24,1),minor=True)
    ax.set_yticks(np.arange(-.5,3,1),minor=True)
    ax.grid(which='minor',color='white',lw=.48,alpha=.57)
    ax.tick_params(which='minor',bottom=False,left=False)
    ticks=[0,3,6,9,12,15,18,21,23]
    ax.set_xticks(ticks,[str(2001+i) for i in ticks],rotation=0,fontsize=12.3)
    ax.set_yticks([0,1,2],PHASE_LABELS,fontsize=12.9)
    ax.set_xlabel('Event year',labelpad=8)
    ax.set_title(label,loc='left',pad=13)
    ax.tick_params(length=0,pad=6)
    for side in ['top','right','bottom','left']:
        ax.spines[side].set_visible(False)
    cb=fig.colorbar(img,ax=ax,orientation='horizontal',fraction=.063,pad=.23,
                    aspect=38,shrink=.93)
    cb.set_label(f'{ep} phase-specific mean (°C)',fontsize=13.8,labelpad=5,color=INK)
    cb.ax.tick_params(labelsize=12.6,length=2.7,color=INK)
    cb.outline.set_visible(False)
    cb.set_ticks([-3,-2,-1,0,1,2] if ep=='E1' else [-1,0,1,2,3,4])
    return img


def create_figure(out, paired, annual, rec, matrices, font):
    # Top focuses on actual matched comparisons; bottom illustrates annual
    # heterogeneity with explicitly NON-MATCHED phase-specific populations.
    fig=plt.figure(figsize=(13.5,9.0),facecolor='white')
    gs=fig.add_gridspec(2,2,left=.14,right=.975,bottom=.075,top=.962,
                        width_ratios=[1.10,1.0],height_ratios=[1.06,.94],
                        wspace=.37,hspace=.38)
    ax1=fig.add_subplot(gs[0,0]);ax2=fig.add_subplot(gs[0,1])
    ax3=fig.add_subplot(gs[1,0]);ax4=fig.add_subplot(gs[1,1])
    panel_a(ax1,rec)
    panel_b(ax2,rec)
    panel_heatmap(fig,ax3,matrices['E1'],'E1','(c) Annual daytime response (E1)')
    panel_heatmap(fig,ax4,matrices['E3'],'E3','(d) Annual day–night response (E3)')
    # Do not add a big header or bottom footnote: scientific interval and cohort
    # definitions belong in the manuscript caption and accompanying README.
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    stem=out/'Figure7_MatchedStage_Attenuation_AnnualVariability_V2'
    for ext in ['png','pdf','svg']:
        path=str(stem)+'.'+ext
        if ext=='png':fig.savefig(path,dpi=600,facecolor='white',bbox_inches='tight',pad_inches=.12)
        else:fig.savefig(path,facecolor='white',bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
    qc={
       'data_source':'F1 locked V48 CSVs; no new estimates',
       'font':font,
       'cohort_definitions':{'a_b':'within-event and satellite pairwise matched cohorts',
           'c_d':'annual phase-specific, varying eligible cohorts; not paired longitudinal'},
       'interval_definition':'nominal 95% site_id cluster Bootstrap, not 200 km family simultaneous CI',
       'matched_comparisons':[
            {'endpoint':ep,'comparison':phase,'estimate_degC':float(rec[(ep,phase)].estimate),
            'n_events':int(rec[(ep,phase)].n_events),'n_sites':int(rec[(ep,phase)].n_sites),
            'ci_low':float(rec[(ep,phase)].ci_low),'ci_high':float(rec[(ep,phase)].ci_high),
            'event_fraction_attenuation':float(rec[(ep,phase)].event_fraction_same_direction),
            'grid_fraction_attenuation':float(rec[(ep,phase)].grid_fraction_same_direction)}
              for ep in ['E1','E3'] for phase in COMPARISONS],
       'annual_years':24,
       'annual_minmax_degC':{ep:[float(matrices[ep].min()),float(matrices[ep].max())] for ep in ['E1','E3']},
       'annual_support_same_across_phases':False,
       'file_stem':str(stem),
    }
    (out/'Figure7_V2_QC.json').write_text(json.dumps(qc,indent=2,ensure_ascii=False),encoding='utf-8')
    return stem,qc


def main():
    ap=argparse.ArgumentParser(description='Figure 7 | matched phase attenuation and annual stage variability')
    ap.add_argument('--zip',default=str(DEFAULT_ZIP),help='Path to original F1 ZIP')
    ap.add_argument('--out',default=str(DEFAULT_OUT),help='Output directory')
    args=ap.parse_args()
    if not Path(args.zip).is_file():
        raise FileNotFoundError(f'F1 ZIP not found: {args.zip}; pass --zip "<real path>"')
    font=configure_font()
    with zipfile.ZipFile(args.zip) as z:
        bad=z.testzip()
        if bad is not None:raise RuntimeError(f'ZIP CRC error: {bad}')
        paired,annual,rec,matrices=read_and_verify(z)
    stem,qc=create_figure(args.out,paired,annual,rec,matrices,font)
    print('FIGURE 7 V2 SUCCESS:',stem)
    print(json.dumps(qc,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
