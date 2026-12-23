#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FD-THERMAL | Figure 8 V2 | E2 versus matched non-flash-drought C0.

Four publication panels from the frozen F1 package:
(a) basin-wide E2 grid-mean pattern on MAIN_COMMON_MIN1 support;
(b) same E2 grid-mean pattern on the nested MIN3 support;
(c) event-equal E2 means with frozen, nominal 95% 200-km block intervals;
(d) E2<0 fractions at event and grid-mean levels (not causal effects).

The maps plot GRID-EQUAL within-grid mean of EVENT contrasts while panel (c)
plots EVENT-EQUAL basin estimates. Do not replace one with the other.
The MIN3 sample is geographically selective and includes ~9.15% of MAIN events.
MAIN and MIN3 are overlapping populations; their difference is not an
independent-group test. No new statistics, resampling, or C0 rematching.

Run in VS Code without CLI options (uses default Windows paths below), or:
python Figure8_FD_THERMAL_V1.py --zip FILE.zip --out DEST --boundary basin.shp
python Figure8_FD_THERMAL_V1.py --root EXTRACTED_F1_ROOT --no-boundary

Libraries: numpy, pandas, matplotlib, rasterio; geopandas for actual shp.
"""
from __future__ import annotations
from pathlib import Path as _FDPath
import sys as _FDSys
_FDSys.path.insert(0, str(_FDPath(__file__).resolve().parents[1]))
import release_config as _fd_config

import argparse
import io
import json
import math
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib import font_manager
from rasterio.io import MemoryFile

DEFAULT_ZIP = Path('./outputs/FD_PAPER_FIGURE_DATA_F1/FD_PAPER_FIGURE_DATA_F1.zip')
DEFAULT_BOUNDARY = Path(r'yellow_river_basin.shp')
DEFAULT_OUT = Path(__file__).resolve().parent / 'Figure8_V2_Output'
PREFIX = 'FD_PAPER_FIGURE_DATA_F1/'
DIR = '04_E2_C0_COMPARISON/'
GRID_DIR = '01_STUDY_AREA_AND_GRID/'
SOURCE = {
    'main_tif': DIR + 'F1_E2_MAIN_NATIVE.tif',
    'min3_tif': DIR + 'F1_E2_MIN3_NATIVE.tif',
    'ci': DIR + 'V49_E1_E3_E2_SPATIAL_BLOCK_CI.csv',
    'fraction': DIR + 'V49_SPATIAL_CONSISTENCY_AND_HETEROGENEITY.csv',
    'centroids': DIR + 'V49_MAIN_MIN3_SUPPORT_GEOGRAPHIC_CENTROIDS.csv',
    'grid': GRID_DIR + 'F1_FULL_NATIVE_GRID_LC2020_SUPPORT.csv',
    'freq_tif': '02_EVENTS_AND_OBSERVATION_SUPPORT/F1_FROZEN_PRIORITY_EVENT_FREQUENCY_NATIVE.tif',
}
INK = '#000000'
GRID_C = '#D5E0E0'
BOUND_C = '#7F9298'
MAP_BG = '#F5F8F7'
MAIN_C = '#347BA4'
MIN3_C = '#D78257'
# Negative E2 (additional daytime cooling) is blue; positive is orange.
CMAP_STOPS = [
    (0.00,'#18476E'), (.24,'#448DB8'), (.43,'#C5E1E7'),
    (.50,'#F8FAF7'), (.70,'#F0B48D'), (1.00,'#C85543')
]

class F1Reader:
    def __init__(self, zip_path=None, root=None):
        if (zip_path is None) == (root is None):
            raise ValueError('Provide one of --zip or --root, not both.')
        self.z = zipfile.ZipFile(zip_path) if zip_path is not None else None
        self.root = Path(root) if root is not None else None
        if self.z:
            bad = self.z.testzip()
            if bad: raise RuntimeError('ZIP CRC failed: ' + bad)

    def bytes(self, rel):
        return self.z.read(PREFIX + rel) if self.z else (self.root / rel).read_bytes()

    def csv(self, rel):
        return pd.read_csv(io.BytesIO(self.bytes(rel)), encoding='utf-8-sig')

    def tif(self, rel):
        if self.z:
            with MemoryFile(self.bytes(rel)) as mem, mem.open() as tif:
                return (tif.read(1,masked=True), tuple(tif.bounds), tif.transform,
                        str(tif.crs), tif.descriptions[0])
        import rasterio
        with rasterio.open(self.root/rel) as tif:
            return (tif.read(1,masked=True), tuple(tif.bounds), tif.transform,
                    str(tif.crs), tif.descriptions[0])

    def close(self):
        if self.z: self.z.close()


def set_style():
    avail = {f.name for f in font_manager.fontManager.ttflist}
    family = 'Times New Roman' if 'Times New Roman' in avail else 'Liberation Serif'
    if family != 'Times New Roman':
        warnings.warn('Times New Roman not installed here; Windows uses the requested font.')
    plt.rcParams.update({
        'font.family':family, 'font.size':15.0, 'text.color':INK,
        'axes.labelcolor':INK, 'axes.titlecolor':INK,
        'xtick.color':INK, 'ytick.color':INK, 'axes.labelsize':15.0,
        'axes.titlesize':18.0, 'axes.titleweight':'bold',
        'xtick.labelsize':13.2, 'ytick.labelsize':13.2,
        'axes.edgecolor':'#BAC9CB', 'axes.linewidth':.75,
        'grid.color':GRID_C, 'grid.linewidth':.7,
        'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'axes.unicode_minus':False,
    })
    return family


def get_data(f1):
    grid = f1.csv(SOURCE['grid'])
    if len(grid) != _fd_config.expected("intersecting_cells") or grid.site_id.nunique() != _fd_config.expected("intersecting_cells"):
        raise AssertionError('Native cells differ from the configured reference count.')
    if int(grid.sealed_validation_holdout.sum()) != 12:
        raise AssertionError('Sealed 12 cells mismatch.')
    ras = {}
    ref = None
    for key, exp, n in [('main_tif','E2_MAIN_mean_C',_fd_config.expected("primary_e2_cells")),
                        ('min3_tif','E2_MIN3_mean_C',_fd_config.expected("min3_e2_cells"))]:
        a, bounds, transform, crs, description = f1.tif(SOURCE[key])
        if str(description) != exp:
            raise AssertionError(f'Wrong GeoTIFF band 1: {key}: {description}')
        if str(crs) != 'EPSG:4326':
            raise AssertionError('Unexpected CRS: '+str(crs))
        if ref is not None and (bounds, transform, crs) != ref:
            raise AssertionError('Maps are not aligned native rasters')
        ref = (bounds, transform, crs)
        if a.count() != n:
            raise AssertionError(f'{key}: expected {n} valid grid cells, got {a.count()}')
        ras[key] = np.ma.masked_invalid(a.astype('float64'))
    freq, f_b, f_trans, f_crs, f_desc = f1.tif(SOURCE['freq_tif'])
    if (f_b,f_trans,f_crs) != ref or freq.count()!=_fd_config.expected("event_raster_cells") or int(np.ma.sum(freq)) != _fd_config.expected("selected_events"):
        raise AssertionError('Event-frequency background support incorrect')
    from rasterio.transform import rowcol
    rr, cc = rowcol(ref[1],grid.lon.to_numpy(),grid.lat.to_numpy())
    rr = np.asarray(rr); cc=np.asarray(cc)
    sealed = grid.sealed_validation_holdout.to_numpy().astype(bool)
    if any(np.any(~np.ma.getmaskarray(a)[rr[sealed],cc[sealed]]) for a in ras.values()):
        raise AssertionError('Sealed12 has an E2 grid effect!')
    if np.any((~np.ma.getmaskarray(ras['min3_tif'])) & np.ma.getmaskarray(ras['main_tif'])):
        raise AssertionError('MIN3 grid support not nested in MAIN grid support')
    if any(np.any((~np.ma.getmaskarray(a)) & np.ma.getmaskarray(freq)) for a in ras.values()):
        raise AssertionError('Unsupported grid has E2 effect')

    ci = f1.csv(SOURCE['ci'])
    ci = ci[(ci.endpoint == 'E2') & (ci.scale_km == 200) &
            (ci.interval == 'NOMINAL95_INDEPENDENT_E2_NOT_SIMULTANEOUS')].copy()
    if set(ci.analysis) != {'MAIN_COMMON_MIN1','MIN3'} or len(ci)!=2:
        raise AssertionError('No unique E2 main/MIN3 nominal 200km CI')
    ci = ci.set_index('analysis')
    counts = f1.csv(SOURCE['fraction']).set_index('analysis')
    centroids = f1.csv(SOURCE['centroids']).set_index('analysis')
    for key,n_events,n_sites in [('MAIN_COMMON_MIN1',_fd_config.expected("primary_e2_events"),_fd_config.expected("primary_e2_cells")),('MIN3',_fd_config.expected("min3_e2_events"),_fd_config.expected("min3_e2_cells"))]:
        if (int(ci.loc[key,'n_events'])!=n_events or
            int(ci.loc[key,'n_sites'])!=n_sites or
            int(counts.loc[key,'n_supported_sites'])!=n_sites or
            int(centroids.loc[key,'n_events']) != n_events):
            raise AssertionError('F1 E2 cohort count mismatch: '+key)
    if abs(ci.loc['MAIN_COMMON_MIN1','estimate']+_fd_config.expected("primary_e2_magnitude"))>1e-8:
        raise AssertionError('Frozen E2 main effect mismatch')
    if abs(ci.loc['MIN3','estimate']+_fd_config.expected("min3_e2_magnitude"))>1e-8:
        raise AssertionError('Frozen E2 MIN3 effect mismatch')
    return ras,ref[0],freq,ci,counts,centroids


def get_boundary(path):
    if not path: return None
    if not Path(path).is_file():
        warnings.warn('Basin SHP is unavailable here; using native-grid footprint.')
        return None
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise ImportError('Accurate basin boundary requires geopandas') from exc
    g = gpd.read_file(path)
    if g.crs is None or g.empty:
        raise ValueError('Actual basin polygon CRS missing or boundary empty')
    return g.to_crs('EPSG:4326').boundary


def footprint(ax, arr, bounds):
    l,b,r,t = bounds
    rows,cols = arr.shape
    x=np.linspace(l+(r-l)/(2*cols), r-(r-l)/(2*cols),cols)
    y=np.linspace(t-(t-b)/(2*rows), b+(t-b)/(2*rows),rows)
    ax.contour(x,y,(~np.ma.getmaskarray(arr)).astype(float),levels=[.5],
               colors=[BOUND_C],linewidths=.48,alpha=.72,zorder=9)


def plot_map(ax, data, freq, bounds, title, subtitle, boundary, cmap, norm):
    l,b,r,t = bounds
    ax.set_facecolor(MAP_BG)
    # Only cells in the hydrologically supported footprint are eligible for
    # displaying a faint background; unqualified E2 cells are NOT zeros.
    base=np.ma.masked_where(np.ma.getmaskarray(freq),np.ones(freq.shape,dtype=float))
    ax.imshow(base,extent=(l,r,b,t),origin='upper',interpolation='nearest',
              cmap=LinearSegmentedColormap.from_list('missing_support',['#E9F0F0','#E9F0F0']),
              vmin=0,vmax=2,zorder=1)
    im=ax.imshow(data,extent=(l,r,b,t),origin='upper',interpolation='nearest',
                 norm=norm,cmap=cmap,zorder=3)
    ax.set_xlim(l-.10,r+.10);ax.set_ylim(b-.12,t+.12)
    asp=1.0/math.cos(math.radians((b+t)/2))
    ax.set_aspect(asp,adjustable='box');ax.set_anchor('C')
    ax.set_xticks([96,100,104,108,112,116,119]);ax.set_yticks([32,34,36,38,40,42])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:.0f}°E'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,p:f'{y:.0f}°N'))
    ax.tick_params(length=2.4,pad=3)
    ax.grid(True,linewidth=.58,color=GRID_C,alpha=.85)
    ax.set_axisbelow(True)
    if boundary is None:
        footprint(ax,freq,bounds)
    else:
        boundary.plot(ax=ax, color=BOUND_C, linewidth=.60, alpha=.72, zorder=9)
    ax.set_xlim(l-.10,r+.10);ax.set_ylim(b-.12,t+.12)
    ax.set_aspect(asp,adjustable='box')
    ax.set_title(title,loc='left',fontsize=17.3,pad=9,weight='bold',color=INK)
    ax.text(.50,.015,subtitle,ha='center',va='bottom',transform=ax.transAxes,
            fontsize=13.5,color=INK,zorder=12,
            bbox=dict(boxstyle='round,pad=.29',facecolor='white',alpha=.94,edgecolor='none'))
    return im


def plot_effect(ax,ci):
    k=['MAIN_COMMON_MIN1','MIN3']; ys=[1,0]
    names=['Main','MIN3']
    cols=[MAIN_C,MIN3_C]
    for y,key,name,c in zip(ys,k,names,cols):
        r=ci.loc[key]
        m,lo,hi=map(float,[r.estimate,r.ci_low,r.ci_high])
        ax.plot([lo,hi],[y,y],color=c,lw=3.5,solid_capstyle='round',zorder=3)
        ax.plot([lo,lo],[y-.09,y+.09],color=c,lw=2,zorder=3)
        ax.plot([hi,hi],[y-.09,y+.09],color=c,lw=2,zorder=3)
        ax.scatter([m],[y],color=c,s=210,zorder=4,edgecolor='white',linewidth=1.3)
        ax.text(-4.43,y+.28,f'{name}  ·  n = {int(r.n_events):,}',fontsize=13.8,weight='bold',va='center')
        ax.text(-1.82,y, f'{m:+.2f}°C',ha='left',va='center',fontsize=14.8,weight='bold')
    ax.set_xlim(-4.57,-1.15);ax.set_ylim(-.45,1.55)
    ax.set_yticks([])
    ax.set_xticks([-4.5,-4,-3.5,-3,-2.5,-2])
    ax.set_xlabel('Event-equal E2 contrast (°C)',labelpad=8)
    ax.grid(axis='x',alpha=.7,linewidth=.65,zorder=0)
    ax.spines[['left','right','top']].set_visible(False)
    ax.set_title('(c)  Matched-reference effect',loc='left',pad=17)
    # Nominal 200-km-block confidence intervals are specified in the caption.


def plot_consistency(ax,counts):
    keys=['MAIN_COMMON_MIN1','MIN3']
    main=counts.loc[keys[0]]; min3=counts.loc[keys[1]]
    vals=np.array([
        [float(main.negative_median_fraction),float(min3.negative_median_fraction)],
        [float(main.negative_mean_fraction),float(min3.negative_mean_fraction)]
    ])*100
    # median fractions are fractions of sites whose event median is negative.
    cats=['Negative grid median','Negative grid mean']
    ys=np.arange(2)
    for i,(v1,v2) in enumerate(vals):
        ax.barh(ys[i]+.19,v1,height=.33,color=MAIN_C,alpha=.91,zorder=3)
        ax.barh(ys[i]-.19,v2,height=.33,color=MIN3_C,alpha=.91,zorder=3)
        ax.text(v1+1.0,ys[i]+.19,f'{v1:.1f}%',fontsize=13.6,va='center',weight='bold')
        ax.text(v2+1.0,ys[i]-.19,f'{v2:.1f}%',fontsize=13.6,va='center',weight='bold')
    ax.set_xlim(0,99);ax.set_ylim(-.65,1.74)
    ax.set_yticks(ys);ax.set_yticklabels(cats)
    ax.set_xlabel('Share of supported native grid cells (%)',labelpad=8)
    ax.xaxis.set_major_locator(MaxNLocator(5,integer=True))
    ax.grid(axis='x',alpha=.72,zorder=0)
    ax.spines[['top','right','left']].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=MAIN_C,label='Main'),Patch(color=MIN3_C,label='MIN3')],
              loc='upper left',bbox_to_anchor=(0.0,1.05),frameon=False,ncol=2,
              fontsize=13.2,handlelength=1.25)
    ax.set_title('(d)  Spatial direction consistency',loc='left',pad=17)


def make_figure(f1, output, boundary_path):
    font=set_style()
    ras,bounds,freq,ci,counts,centroids=get_data(f1)
    boundary=get_boundary(boundary_path)
    both=np.concatenate([ras[k].compressed() for k in ['main_tif','min3_tif']])
    p2,p98=np.percentile(both,[2,98]);lo=math.floor(p2*10)/10;hi=math.ceil(p98*10)/10
    if not lo<0<hi: raise AssertionError('E2 needs zero-centered scale')
    cmap=LinearSegmentedColormap.from_list('E2_cooling',CMAP_STOPS,N=256)
    cmap.set_bad((0,0,0,0))
    norm=TwoSlopeNorm(vcenter=0,vmin=lo,vmax=hi)

    fig=plt.figure(figsize=(13.9,9.3),facecolor='white')
    gs=fig.add_gridspec(2,2,left=.081,right=.965,top=.945,bottom=.122,
                        width_ratios=[1.0,1.0],height_ratios=[1.10,.88],
                        wspace=.29,hspace=.47)
    a=fig.add_subplot(gs[0,0]);b=fig.add_subplot(gs[0,1])
    c=fig.add_subplot(gs[1,0]);d=fig.add_subplot(gs[1,1])
    sm=plot_map(a,ras['main_tif'],freq,bounds,'(a) E2 | Matched-date sample',
                f'{_fd_config.expected("primary_e2_cells"):,} supported grid cells' ,
                boundary,cmap,norm)
    plot_map(b,ras['min3_tif'],freq,bounds,'(b) E2 | MIN3 sample',
             f'{_fd_config.expected("min3_e2_cells"):,} supported grid cells' ,
             boundary,cmap,norm)
    plot_effect(c,ci)
    plot_consistency(d,counts)
    # Position the single shared horizontal bar between the map and the stats
    # rows; both maps use exactly the same zero and clipping limits.
    fig.canvas.draw()
    posa=a.get_position();posb=b.get_position();posc=c.get_position()
    bar_y=(min(posa.y0,posb.y0)+max(posc.y1,d.get_position().y1))/2-.009
    cax=fig.add_axes([.288,bar_y,.48,.014])
    # Exactly five readable ticks, including zero; avoid adjacent near-zero labels.
    ticks=np.linspace(lo,hi,5)
    ticks[np.argmin(np.abs(ticks))]=0.0
    ticks=np.unique(np.round(ticks, 2))
    cb=fig.colorbar(sm,cax=cax,orientation='horizontal',extend='both',ticks=ticks)
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p: f'{x:.1f}'))
    cb.ax.tick_params(labelsize=12.5,length=2.5,pad=2,color=INK,labelcolor=INK)
    cb.ax.set_title('Grid-mean E2 (°C) · FD − C0',fontsize=13.6,color=INK,pad=7,weight='bold')
    cb.outline.set_edgecolor('#B8C7C9')

    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    stem=out/'Figure8_E2_ReferenceContrast_V2'
    for ext in ['png','pdf','svg']:
        kw={'dpi':600} if ext=='png' else {}
        fig.savefig(str(stem)+'.'+ext,bbox_inches='tight',pad_inches=.12,
                    facecolor='white',**kw)
    # Report actual axes positions for renderer audit.
    qc={
      'frozen_n_events':_fd_config.expected("selected_events"), 'native_sites':_fd_config.expected("intersecting_cells"),'sealed_sites':12,
      'main':{'n_events':_fd_config.expected("primary_e2_events"),'n_sites':_fd_config.expected("primary_e2_cells"),'estimate':float(ci.loc['MAIN_COMMON_MIN1','estimate']),
              'ci_200km':[float(ci.loc['MAIN_COMMON_MIN1','ci_low']),float(ci.loc['MAIN_COMMON_MIN1','ci_high'])],
              'negative_site_mean_fraction':float(counts.loc['MAIN_COMMON_MIN1','negative_mean_fraction'])},
      'min3':{'n_events':_fd_config.expected("min3_e2_events"),'n_sites':_fd_config.expected("min3_e2_cells"),'estimate':float(ci.loc['MIN3','estimate']),
              'ci_200km':[float(ci.loc['MIN3','ci_low']),float(ci.loc['MIN3','ci_high'])],
              'negative_site_mean_fraction':float(counts.loc['MIN3','negative_mean_fraction'])},
      'min3_retention_of_main_events':_fd_config.expected("min3_e2_events")/_fd_config.expected("primary_e2_events"),
      'event_weighted_latitude_deg':{
         k:float(centroids.loc[k,'event_weighted_mean_lat']) for k in ['MAIN_COMMON_MIN1','MIN3']},
      'color_scale':{'p2':float(p2),'p98':float(p98),'vmin':lo,'vcenter':0,'vmax':hi},
      'font':font, 'boundary':str(boundary_path) if boundary is not None else 'native hydrology footprint only',
      'panels':{'a':'E2 native MAIN grid means','b':'E2 native MIN3 grid means',
                'c':'event-equal means + nominal 200 km blocks CI',
                'd':'grid mean/median sign proportions'},
      'ci_note':'E2 independent nominal 95% block CI; MAIN and MIN3 nested and NOT independent groups',
      'outputs':[str(stem)+'.'+ext for ext in ('png','pdf','svg')],
    }
    (out/'Figure8_V2_QC.json').write_text(json.dumps(qc,ensure_ascii=False,indent=2),encoding='utf-8')
    plt.close(fig)
    print('FIGURE 8 V2 SUCCESS: '+str(stem))
    print(json.dumps(qc,ensure_ascii=False,indent=2))


def main():
    parser=argparse.ArgumentParser(description='FD-THERMAL Figure 8 E2 reference comparison')
    src=parser.add_mutually_exclusive_group()
    src.add_argument('--zip',type=Path,default=None,help='Original F1 zip file')
    src.add_argument('--root',type=Path,default=None,help='Extracted F1 root directory')
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--boundary',type=Path,default=DEFAULT_BOUNDARY)
    parser.add_argument('--no-boundary',action='store_true')
    args=parser.parse_args()
    zip_path=args.zip if args.zip is not None else (DEFAULT_ZIP if args.root is None else None)
    if zip_path is not None and not zip_path.is_file():
        raise FileNotFoundError(f'F1 ZIP missing: {zip_path}')
    f1=F1Reader(zip_path=zip_path,root=args.root)
    try:
        make_figure(f1,args.out,None if args.no_boundary else args.boundary)
    finally:f1.close()

if __name__=='__main__':
    main()
