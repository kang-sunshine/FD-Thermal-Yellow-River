#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FD-THERMAL | Figure 5 V3 | Six spatial panels of thermal response.

3 rows = POST4_10, POST11_30, POST31_60 (days since frozen tSM anchor).
2 columns = E1 (daytime LST anomaly change), E3 (paired night-minus-day
           LST anomaly change). Each panel maps original, event-mean
           native-grid values from frozen V4.8; no interpolation or refitting.

IMPORTANT SCIENTIFIC BOUNDARIES
- The map cells represent within-site event mean changes, while panel
  annotations refer to basin-wide EVENT-EQUAL estimates from V4.8.
- Each endpoint/phase has its own support cohort: maps must not be interpreted
  as a within-event longitudinal sequence or directly subtracted.
- E3 uses native physical-day paired observations, with conditional nighttime
  QC recovery, not strictly native-QC-only nighttime LST.
- The map color scale is fixed within a COLUMN using pooled P2/P98 from the
  three stage maps. Display clipping changes no data.
- No confidence intervals are drawn: later stages have no comparable frozen
  200-km block intervals, and the columns contain unequal support sets.

Windows: VS Code click-to-run works with DEFAULT_ZIP and DEFAULT_BOUNDARY.
Optional CLI: --zip PATH or --root PATH, --out DIR, --boundary PATH, --no-boundary
Dependencies: numpy, pandas, matplotlib, rasterio, geopandas (for actual SHP).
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
from matplotlib.ticker import FuncFormatter
from matplotlib import font_manager
from rasterio.io import MemoryFile

# ----------------------- ACTUAL USER PATHS -----------------------
DEFAULT_ZIP = Path('./outputs/FD_PAPER_FIGURE_DATA_F1/FD_PAPER_FIGURE_DATA_F1.zip')
DEFAULT_BOUNDARY = Path(r'yellow_river_basin.shp')
DEFAULT_OUT = Path(__file__).resolve().parent / 'Figure5_V3_Output'

PFX = 'FD_PAPER_FIGURE_DATA_F1/'
D3 = '03_E1_E3_THERMAL_RESPONSE/'
D1 = '01_STUDY_AREA_AND_GRID/'
STAGE_CSV = D3 + 'V48_MAIN_EFFECT_ESTIMATES.csv'
GRID_CSV = D1 + 'F1_FULL_NATIVE_GRID_LC2020_SUPPORT.csv'
FREQ_TIF = '02_EVENTS_AND_OBSERVATION_SUPPORT/F1_FROZEN_PRIORITY_EVENT_FREQUENCY_NATIVE.tif'
STAGES = [
    ('POST4_10', '4–10 days after recovery'),
    ('POST11_30', '11–30 days after recovery'),
    ('POST31_60', '31–60 days after recovery'),
]
EP = ('E1', 'E3')

# Colorblind-aware color anchors; zero is physically neutral white.
E1_ANCHORS = [
    (0.00, '#17466F'), (0.23, '#317CAD'), (0.44, '#8EC8D1'),
    (0.50, '#F8FAF7'), (0.77, '#F1B08E'), (1.00, '#CE5B4B')
]
E3_ANCHORS = [
    (0.00, '#506FA9'), (0.26, '#9FB8D6'), (0.50, '#FAFAF6'),
    (0.73, '#F3B26F'), (1.00, '#B8504B')
]
INK = '#000000'
MAP_BG = '#F5F8F7'
GRIDLINE = '#D9E4E2'
BOUNDARY_COLOR = '#899BA3'


class F1:
    def __init__(self, zip_path=None, root=None):
        if (zip_path is None) == (root is None):
            raise ValueError('Provide exactly one ZIP or extracted F1 root.')
        self.zip_path = Path(zip_path) if zip_path else None
        self.z = zipfile.ZipFile(self.zip_path) if self.zip_path else None
        self.root = Path(root) if root else None
        if self.z:
            bad = self.z.testzip()
            if bad:
                raise RuntimeError(f'Corrupt ZIP member: {bad}')

    def read(self, relative):
        return self.z.read(PFX + relative) if self.z else (self.root / relative).read_bytes()

    def csv(self, relative):
        return pd.read_csv(io.BytesIO(self.read(relative)), encoding='utf-8-sig')

    def tif(self, relative):
        if self.z:
            with MemoryFile(self.read(relative)) as mf, mf.open() as ds:
                return (ds.read(1, masked=True), tuple(ds.bounds),
                        ds.transform, str(ds.crs), ds.descriptions[0])
        import rasterio
        with rasterio.open(self.root / relative) as ds:
            return (ds.read(1, masked=True), tuple(ds.bounds),
                    ds.transform, str(ds.crs), ds.descriptions[0])

    def close(self):
        if self.z:
            self.z.close()


def style():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = 'Times New Roman' if 'Times New Roman' in fonts else 'Liberation Serif'
    if family != 'Times New Roman':
        warnings.warn('Times New Roman unavailable here; will use it on Windows.')
    plt.rcParams.update({
        'font.family':family, 'font.size':15.0,
        'text.color':INK, 'axes.labelcolor':INK, 'axes.titlecolor':INK,
        'xtick.color':INK, 'ytick.color':INK,
        'axes.labelsize':14.0, 'axes.titlesize':17.5, 'axes.titleweight':'bold',
        'xtick.labelsize':13.0, 'ytick.labelsize':13.0,
        'axes.edgecolor':'#C4D1CF', 'axes.linewidth':0.65,
        'figure.facecolor':'white', 'axes.facecolor':'white',
        'savefig.facecolor':'white', 'grid.color':GRIDLINE,
        'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none',
        'axes.unicode_minus':False,
    })
    return family


def load_data(f1):
    grid = f1.csv(GRID_CSV)
    results = f1.csv(STAGE_CSV)
    freq, b0, t0, c0, _ = f1.tif(FREQ_TIF)
    if len(grid) != _fd_config.expected("intersecting_cells") or grid.site_id.nunique() != _fd_config.expected("intersecting_cells"):
        raise AssertionError('Native geometry index differs from the configured reference.')
    if int(grid.sealed_validation_holdout.sum()) != 12:
        raise AssertionError('Sealed12 index mismatch.')
    if int(np.ma.sum(freq)) != _fd_config.expected("selected_events"):
        raise AssertionError('Frozen event count mismatch in F1 raster.')
    if freq.count() != _fd_config.expected("event_raster_cells"):
        raise AssertionError('Hydrology support cell count mismatch.')
    if c0 != 'EPSG:4326':
        raise AssertionError(f'Unexpected raster CRS: {c0}')

    raster = {}
    info = {}
    from rasterio.transform import rowcol
    rr, cc = rowcol(t0, grid.lon.to_numpy(), grid.lat.to_numpy())
    rr = np.asarray(rr); cc = np.asarray(cc)
    for ep in EP:
        for phase, _ in STAGES:
            path = D3 + f'F1_{ep}_{phase}_NATIVE.tif'
            image, bounds, transform, crs, desc = f1.tif(path)
            if (bounds, transform, crs) != (b0, t0, c0):
                raise AssertionError(f'Unexpected raster georeferencing: {path}')
            if desc != f'{ep}_{phase}_mean_C':
                raise AssertionError(f'Not the official mean band: {path} / {desc}')
            rows = results[(results.endpoint == ep) & (results.phase == phase)]
            if len(rows) != 1:
                raise AssertionError(f'Missing/duplicate frozen stage result: {ep}/{phase}')
            row = rows.iloc[0]
            if int(image.count()) != int(row.n_sites):
                raise AssertionError(f'Map support count mismatch: {ep}/{phase}')
            # Compare site support mask to the frozen index and preserve sealed NA.
            # Every supported site must be within the hydrology support footprint.
            valid = ~np.ma.getmaskarray(image)
            if np.any(valid & np.ma.getmaskarray(freq)):
                raise AssertionError(f'Effect shown on missing hydrology cell: {ep}/{phase}')
            sealed = grid.sealed_validation_holdout.to_numpy().astype(bool)
            if np.any(valid[rr[sealed], cc[sealed]]):
                raise AssertionError('Sealed12 non-NA science value was detected.')
            v = image.compressed().astype(float)
            raster[(ep,phase)] = image
            info[(ep,phase)] = {
                'estimate':float(row.estimate), 'n_events':int(row.n_events),
                'n_sites':int(row.n_sites),
                'positive_fraction':float(row.grid_mean_fraction_positive),
                'negative_fraction':float(row.grid_mean_fraction_negative),
                'min_grid':float(v.min()), 'max_grid':float(v.max()),
                'source':path,
            }
    if info[('E1','POST4_10')]['n_events'] != _fd_config.expected("primary_e1_events"):
        raise AssertionError('Early E1 frozen n mismatch')
    if info[('E3','POST4_10')]['n_events'] != _fd_config.expected("primary_e3_events"):
        raise AssertionError('Early E3 frozen n mismatch')
    if abs(info[('E1','POST4_10')]['estimate'] + _fd_config.expected("post1_e1_magnitude")) > 1e-8:
        raise AssertionError('Frozen early E1 mean mismatch')
    if abs(info[('E3','POST4_10')]['estimate'] - _fd_config.expected("post1_e3_mean")) > 1e-8:
        raise AssertionError('Frozen early E3 mean mismatch')
    return grid, raster, info, freq, b0


def read_boundary(shapefile):
    if shapefile is None:
        return None
    if not Path(shapefile).is_file():
        warnings.warn(f'Shapefile not found, using grid-support outline: {shapefile}')
        return None
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise ImportError('For the real Yellow River Basin boundary: pip install geopandas') from exc
    g = gpd.read_file(shapefile)
    if g.empty or g.crs is None:
        raise ValueError('Boundary file is empty or lacks a defined CRS.')
    return g.to_crs('EPSG:4326').boundary


def footprint_line(ax, freq, bounds):
    valid = (~np.ma.getmaskarray(freq)).astype(float)
    h,w = valid.shape
    l,b,r,t = bounds
    x = np.linspace(l + (r-l)/(2*w), r - (r-l)/(2*w), w)
    y = np.linspace(t - (t-b)/(2*h), b + (t-b)/(2*h), h)
    ax.contour(x,y,valid,levels=[.5],colors=[BOUNDARY_COLOR],
               linewidths=.44,alpha=.7,zorder=7)


def fixed_scale(rasters, endpoint):
    all_values = np.concatenate([rasters[(endpoint, phase)].compressed().astype(float)
                                 for phase, _ in STAGES])
    lo, hi = np.percentile(all_values, [2,98])
    # A decimal precision 0.1 degrees C retains data-driven pooled P2/P98.
    # Expand (rather than shrink) to a clean label and avoid clipping quantile values.
    lo = math.floor(float(lo)*10)/10
    hi = math.ceil(float(hi)*10)/10
    if not lo < 0 < hi:
        raise ValueError(f'Expected diverging thermal anomaly scale: {endpoint} {lo} {hi}')
    return lo, hi, [float(x) for x in np.percentile(all_values,[2,50,98])]


def render_panel(ax, image, bounds, title, meta, norm, cm, boundary, freq,
                 longitude_ticks, latitude_ticks):
    l,b,r,t = bounds
    ax.set_facecolor(MAP_BG)
    m = ax.imshow(np.ma.masked_invalid(image.astype(float)),
                  extent=[l,r,b,t], origin='upper',
                  interpolation='nearest', cmap=cm, norm=norm, zorder=3)
    ax.set_xlim(l-.18, r+.18)
    ax.set_ylim(b-.12, t+.12)
    midlat = 0.5*(b+t)
    ax.set_aspect(1/math.cos(math.radians(midlat)), adjustable='box')
    ax.set_anchor('C')
    ax.set_xticks(longitude_ticks)
    ax.set_yticks(latitude_ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:.0f}°E'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:f'{y:.0f}°N'))
    ax.tick_params(axis='x', labelbottom=True, length=2.3, pad=3)
    ax.tick_params(axis='y', labelleft=True, length=2.3, pad=3)
    ax.grid(True, color=GRIDLINE, alpha=.78, linewidth=.55, zorder=1)
    ax.set_axisbelow(True)
    if boundary is not None:
        boundary.plot(ax=ax, color=BOUNDARY_COLOR, lw=.50, alpha=.72, zorder=8)
    else:
        footprint_line(ax, freq, bounds)
    # GeoPandas plotting may autoscale the axes: restore the identical spatial
    # extent and physical aspect ratio in all six panels.
    ax.set_xlim(l-.18, r+.18)
    ax.set_ylim(b-.12, t+.12)
    ax.set_aspect(1/math.cos(math.radians(midlat)), adjustable='box')
    ax.set_title(title, loc='left', pad=10, fontsize=17.0, fontweight='bold', color=INK)
    # Label as EVENT-EQUAL basin estimate: not the simple mean of grid values.
    sign = '+' if meta['estimate']>0 else ''
    summary = f"Basin mean {sign}{meta['estimate']:.2f}°C   |   {meta['n_events']:,} events"
    ax.text(.5,.015, summary, transform=ax.transAxes,
            fontsize=12.7, color=INK, ha='center', va='bottom',
            bbox=dict(boxstyle='round,pad=.28',facecolor='white',edgecolor='none',alpha=.92),
            zorder=10)
    return m


def make_colorbar(fig, axis, cmap, norm, ep):
    """Single elongated HORIZONTAL colorbar below the last map of each column."""
    pos = axis.get_position()
    bar_width = pos.width * 0.88
    bar_left = pos.x0 + (pos.width - bar_width) / 2
    # Keep clear of the bottom-panel longitude tick labels.
    cax = fig.add_axes([bar_left, 0.054, bar_width, 0.013])
    lo, hi = norm.vmin, norm.vmax
    ticks = sorted(set(float(v) for v in (lo, round(lo * 0.5, 1),
                                         0.0, round(hi * 0.5, 1), hi)))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                      cax=cax, orientation='horizontal', extend='both', ticks=ticks)
    cb.ax.tick_params(labelsize=12.6, colors=INK, length=2.2, pad=3)
    cb.ax.set_title(f'{ep} response (°C)', fontsize=13.2,
                    color=INK, pad=5, fontweight='bold')
    cb.outline.set_edgecolor('#BDC8C8')
    cb.outline.set_linewidth(.55)



def draw(f1, output, boundary_file=None):
    family = style()
    grid,rasters,info,freq,bounds = load_data(f1)
    boundary = read_boundary(boundary_file)
    scale = {ep: fixed_scale(rasters,ep) for ep in EP}
    norm = {ep:TwoSlopeNorm(vmin=scale[ep][0],vcenter=0,vmax=scale[ep][1]) for ep in EP}
    cmap = {
        'E1': LinearSegmentedColormap.from_list('E1_cool_to_warm', E1_ANCHORS),
        'E3': LinearSegmentedColormap.from_list('E3_cool_to_warm', E3_ANCHORS)
    }
    for cm in cmap.values():
        cm.set_bad((0,0,0,0))
    # Six equally sized geographic maps. Horizontal bars use the saved space
    # underneath the last row; no manuscript notes are placed inside the figure.
    fig = plt.figure(figsize=(14.0, 13.0), facecolor='white')
    gs = fig.add_gridspec(
        3, 2, left=.055, right=.977, top=.918, bottom=.147,
        wspace=.013, hspace=.275
    )
    axes=np.array([[fig.add_subplot(gs[i,j]) for j in range(2)] for i in range(3)])
    lon_ticks=[96,102,108,114,120]
    lat_ticks=[32,35,38,41]
    for i,(phase, time_label) in enumerate(STAGES):
        for j,ep in enumerate(EP):
            name=f'({chr(ord("a")+i*2+j)})  {time_label}'
            render_panel(axes[i,j],rasters[(ep,phase)],bounds,name,
                         info[(ep,phase)],norm[ep],cmap[ep],boundary,freq,
                         lon_ticks,lat_ticks)
    fig.canvas.draw()  # map axes adopt their final geographic aspect ratio
    for j,ep in enumerate(EP):
        column = axes[0,j].get_position()
        fig.text(column.x0 + column.width*.5, .969,
                 ('DAYTIME LST ANOMALY CHANGE  |  E1' if ep=='E1'
                  else 'DAY–NIGHT THERMAL ASYMMETRY  |  E3'),
                 ha='center',va='top',fontsize=17.3,weight='bold',color=INK)
        make_colorbar(fig,axes[2,j],cmap[ep],norm[ep],ep)
    out=Path(output)
    out.mkdir(parents=True,exist_ok=True)
    stem=out/'Figure5_SixMap_ThermalReorganization_V3'
    for ext,kwargs in [('.png',{'dpi':600}),('.pdf',{}),('.svg',{})]:
        fig.savefig(str(stem)+ext,bbox_inches='tight',pad_inches=.12,
                    facecolor='white',**kwargs)
    plt.close(fig)
    qc={
        'status':'PASS','figure':'Figure 5 V3, six native-grid spatial maps',
        'font':family,
        'events_frozen':_fd_config.expected("selected_events"),'site_index_count':len(grid),'sealed_sites':12,
        'boundary':str(boundary_file) if boundary is not None else 'native-grid support contour (preview fallback)',
        'scale_fixed_by_column':True,
        'layout':'tight 3x2; longitude and latitude on all six maps; longer horizontal column-end colorbars; no footer notes',
        'scale_method':'P2/P98 pooled over three mapped stages in each column; outward rounded to 0.1 C',
        'color_scales':{ep:{'min':scale[ep][0],'max':scale[ep][1],
                            'pooled_P2_median_P98':scale[ep][2]} for ep in EP},
        'panels':{f'{ep}_{phase}':info[(ep,phase)] for ep in EP for phase,_ in STAGES},
        'scientific_notes':[
            'No interpolation or changes to frozen cell values',
            'Maps are site-level event mean, labels are basin-wide event-equal means',
            'Different phase cohorts; maps do not prove within-event trajectory',
            'No 200km intervals asserted for the late stages',
            'E3 nighttime LST uses conditional QC recovery',
        ],
        'files':[str(stem)+s for s in ('.png','.pdf','.svg')]
    }
    (out/'Figure5_V3_QC.json').write_text(json.dumps(qc,ensure_ascii=False,indent=2),encoding='utf-8')
    print('FIGURE 5 V3 PASS:',stem)
    print(json.dumps({k:qc[k] for k in ['color_scales','font','boundary','files']},ensure_ascii=False,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs=p.add_mutually_exclusive_group()
    inputs.add_argument('--zip',dest='zip_path',default=None,help='F1 original ZIP')
    inputs.add_argument('--root',default=None,help='Extracted F1 root')
    p.add_argument('--out',default=str(DEFAULT_OUT))
    p.add_argument('--boundary',default=str(DEFAULT_BOUNDARY))
    p.add_argument('--no-boundary',action='store_true',help='Use native-grid outline')
    args=p.parse_args()
    input_zip=args.zip_path if args.zip_path else (None if args.root else str(DEFAULT_ZIP))
    boundary=None if args.no_boundary else args.boundary
    f1=F1(zip_path=input_zip,root=args.root)
    try:
        draw(f1,args.out,boundary)
    finally:
        f1.close()


if __name__ == '__main__':
    main()
