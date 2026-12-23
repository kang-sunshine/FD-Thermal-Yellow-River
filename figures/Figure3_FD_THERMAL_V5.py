#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 3 V5 | Flash-drought occurrence and observational support.

Run directly in VS Code, or use optional CLI overrides:
    python Figure3_FD_THERMAL_V5.py
    python Figure3_FD_THERMAL_V5.py --zip "./FD_PAPER_FIGURE_DATA_F1.zip"
    python Figure3_FD_THERMAL_V5.py --root "./FD_PAPER_FIGURE_DATA_F1"

Inputs are the F1 frozen data package; no events, estimands, or models are recomputed.
Requires numpy, pandas, matplotlib, rasterio; geopandas for the SHP basin outline.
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
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FuncFormatter, MaxNLocator
from rasterio.io import MemoryFile
import rasterio

# ---------- User settings: edit here only if the local paths change ----------
DEFAULT_ZIP = Path('./outputs/FD_PAPER_FIGURE_DATA_F1/FD_PAPER_FIGURE_DATA_F1.zip')
DEFAULT_BOUNDARY = Path(r'yellow_river_basin.shp')
DEFAULT_OUTPUT = Path(__file__).resolve().parent / 'Figure3_Output'

# Nature-inspired scientific palette (based on the user-provided color reference).
COLOR = {
    'blue': '#3E8AC9', 'teal': '#497A6E', 'mint': '#7CC4B3',
    'seafoam': '#A7DCD6', 'violet': '#637FCC', 'lavender': '#A5B2E3',
    'coral': '#E07B4F', 'red': '#D95B5B', 'sage': '#B7C8BD',
    'text': '#000000', 'secondary': '#000000', 'grid': '#DFE5E8',
}
ZIP_PREFIX = 'FD_PAPER_FIGURE_DATA_F1/'
EVENT_DIR = '02_EVENTS_AND_OBSERVATION_SUPPORT/'
GRID_DIR = '01_STUDY_AREA_AND_GRID/'


class F1Reader:
    def __init__(self, zip_path=None, root=None):
        if (zip_path is None) == (root is None):
            raise ValueError('Choose exactly one source: ZIP file or extracted F1 root.')
        self.zf = zipfile.ZipFile(zip_path) if zip_path is not None else None
        self.root = Path(root) if root is not None else None
        if self.zf:
            damaged = self.zf.testzip()
            if damaged:
                raise RuntimeError(f'Corrupted ZIP member: {damaged}')

    def data(self, relative):
        if self.zf:
            return self.zf.read(ZIP_PREFIX + relative)
        return (self.root / relative).read_bytes()

    def csv(self, relative):
        return pd.read_csv(io.BytesIO(self.data(relative)), encoding='utf-8-sig')

    def tif(self, relative):
        raw = self.data(relative)
        with MemoryFile(raw) as mf, mf.open() as ds:
            return ds.read(1, masked=True), ds.bounds, str(ds.crs)

    def close(self):
        if self.zf:
            self.zf.close()


def configure_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    # On the user's Windows environment, Times New Roman is installed.
    family = 'Times New Roman' if 'Times New Roman' in names else 'Liberation Serif'
    if family != 'Times New Roman':
        warnings.warn('Times New Roman is unavailable; using Liberation Serif in this environment.')
    plt.rcParams.update({
        'font.family': family, 'font.size': 15.0, 'text.color': 'black',
        'axes.titlesize': 17.6, 'axes.titleweight': 'bold', 'axes.titlecolor': 'black',
        'axes.labelsize': 14.0, 'axes.labelcolor': 'black',
        'axes.edgecolor': '#B9C7CE', 'axes.linewidth': 0.8,
        'xtick.labelsize': 12.9, 'ytick.labelsize': 12.9,
        'xtick.color': 'black', 'ytick.color': 'black', 'legend.labelcolor': 'black',
        'grid.color': COLOR['grid'], 'grid.linewidth': 0.75,
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'pdf.fonttype': 42,
        'ps.fonttype': 42, 'svg.fonttype': 'none',
        'mathtext.fontset': 'stix', 'axes.unicode_minus': False,
    })
    return family


def read_and_check(reader):
    annual = reader.csv(EVENT_DIR + 'F1_EVENTS_BY_FROZEN_YEAR.csv').sort_values('year')
    monthly = reader.csv(EVENT_DIR + 'F1_EVENTS_BY_ONSET_AND_RECOVERY_CALENDAR_MONTH.csv')
    support = reader.csv(EVENT_DIR + 'V412_SAMPLE_SUPPORT_SUMMARY.csv').set_index('target')
    grid = reader.csv(GRID_DIR + 'F1_FULL_NATIVE_GRID_LC2020_SUPPORT.csv')
    raster, bounds, crs = reader.tif(EVENT_DIR + 'F1_FROZEN_PRIORITY_EVENT_FREQUENCY_NATIVE.tif')

    total = int(annual.n_events.sum())
    assert total == _fd_config.expected("selected_events") and annual.year.astype(int).tolist() == list(range(2001, 2025))
    assert len(grid) == _fd_config.expected("intersecting_cells") and int(grid.sealed_validation_holdout.sum()) == 12
    assert crs == 'EPSG:4326' and raster.count() == _fd_config.expected("event_raster_cells")
    assert int(np.ma.sum(raster)) == total
    assert set(monthly.date_definition.unique()) == {'RAPID_START_ONSET', 'TSM_RECOVERY_ANCHOR'}
    for key in ['RAPID_START_ONSET', 'TSM_RECOVERY_ANCHOR']:
        assert int(monthly.loc[monthly.date_definition.eq(key), 'n_events'].sum()) == total
    for endpoint, size in [('E1', _fd_config.expected("primary_e1_events")), ('E3', _fd_config.expected("primary_e3_events")), ('E2', _fd_config.expected("primary_e2_events"))]:
        assert int(support.loc[endpoint, 'n_events']) == size
    return annual, monthly, support, grid, raster, bounds, total


def plot_basin_boundary(ax, filepath):
    if filepath is None:
        return 'native grid extent (no independent watershed boundary)'
    import geopandas as gpd
    basin = gpd.read_file(filepath)
    if basin.crs is None:
        raise ValueError('Basin SHP is missing CRS; please define its actual CRS first.')
    basin = basin.to_crs('EPSG:4326')
    basin.boundary.plot(ax=ax, color='#849EA2', linewidth=0.54, alpha=0.70, zorder=7)
    return str(filepath)


def panel_a(ax, raster, bounds, grid, boundary):
    data = np.ma.masked_invalid(raster.astype(float))
    vmax = float(np.percentile(data.compressed(), 98))
    # Enhanced-contrast sequential palette: low-to-high frequency remains ordered.
    cmap = LinearSegmentedColormap.from_list('NatureTealBlueViolet', [
        (0.00, '#EFF7F3'), (0.15, '#BDE4D7'),
        (0.30, '#72C9B8'), (0.50, '#249B9D'),
        (0.70, '#2784BF'), (0.85, '#5964AF'),
        (1.00, '#683C8A'),
    ], N=256).copy()
    # Missing cells stay transparent and reveal the pale geographic grid background.
    cmap.set_bad((1, 1, 1, 0))
    # Pale coordinate grid behind native cells; no raster interpolation.
    ax.set_facecolor('#F3F8F6')
    ax.set_axisbelow(True)
    image = ax.imshow(data, origin='upper', interpolation='nearest',
                      extent=[bounds.left, bounds.right, bounds.bottom, bounds.top],
                      norm=Normalize(vmin=0, vmax=vmax, clip=True), cmap=cmap, zorder=2)
    if boundary is not None:
        b_status = plot_basin_boundary(ax, boundary)
    else:
        valid = ~np.ma.getmaskarray(data)
        xx = np.linspace(bounds.left + (bounds.right - bounds.left)/(2*valid.shape[1]),
                         bounds.right - (bounds.right - bounds.left)/(2*valid.shape[1]), valid.shape[1])
        yy = np.linspace(bounds.top - (bounds.top - bounds.bottom)/(2*valid.shape[0]),
                         bounds.bottom + (bounds.top - bounds.bottom)/(2*valid.shape[0]), valid.shape[0])
        ax.contour(xx, yy, valid.astype(float), levels=[0.5],
                   colors=['#849EA2'], linewidths=0.48, alpha=0.62, zorder=4)
        b_status = 'native grid support outline (not a watershed polygon)'
    ax.set_xlim(bounds.left - 0.06, bounds.right + 0.06)
    ax.set_ylim(bounds.bottom - 0.04, bounds.top + 0.04)
    ax.set_aspect(1 / math.cos(math.radians(float(grid.lat.median()))), adjustable='box')
    ax.set_anchor('N')
    ax.set_xticks([96, 100, 104, 108, 112, 116, 119])
    ax.set_yticks([32, 34, 36, 38, 40, 42])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:g}°E'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:g}°N'))
    ax.set_xticks(np.arange(96, 120, 1), minor=True)
    ax.set_yticks(np.arange(32, 43, 1), minor=True)
    ax.grid(which='major', color='#DCE6E3', linewidth=.42, alpha=.52, zorder=1)
    ax.grid(which='minor', color='#E8F0ED', linewidth=.24, alpha=.42, zorder=1)
    ax.tick_params(length=2.5, pad=3)
    ax.tick_params(which='minor', length=0)
    ax.set_title('(a)  Flash-drought frequency (2001–2024)', loc='left', pad=7)
    # Outside inset: the colorbar no longer takes width away from the map.
    # It sits in the reserved inter-panel gutter rather than shrinking panel (a).
    colorbar_axis = ax.inset_axes([1.026, 0.025, 0.025, 0.95])
    cb = ax.figure.colorbar(image, cax=colorbar_axis, extend='max',
                            ticks=[0, 4, 8, 12, 16])
    cb.set_label('Events/cell', fontsize=12.4, labelpad=3)
    cb.ax.tick_params(labelsize=12.0, length=2, pad=2)
    cb.outline.set_edgecolor(COLOR['sage'])
    return vmax, b_status


def panel_b(ax, annual):
    year = annual.year.to_numpy()
    events = annual.n_events.to_numpy()
    sites = annual.n_sites.to_numpy()
    ax.bar(year, events, width=.74, color=COLOR['blue'], alpha=.92,
           label='Events', zorder=3)
    ax.plot(year, sites, color=COLOR['coral'], linewidth=2.0,
            marker='o', markersize=3.9, markerfacecolor='white',
            markeredgewidth=1.1, label='Affected cells', zorder=4)
    avg = float(events.mean())
    ax.axhline(avg, color=COLOR['secondary'], lw=1, ls=(0, (4, 3)), zorder=2)
    ax.text(.985, .94, f'Mean {avg:,.0f} yr$^{{-1}}$', transform=ax.transAxes,
            ha='right', va='top', fontsize=11.8, color=COLOR['secondary'])
    ax.set_xlim(2000.2, 2024.85)
    ax.set_ylim(0, max(events.max(), sites.max()) * 1.18)
    ax.set_xticks([2001, 2005, 2009, 2013, 2017, 2021, 2024])
    ax.tick_params(axis='x', rotation=0)
    ax.set_ylabel('Annual count')
    ax.grid(axis='y', zorder=0)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('(b)  Interannual variability', loc='left', pad=7)
    ax.legend(frameon=False, loc='upper left', ncol=2, fontsize=11.8,
              handlelength=1.6, columnspacing=1.15)


def panel_c(ax, monthly):
    months = np.arange(1, 13)
    onset = (monthly[monthly.date_definition.eq('RAPID_START_ONSET')]
             .groupby('calendar_month').n_events.sum().reindex(months, fill_value=0).to_numpy())
    recovery = (monthly[monthly.date_definition.eq('TSM_RECOVERY_ANCHOR')]
                .groupby('calendar_month').n_events.sum().reindex(months, fill_value=0).to_numpy())
    width = .37
    ax.bar(months - width/2, onset, width, color=COLOR['blue'], alpha=.93,
           label='Rapid-development onset', zorder=3)
    ax.bar(months + width/2, recovery, width, color=COLOR['coral'], alpha=.95,
           label='Soil-moisture recovery', zorder=3)
    maxval = max(onset.max(), recovery.max())
    ax.set_ylim(0, maxval * 1.25)
    ax.set_xlim(.45, 12.55)
    ax.set_xticks(months, ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                           'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    ax.tick_params(axis='x', labelsize=12.6)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x/1000:g}k' if x >= 1000 else f'{x:g}'))
    ax.set_ylabel('Event count')
    ax.set_xlabel('Calendar month')
    ax.grid(axis='y', zorder=0)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('(c)  Seasonal timing', loc='left', pad=8)
    ax.legend(frameon=False, loc='upper left', fontsize=12.2,
              handlelength=1.25, labelspacing=.35)
    # Exact peak counts are reported in the main text/caption, avoiding unreadable bar labels.


def panel_d(ax, support, frozen):
    rows = [
        ('Identified flash-drought events', frozen, None, COLOR['sage']),
        ('E1  |  Daytime', int(support.loc['E1', 'n_events']), 'E1', COLOR['blue']),
        ('E3  |  Day–night', int(support.loc['E3', 'n_events']), 'E3', COLOR['teal']),
        ('E2  |  FD vs. C0', int(support.loc['E2', 'n_events']), 'E2', COLOR['coral']),
    ]
    positions = [3.70, 2.56, 1.42, 0.28]
    for y, (label, total, endpoint, color) in zip(positions, rows):
        ax.barh(y, total, height=.24, color=color, alpha=.94, zorder=3)
        ax.text(300, y+.27, label, ha='left', va='bottom',
                fontsize=13.2, weight='bold', color=COLOR['text'])
        ax.text(total + 700, y, f'{total:,}', ha='left', va='center',
                fontsize=13.2, weight='bold', color=COLOR['text'])
        if endpoint is not None:
            s = support.loc[endpoint]
            context = (f"Terra {int(s['Terra_supported_events']):,}   |   "
                       f"Aqua {int(s['Aqua_supported_events']):,}   |   "
                       f"MIN3 {int(s['MIN3_events']):,}")
            ax.text(300, y-.29, context, ha='left', va='top',
                    fontsize=11.55, color=COLOR['secondary'])
    ax.set_xlim(0, 78000)
    ax.set_ylim(-.55, 4.32)
    ax.set_yticks([])
    ax.set_xticks([0, 20000, 40000, 60000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x/1000:.0f}k'))
    ax.set_xlabel('Number of events')
    ax.grid(axis='x', zorder=0)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.set_title('(d)  Thermal-response sample support', loc='left', pad=8)


def produce_figure(reader, output_dir, boundary):
    font = configure_font()
    annual, monthly, support, grid, raster, bounds, frozen = read_and_check(reader)
    fig = plt.figure(figsize=(13.2, 8.4), facecolor='white')
    gs = fig.add_gridspec(2, 2, left=.068, right=.975, bottom=.078, top=.935,
                          width_ratios=[1.25, 1.0], height_ratios=[1.20, 1.0],
                          hspace=.29, wspace=.32)
    axa = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, 0]); axd = fig.add_subplot(gs[1, 1])
    cap, boundary_used = panel_a(axa, raster, bounds, grid, boundary)
    panel_b(axb, annual)
    panel_c(axc, monthly)
    panel_d(axd, support, frozen)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / 'Figure3_FlashDrought_Occurrence_Support_V5'
    for ext in ['.png', '.pdf', '.svg']:
        options = {'dpi': 600} if ext == '.png' else {}
        fig.savefig(str(base) + ext, facecolor='white', bbox_inches='tight',
                    pad_inches=.10, **options)
    plt.close(fig)

    quality = {
        'version': 'V5', 'total_priority_events': frozen,
        'native_grid_sites': len(grid),
        'sealed_sites': int(grid.sealed_validation_holdout.sum()),
        'raster_valid_sites': int(raster.count()),
        'event_frequency_sum': int(np.ma.sum(raster)),
        'frequency_min_max': [int(raster.min()), int(raster.max())],
        'map_P98': cap, 'layout': 'enlarged_map_top_row_V5', 'time_axis_years': len(annual),
        'year_event_sum': int(annual.n_events.sum()),
        'calendar_totals': {k: int(v) for k, v in
                            monthly.groupby('date_definition').n_events.sum().items()},
        'endpoint_events': {e: int(support.loc[e, 'n_events']) for e in ['E1', 'E3', 'E2']},
        'boundary': boundary_used,
        'font': font,
        'outputs': [str(base) + s for s in ['.png', '.pdf', '.svg']],
    }
    (output_dir / 'Figure3_V5_QC.json').write_text(
        json.dumps(quality, ensure_ascii=False, indent=2), encoding='utf-8')
    print('FIGURE 3 V5 SUCCESS:', base)
    print(json.dumps(quality, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(description='Draw FD-THERMAL Figure 3 V5 using verified F1 package.')
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--zip', dest='zip_path', default=None, help='F1 ZIP path')
    group.add_argument('--root', default=None, help='Unzipped F1 folder')
    ap.add_argument('--boundary', default=None, help='Override basin SHP path')
    ap.add_argument('--no-boundary', action='store_true', help='Use grid-support outline only')
    ap.add_argument('--out', default=str(DEFAULT_OUTPUT), help='Output directory')
    args = ap.parse_args()

    if args.root is not None:
        src_kw = {'root': args.root}
    else:
        if args.zip_path:
            chosen = Path(args.zip_path)
        elif DEFAULT_ZIP.is_file():
            chosen = DEFAULT_ZIP
        else:
            local = Path(__file__).resolve().parent / 'FD_PAPER_FIGURE_DATA_F1.zip'
            chosen = local if local.is_file() else Path('FD_PAPER_FIGURE_DATA_F1.zip')
        if not chosen.is_file():
            raise FileNotFoundError(f'F1 ZIP not found: {chosen}\nPass --zip or edit DEFAULT_ZIP.')
        src_kw = {'zip_path': chosen}

    if args.no_boundary:
        boundary = None
    elif args.boundary:
        boundary = Path(args.boundary)
        if not boundary.is_file():
            raise FileNotFoundError(f'Basin boundary SHP not found: {boundary}')
    elif DEFAULT_BOUNDARY.is_file():
        boundary = DEFAULT_BOUNDARY
    else:
        boundary = None
        warnings.warn('Default local SHP not accessible here; drawing grid-support outline instead.')

    reader = F1Reader(**src_kw)
    try:
        produce_figure(reader, args.out, boundary)
    finally:
        reader.close()


if __name__ == '__main__':
    main()
