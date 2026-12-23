#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 4 V4 — MODIS observation support for flash-drought thermal analysis.

Three-panel, journal-ready layout:
  a) Large native-grid map: fraction of frozen priority events with eligible E3
     same-satellite, same-physical-day daytime/nighttime paired observations;
  b) Terra/Aqua support by recovery window for E1 and E3;
  c) Annual eligible fractions for E1, E3, and E2.

Data are read directly from the frozen F1 archive. No main effects, events,
matching, QA decisions or uncertainty intervals are recomputed. Nighttime
conditional-QC provenance is verified in the QC output; it is not a figure panel.

Windows / VS Code: simply run this file, no arguments needed.
CLI override examples:
  python Figure4_FD_THERMAL_V4.py --zip "./FD_PAPER_FIGURE_DATA_F1.zip"
  python Figure4_FD_THERMAL_V4.py --root "./FD_PAPER_FIGURE_DATA_F1"
  python Figure4_FD_THERMAL_V4.py --no-boundary

Dependencies: numpy, pandas, matplotlib, rasterio; geopandas for SHP boundary.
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

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize, ListedColormap, BoundaryNorm
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable
from rasterio.io import MemoryFile
from rasterio.transform import rowcol

# -----------------------------------------------------------------------------
# 1. USER PATHS — already configured for this project on Windows
# -----------------------------------------------------------------------------
DEFAULT_ZIP = Path('./outputs/FD_PAPER_FIGURE_DATA_F1/FD_PAPER_FIGURE_DATA_F1.zip')
DEFAULT_BOUNDARY = Path(
    r'yellow_river_basin.shp'
)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / 'Figure4_V4_Output'
PFX = 'FD_PAPER_FIGURE_DATA_F1/'
EVENT_DIR = '02_EVENTS_AND_OBSERVATION_SUPPORT/'
GRID_DIR = '01_STUDY_AREA_AND_GRID/'

# Nature-inspired restrained color palette. Every letter/number is black.
COL = {
    'blue': '#3E8AC9',
    'coral': '#E07B4F',
    'forest': '#497A6E',
    'violet': '#637FCC',
    'pale': '#F4F8F5',
    'grid': '#DCE7E5',
    'outline': '#B4C6C5',
    'black': '#000000',
}


class F1Reader:
    """Read frozen F1 files from ZIP without unpacking, or from an extracted root."""

    def __init__(self, zip_path: Path | None = None, root: Path | None = None):
        if (zip_path is None) == (root is None):
            raise ValueError('Supply exactly one of ZIP or extracted root.')
        self.zip_handle = zipfile.ZipFile(zip_path, 'r') if zip_path else None
        self.root = Path(root) if root else None
        if self.zip_handle is not None:
            bad_member = self.zip_handle.testzip()
            if bad_member is not None:
                raise RuntimeError(f'ZIP CRC failed: {bad_member}')

    def read(self, relative_path: str) -> bytes:
        if self.zip_handle:
            return self.zip_handle.read(PFX + relative_path)
        return (self.root / relative_path).read_bytes()

    def csv(self, relative_path: str) -> pd.DataFrame:
        return pd.read_csv(io.BytesIO(self.read(relative_path)), encoding='utf-8-sig')

    def raster(self, relative_path: str):
        import rasterio
        if self.zip_handle:
            with MemoryFile(self.read(relative_path)) as memfile:
                with memfile.open() as source:
                    return (source.read(1, masked=True), source.transform,
                            source.bounds, str(source.crs))
        with rasterio.open(self.root / relative_path) as source:
            return (source.read(1, masked=True), source.transform,
                    source.bounds, str(source.crs))

    def close(self):
        if self.zip_handle:
            self.zip_handle.close()


def set_publication_style() -> str:
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = 'Times New Roman' if 'Times New Roman' in available else 'Liberation Serif'
    if family != 'Times New Roman':
        warnings.warn('Times New Roman unavailable here; preview uses Liberation Serif. '
                      'Windows output will use Times New Roman.')
    plt.rcParams.update({
        'font.family': family,
        'font.size': 15.2,
        'text.color': 'black',
        'axes.titlesize': 16.8,
        'axes.titleweight': 'bold',
        'axes.titlecolor': 'black',
        'axes.labelsize': 14.0,
        'axes.labelcolor': 'black',
        'xtick.labelsize': 13.2,
        'ytick.labelsize': 13.2,
        'xtick.color': 'black',
        'ytick.color': 'black',
        'legend.fontsize': 12.5,
        'legend.labelcolor': 'black',
        'axes.edgecolor': '#C2CCCD',
        'axes.linewidth': 0.75,
        'grid.color': COL['grid'],
        'grid.linewidth': 0.60,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'axes.unicode_minus': False,
    })
    return family


def load_verified_data(reader: F1Reader):
    grid = reader.csv(GRID_DIR + 'F1_NATIVE_GRID_E1_E3_E2_LC_SUPPORT.csv')
    years = reader.csv(EVENT_DIR + 'F1_EVENTS_BY_FROZEN_YEAR.csv').sort_values('year')
    year_support = reader.csv(EVENT_DIR + 'V412_SUPPORT_BY_YEAR_AND_SOURCE.csv')
    windows = reader.csv(EVENT_DIR + 'V48_SUPPORT_AND_MISSINGNESS.csv')
    night_qc = reader.csv(EVENT_DIR + 'V48_NIGHT_QC_PROVENANCE_SUMMARY.csv')
    main = reader.csv(EVENT_DIR + 'V412_SAMPLE_SUPPORT_SUMMARY.csv').set_index('target')
    raster, transform, bounds, crs = reader.raster(
        EVENT_DIR + 'F1_FROZEN_PRIORITY_EVENT_FREQUENCY_NATIVE.tif')

    assert len(grid) == _fd_config.expected("intersecting_cells") and grid.site_id.nunique() == _fd_config.expected("intersecting_cells")
    assert int(grid.sealed_validation_holdout.sum()) == 12
    assert years.year.astype(int).tolist() == list(range(2001, 2025))
    assert int(years.n_events.sum()) == _fd_config.expected("selected_events")
    assert str(crs) == 'EPSG:4326'
    assert raster.count() == _fd_config.expected("event_raster_cells") and int(np.ma.sum(raster)) == _fd_config.expected("selected_events")
    assert int(grid.frozen_priority_events.fillna(0).sum()) == _fd_config.expected("selected_events")
    assert len(windows) == 12 and (windows.design_events == _fd_config.expected("selected_events")).all()
    assert set(windows.phase.unique()) == {'POST4_10', 'POST11_30', 'POST31_60'}
    for target, n in [('E1', _fd_config.expected("primary_e1_events")), ('E3', _fd_config.expected("primary_e3_events")), ('E2', _fd_config.expected("primary_e2_events"))]:
        assert int(main.loc[target, 'n_events']) == n
        actual = year_support.loc[year_support.target.eq(target), 'n_events'].sum()
        assert int(actual) == n
    # Original night-QC provenance is validated, not reclassified as native strict QC.
    assert len(night_qc) == 12
    assert night_qc.actual_pair_reference_count.gt(0).all()
    assert (night_qc.actual_pair_reference_count ==
            night_qc.recovery_positive_reference_count).all()
    assert (night_qc.native_temperature_available_reference_count == 0).all()

    return grid, years, year_support, windows, night_qc, main, raster, transform, bounds


def draw_basin_outline(ax, shp: Path | None, raster, bounds) -> str:
    if shp is not None:
        try:
            import geopandas as gpd
        except ImportError as exc:
            raise ImportError('Install geopandas to draw the actual basin Shapefile.') from exc
        basin = gpd.read_file(str(shp))
        if basin.crs is None:
            raise ValueError('The basin Shapefile has no CRS; refusing to guess.')
        basin.to_crs('EPSG:4326').boundary.plot(
            ax=ax, color=COL['outline'], linewidth=0.48, alpha=.70, zorder=8)
        return str(shp)

    # Only a visual fallback for environments without the user's actual SHP.
    native_valid = ~np.ma.getmaskarray(raster)
    nrow, ncol = native_valid.shape
    x = np.linspace(bounds.left + (bounds.right - bounds.left)/(2*ncol),
                    bounds.right - (bounds.right - bounds.left)/(2*ncol), ncol)
    y = np.linspace(bounds.top - (bounds.top - bounds.bottom)/(2*nrow),
                    bounds.bottom + (bounds.top - bounds.bottom)/(2*nrow), nrow)
    ax.contour(x, y, native_valid.astype(float), levels=[.5],
               colors=[COL['outline']], linewidths=.45, alpha=.68, zorder=8)
    return 'Native-grid contour fallback (not independent basin boundary)'


def panel_a(ax, grid, raster, transform, bounds, shp):
    """Percentage of PRIORITY EVENTS with eligible paired E3, by native grid."""
    numerator = grid.E3_POST4_10_n_events.fillna(0).to_numpy(float)
    denominator = grid.frozen_priority_events.fillna(0).to_numpy(float)
    sealed = grid.sealed_validation_holdout.astype(bool).to_numpy()
    eligible = (~sealed) & (denominator > 0)
    ratio = np.full(len(grid), np.nan, dtype=float)
    ratio[eligible] = numerator[eligible] / denominator[eligible]
    assert int(numerator.sum()) == _fd_config.expected("primary_e3_events")
    assert np.isfinite(ratio[eligible]).all()
    assert ((ratio[eligible] >= 0) & (ratio[eligible] <= 1)).all()
    rr, cc = rowcol(transform, grid.lon.to_numpy(), grid.lat.to_numpy())
    rr, cc = np.asarray(rr, dtype=int), np.asarray(cc, dtype=int)
    assert ((rr >= 0) & (rr < raster.shape[0]) &
            (cc >= 0) & (cc < raster.shape[1])).all()
    assert len(set(zip(rr.tolist(), cc.tolist()))) == len(grid)
    map_values = np.full(raster.shape, np.nan, dtype=float)
    map_values[rr, cc] = ratio * 100

    # Six *fixed percentage intervals*: more contrast in the 60–100% range,
    # where most site ratios lie. Unlike quantile rank, colors retain the
    # original interpretable support percentage meaning.
    breaks = [0, 20, 40, 60, 75, 90, 100]
    cmap = ListedColormap([
        '#FFF5E8',  # 0–20%, cream
        '#F8D8AF',  # 20–40%, pale gold
        '#F5AE7D',  # 40–60%, orange
        '#EB785B',  # 60–75%, coral
        '#C45065',  # 75–90%, muted berry
        '#793F6B',  # 90–100%, dark plum
    ], name='paired_support_warm').copy()
    cmap.set_bad((1, 1, 1, 0))
    ax.set_facecolor('#FBFAF6')
    img = ax.imshow(map_values, extent=[bounds.left,bounds.right,bounds.bottom,bounds.top],
                    interpolation='nearest', origin='upper', cmap=cmap,
                    norm=BoundaryNorm(breaks, cmap.N, clip=True), zorder=3)
    ax.set_xlim(bounds.left-.15, bounds.right+.15)
    ax.set_ylim(bounds.bottom-.13, bounds.top+.13)
    ax.set_aspect(1 / math.cos(math.radians(float(grid.lat.median()))), adjustable='box')
    ax.set_anchor('N')
    ax.set_xticks([96,100,104,108,112,116,120])
    ax.set_yticks([32,34,36,38,40,42])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p: f'{v:.0f}°E'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p: f'{v:.0f}°N'))
    ax.tick_params(axis='both', length=2.8, pad=4.5)
    ax.set_axisbelow(True)
    ax.grid(True, linewidth=.48, color='#D8D8D2', alpha=.80)
    boundary_used = draw_basin_outline(ax, shp, raster, bounds)
    ax.set_title('(a)  Paired day–night observation support', loc='left', pad=12)

    # Colorbar is inset relative to the *actual map axes*, avoiding a large gap
    # caused by GeoTIFF geographic-aspect adjustment.
    cax = ax.inset_axes([1.006, .0, .026, 1.0])
    cb = ax.figure.colorbar(img, cax=cax, ticks=breaks, spacing='proportional')
    cb.set_label('E3 paired events (%)', fontsize=13.5, color='black', labelpad=6)
    cb.ax.tick_params(labelsize=12.4, length=2.4, colors='black')
    cb.outline.set_linewidth(.55)
    cb.outline.set_edgecolor('#BCC8C9')

    return ratio, boundary_used


def panel_b(ax, windows):
    """Per-satellite event support is not exclusive; Terra/Aqua can overlap."""
    sequence = ['POST4_10','POST11_30','POST31_60']
    series = [
        ('E1', 'TERRA', COL['blue'], '-', 'o', 'E1 · Terra'),
        ('E1', 'AQUA', COL['coral'], '-', 'o', 'E1 · Aqua'),
        ('E3', 'TERRA', COL['forest'], '--', 's', 'E3 · Terra'),
        ('E3', 'AQUA', COL['violet'], '--', 's', 'E3 · Aqua'),
    ]
    for target, satellite, color, ls, marker, label in series:
        part = windows[(windows.endpoint == target) &
                       (windows.source == satellite)].set_index('phase').reindex(sequence)
        assert part.eligible_events.notna().all()
        y = part.eligible_events.to_numpy(float) / part.design_events.to_numpy(float) * 100
        ax.plot(np.arange(3), y, color=color, linestyle=ls, linewidth=2.45,
                marker=marker, markersize=7.9, markeredgewidth=.8,
                markeredgecolor='white', label=label, zorder=5)
    ax.set_xticks([0,1,2], ['4–10 d', '11–30 d', '31–60 d'])
    ax.set_ylim(23,101)
    ax.set_yticks([30,50,70,90])
    ax.set_xlim(-.10,2.10)
    ax.set_ylabel('Valid events (%)', labelpad=6)
    ax.grid(axis='y', alpha=.8)
    ax.spines[['top','right']].set_visible(False)
    ax.set_title('(b)  Support by recovery window', loc='left', pad=12)
    ax.legend(frameon=False, ncol=2, columnspacing=.8, handlelength=1.4,
              labelspacing=.34, borderaxespad=.10,
              loc='lower right', bbox_to_anchor=(1.01,.01), fontsize=12.3)


def panel_c(ax, annual, yearly_support):
    """All three targets share each year's ORIGINAL frozen-event denominator."""
    years = annual.year.astype(int).to_numpy()
    annual_total = annual.set_index('year').n_events.reindex(years).to_numpy(float)
    values = []
    for target in ['E1','E3','E2']:
        part = yearly_support.loc[yearly_support.target.eq(target)]
        count = part.set_index('event_year').n_events.reindex(years)
        assert count.notna().all()
        values.append(100 * count.to_numpy(float) / annual_total)
    values = np.asarray(values)
    cmap = LinearSegmentedColormap.from_list('year_coverage',
              ['#E9F5EF','#B4DFD2','#72C8BC','#368FB8','#6464A8'], N=256)
    image = ax.imshow(values, cmap=cmap, norm=Normalize(0,100), interpolation='nearest',
                      aspect='auto', extent=[2000.5,2024.5,2.5,-.5], zorder=1)
    ax.set_yticks([0,1,2], ['E1 · Daytime', 'E3 · Paired', 'E2 · C0'])
    tick_years = [2001,2005,2009,2013,2017,2021,2024]
    ax.set_xticks(tick_years, [str(y) for y in tick_years])
    ax.set_xlabel('Event year')
    ax.tick_params(axis='both', pad=6, length=0)
    ax.set_title('(c)  Annual observation coverage', loc='left', pad=12)
    ax.set_xticks(np.arange(2000.5,2025.5,1),minor=True)
    ax.grid(which='minor', axis='x', color='white', linewidth=.65, alpha=.5)
    ax.tick_params(which='minor', bottom=False)
    for edge in ax.spines.values():
        edge.set_color('#C2CDCA')
        edge.set_linewidth(.55)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='3.0%', pad=.08)
    cb = ax.figure.colorbar(image, cax=cax, ticks=[0,20,40,60,80,100])
    cb.set_label('Valid events (%)', fontsize=13.2, labelpad=6, color='black')
    cb.ax.tick_params(labelsize=12.2, colors='black', length=2.2)
    cb.outline.set_edgecolor('#C1CACA')
    cb.outline.set_linewidth(.55)
    return values


def create_figure(reader: F1Reader, out_dir: Path, boundary: Path | None):
    family = set_publication_style()
    grid, years, yearly_support, windows, night_qc, main, raster, transform, bounds = load_verified_data(reader)

    # Coordinate-matched layout: a spans the same top-to-bottom height as b+c.
    # Wide/short canvas respects the actual Yellow River Basin map aspect;
    # no geographic distortion. Right plot heights are tuned for legibility.
    fig = plt.figure(figsize=(12.3, 5.25), facecolor='white')
    ax_a = fig.add_axes([.060, .172, .486, .698])
    ax_b = fig.add_axes([.675, .615, .282, .255])
    ax_c = fig.add_axes([.675, .190, .282, .232])
    fractions, boundary_used = panel_a(ax_a, grid, raster, transform, bounds, boundary)
    panel_b(ax_b, windows)
    year_matrix = panel_c(ax_c, years, yearly_support)

    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / 'Figure4_MODIS_ObservationSupport_V4'
    for ext in ('png','pdf','svg'):
        options = {'dpi':600} if ext == 'png' else {}
        fig.savefig(str(base)+'.'+ext, facecolor='white',
                    bbox_inches='tight', pad_inches=.16, **options)
    plt.close(fig)

    result = {
        'version':'Figure 4 V4 / publication text and larger type',
        'science_source':'Frozen F1: V4.8 and V4.12 observational support',
        'frozen_events':int(years.n_events.sum()),
        'native_grid_cells':int(len(grid)),
        'sealed_cells':int(grid.sealed_validation_holdout.sum()),
        'valid_E3_early_events':int(main.loc['E3','n_events']),
        'grid_with_positive_priority_event_denominator':int(np.isfinite(fractions).sum()),
        'median_site_E3_paired_support_ratio':float(np.nanmedian(fractions)),
        'year_support_min_max_percentage':[float(np.min(year_matrix)),float(np.max(year_matrix))],
        'conditional_night_QC_recovery_references':bool(
            (night_qc.actual_pair_reference_count == night_qc.recovery_positive_reference_count).all()),
        'native_strict_night_temperature_QC_support_available':False,
        'boundary':boundary_used,
        'font':family,
        'checks':'PASS: original cohorts/years/native spatial support',
        'output_files':[str(base)+'.'+e for e in ('png','pdf','svg')],
    }
    (out_dir/'Figure4_V4_QC.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('FIGURE 4 V4 SUCCESS\n'+json.dumps(result,ensure_ascii=False,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--zip', dest='zip_path', default=None, help='F1 ZIP file')
    group.add_argument('--root', default=None, help='Extracted F1 folder')
    parser.add_argument('--out', default=str(DEFAULT_OUTPUT), help='Output directory')
    parser.add_argument('--boundary', default=None, help='Override basin polygon SHP')
    parser.add_argument('--no-boundary', action='store_true', help='Draw only native support contour')
    args = parser.parse_args()

    zip_path = Path(args.zip_path) if args.zip_path else (None if args.root else DEFAULT_ZIP)
    root_path = Path(args.root) if args.root else None
    if zip_path and not zip_path.is_file():
        raise FileNotFoundError(f'F1 ZIP not found: {zip_path}')
    if root_path and not root_path.is_dir():
        raise FileNotFoundError(f'F1 extracted root not found: {root_path}')

    boundary = None
    if not args.no_boundary:
        proposed = Path(args.boundary) if args.boundary else DEFAULT_BOUNDARY
        if proposed.is_file():
            boundary = proposed
        elif args.boundary:
            raise FileNotFoundError(f'Boundary file not found: {proposed}')
        else:
            warnings.warn('Default SHP not found in this environment. '
                          'Using native-grid support contour preview.')
    reader = F1Reader(zip_path=zip_path,root=root_path)
    try:
        create_figure(reader,Path(args.out),boundary)
    finally:
        reader.close()


if __name__ == '__main__':
    main()
