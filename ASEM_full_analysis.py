# -*- coding: utf-8 -*-
"""
=====================================================================================
 ASEM service-specific spatial accessibility: complete analysis in one script
=====================================================================================

Manuscript (Applied Geography submission):
  "Near a facility, far from care: Service-specific network accessibility and
   population-conditioned clustering of health facilities in peri-urban Ghana"

What this script does (everything reported in the manuscript):
  1. Service availability statistics (Tables 1-2): type x sector permutation chi-square,
     Cramer's V, Fisher's exact tests with Holm correction, Mann-Whitney, Kruskal-Wallis.
  2. Population surface: WorldPop 2021 (100 m) cells inside the boundary, scaled to the
     2021 census total (236,527); three analytical belts.
  3. Road network from OpenStreetMap; walking (5 km/h) and free-flow driving times from every
     100 m cell to the nearest facility offering each service (multi-source Dijkstra).
  4. E2SFCA supply-demand accessibility (30-min walking catchment; weights 1 / 0.68 / 0.22).
  5. Thiessen (Voronoi) catchments of the 38 distinct facility sites.
  6. Point-pattern analysis (Tables 3-4): nearest-neighbour ratio and L-function against
     complete spatial randomness and population-proportional placement; random labelling
     of public vs private facilities; sensitivity to the displacement radius (0-200 m).
  7. Kernel density of facilities.
  8. Figures (saved as fig1 ... fig8 in Output/figures). Manuscript numbering:
       fig1_studyarea   -> Fig. 1        fig5_Lfunction -> Fig. 5
       fig2_facilities  -> Fig. 2        fig8_e2sfca    -> Fig. 6
       fig4_population  -> Fig. 3        fig3_kde       -> Fig. A1 (Appendix A)
       fig6_walking     -> Fig. 4        fig7_driving   -> Fig. A2 (Appendix A)
       fig7_metric_comparison -> Fig. 7
     Figures 1-2 need the optional base layers in the Data folder.
  9. (Optional) re-digitizing the municipal boundary from Doe et al. (2022), Figure 1.

The results are PRINTED in the console first, then SAVED to the output folder.

-------------------------------------------------------------------------------------
 BEFORE RUNNING: install the required libraries (once)
-------------------------------------------------------------------------------------
 In PyCharm open the Terminal tab (bottom of the window), make sure your project
 interpreter is active (Python 3.10 or newer; results were produced with Python 3.13),
 and run:

   pip install numpy pandas scipy geopandas shapely pyproj rasterio networkx matplotlib scikit-image pillow pyogrio

 For results identical to the manuscript to the last decimal, install the exact versions:

   pip install numpy==2.5.3 pandas==3.0.5 scipy==1.18.1 geopandas==1.2.0 shapely==2.2.0 pyproj==3.8.0 rasterio==1.5.2 networkx==3.7 matplotlib==3.11.2 scikit-image==0.26.0 pillow==12.3.0 pyogrio

 (With other versions, simulated p values can differ in the third decimal; conclusions do not.)
 If 'pip install rasterio' fails on Windows, use:  conda install -c conda-forge rasterio geopandas

-------------------------------------------------------------------------------------
 FILES EXPECTED IN THE DATA FOLDER (DATA_DIR below)
-------------------------------------------------------------------------------------
 Required
   facilities.csv                                  50 facilities with 21 service flags
   asem_boundary_doe2022.geojson                   municipal boundary (Doe et al., 2022)
   gha_pop_2021_CN_100m_R2025A_v1_ASEMclip.tif     WorldPop 2021 population, 100 m
   osm_roads_asem.gpkg                             OpenStreetMap roads
 Optional (only for Figures 1-2)
   communities_doe2022.csv                         community labels for Figure 1
   216_ghana_district_shapefile.shp (+ .shx .dbf .prj)   district key maps
   naturalearth_lowres.shp or ne_110m_admin_0_countries.shp   neighbouring countries
 Optional (only to re-digitize the boundary; set RUN_BOUNDARY_TRACING = True)
   doe2022_fig1.png                                Figure 1 extracted from the article PDF

 Run: right-click this file in PyCharm > Run. Runtime is about 5-15 minutes, depending on the computer
 (most of it is the point-pattern simulations).
=====================================================================================
"""

import json
import os
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
import networkx as nx
import pyproj
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from scipy import stats
from scipy.spatial import cKDTree
from shapely import contains_xy
from shapely.geometry import shape, MultiPoint, Point, box
from shapely.ops import unary_union, voronoi_diagram
from shapely.strtree import STRtree
import matplotlib
matplotlib.use('Agg')                       # draw figures to files (no pop-up windows)
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Rectangle, FancyArrow, Patch
from matplotlib.lines import Line2D

warnings.filterwarnings('ignore')

# ----------------------------------------------------------------------------- version compatibility
# np.trapezoid exists from NumPy 2.0; older NumPy calls the same function np.trapz.
_trapezoid = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')


def check_environment():
    """Print library versions and stop with a clear message if a library is too old."""
    import shapely, scipy, matplotlib, sys
    need = {'shapely': (shapely, (2, 0)), 'geopandas': (gpd, (0, 12)), 'numpy': (np, (1, 22)), 'pandas': (pd, (1, 3)),
            'scipy': (scipy, (1, 8)), 'networkx': (nx, (2, 6)), 'rasterio': (rasterio, (1, 3)), 'matplotlib': (matplotlib, (3, 5))}
    print('Python', sys.version.split()[0])
    too_old = []
    for name, (mod, minimum) in need.items():
        v = mod.__version__; parts = tuple(int(''.join(ch for ch in x if ch.isdigit()) or 0) for x in v.split('.')[:2])
        print(f'  {name:<11} {v}')
        if parts < minimum: too_old.append(f'{name} {v} (need >= {minimum[0]}.{minimum[1]})')
    if too_old:
        raise RuntimeError('Please upgrade: ' + ', '.join(too_old) +
                           '\nIn the PyCharm Terminal run:  pip install --upgrade ' + ' '.join(n.split()[0] for n in too_old))
    if not hasattr(np, 'trapezoid'):
        print('  note: NumPy < 2.0 detected; results are valid, but simulated p values may differ slightly '
              'from the manuscript (which used NumPy 2.5.3).')

# =================================================================================== PATHS
# All inputs are read from DATA_DIR; all outputs are written to OUTPUT_DIR.
DATA_DIR = r"D:\My publications\accessiblity\Manuscript Submission Folder\FINAL FINAL WITH REAL BOUNDARY DATA\Data"
OUTPUT_DIR = os.path.join(os.path.dirname(DATA_DIR), "Output")      # ...\FINAL FINAL WITH REAL BOUNDARY DATA\Output

# (advanced) environment variables can override the folders without editing the script
DATA_DIR = os.environ.get('ASEM_DATA_DIR', DATA_DIR)
OUTPUT_DIR = os.environ.get('ASEM_OUTPUT_DIR', OUTPUT_DIR)

FILES = dict(
    facilities='facilities.csv',
    boundary='asem_boundary_doe2022.geojson',
    population='gha_pop_2021_CN_100m_R2025A_v1_ASEMclip.tif',
    roads='osm_roads_asem.gpkg',
    communities='communities_doe2022.csv',                       # optional
    districts='216_ghana_district_shapefile.shp',                # optional
    countries=['naturalearth_lowres.shp', 'ne_110m_admin_0_countries.shp'],   # optional (first found)
    doe_figure='doe2022_fig1.png',                               # optional
)
RUN_BOUNDARY_TRACING = False      # True: re-digitize the boundary from doe2022_fig1.png and report its area
MAKE_FIGURES = True

pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 200)


# =================================================================================== PARAMETERS
CENSUS_2021 = 236_527                 # 2021 Population and Housing Census, ASEM
UTM = 32630                           # WGS 84 / UTM zone 30N
POP_WINDOW = (-0.53, 5.48, -0.37, 5.65)   # read window for the population raster (lon/lat)
BELTS = {'Northern': (5.575, 90), 'Middle': (5.545, 5.575), 'Kasoa core': (-90, 5.545)}
WALK_KMH = 5.0
DRIVE_KMH = {'trunk': 50, 'trunk_link': 40, 'primary': 40, 'secondary': 35, 'secondary_link': 30,
             'tertiary': 30, 'tertiary_link': 30, 'unclassified': 25, 'residential': 20,
             'service': 15, 'living_street': 10}
DRIVE_DEFAULT = 20                    # any other road class
ROAD_BUFFER_M = 2000                  # roads kept within boundary + 2 km
E2SFCA_ZONES = [(10, 1.00), (20, 0.68), (30, 0.22)]   # minutes, weight (Luo & Qi, 2009)
JITTER_RADII = [0, 25, 50, 100, 200]  # displacement radii for co-located facilities (m)
MAIN_RADIUS = 100
N_JITTER = 200                        # realizations per radius
N_SIM = 999                           # Monte Carlo simulations per null model
N_PERM_RL = 199                       # random-labelling permutations per realization
L_DISTANCES = np.arange(100, 3001, 100)
SEED_PP = 2026
SEED_SERVICES = 2022

SERVICES = ['Pharmacy', 'Maternity', 'OPD', 'Paediatrics', 'Eye care', 'Dental', 'Public health', 'ENT',
            'Ultrasound', 'Family planning', 'Dietician', 'Emergency', 'Minor ailments', 'Child welfare',
            'Delivery', 'Postnatal care', 'Antenatal care', 'Immunisation', 'Laboratory', 'Surgery',
            'Skin diseases']
svc_col = lambda s: 'svc_' + s.lower().replace(' ', '_')
# services and levels for which travel times are computed
ACCESS_GROUPS = ['Any facility', 'Public facility', 'Immunization', 'Antenatal care', 'Delivery', 'Pharmacy',
                 'Laboratory', 'Emergency', 'Ultrasound', 'Surgery', 'Hospital or polyclinic']
E2SFCA_GROUPS = ['Any facility', 'Delivery', 'Emergency', 'Laboratory', 'Surgery', 'Hospital or polyclinic']


def log(*a):
    print('[asem]', *a, flush=True)


# ============================================================================ 1. inputs
def load_inputs(data):
    fac = pd.read_csv(os.path.join(data, 'facilities.csv'))
    gj = json.load(open(os.path.join(data, 'asem_boundary_doe2022.geojson')))
    geom = gj['features'][0]['geometry']
    bnd = gpd.GeoSeries([shape(geom)], crs=4326).to_crs(UTM).iloc[0]
    return fac, geom, bnd


# ============================================================================ 2. services
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj


def service_statistics(fac):
    rng = np.random.default_rng(SEED_SERVICES)
    out = {}
    # facility type x sector (public vs private/faith-based), Monte Carlo permutation chi-square
    tab = pd.crosstab(fac['type'], fac['sector'])
    chi2 = stats.chi2_contingency(tab, correction=False)[0]
    perm = []
    own = fac['sector'].to_numpy()
    for _ in range(9999):
        perm.append(stats.chi2_contingency(pd.crosstab(fac['type'], rng.permutation(own)), correction=False)[0])
    n = len(fac); k = min(tab.shape) - 1
    out['type_ownership'] = dict(chi2=float(chi2), p_perm=float((1 + np.sum(np.array(perm) >= chi2)) / 10000),
                                 cramers_v=float(np.sqrt(chi2 / (n * k))))
    pub = fac['sector'] == 'Public'
    rows = []
    for s in SERVICES:
        c = svc_col(s); a, b = int(fac.loc[pub, c].sum()), int(fac.loc[~pub, c].sum())
        p = stats.fisher_exact([[a, pub.sum() - a], [b, (~pub).sum() - b]])[1]
        rows.append(dict(service=s, all_n=int(fac[c].sum()), public_n=a, private_n=b, p_raw=p))
    t2 = pd.DataFrame(rows); t2['p_holm'] = holm(t2['p_raw'])
    t2['all_pct'] = 100 * t2.all_n / n; t2['public_pct'] = 100 * t2.public_n / pub.sum(); t2['private_pct'] = 100 * t2.private_n / (~pub).sum()
    breadth = fac[[svc_col(s) for s in SERVICES]].sum(1)
    out['breadth'] = dict(
        median_public=float(breadth[pub].median()), median_private=float(breadth[~pub].median()),
        mann_whitney_p=float(stats.mannwhitneyu(breadth[pub], breadth[~pub], alternative='two-sided').pvalue),
        kruskal_p=float(stats.kruskal(*[breadth[fac.type == t] for t in fac.type.unique()]).pvalue),
        median_by_type={t: float(breadth[fac.type == t].median()) for t in fac.type.unique()})
    out['n_holm_significant'] = int((t2.p_holm < 0.05).sum())
    t1 = pd.crosstab(fac['type'], fac['ownership']); t1['Total'] = t1.sum(1)
    return out, t1, t2.sort_values('all_n', ascending=False)


# ============================================================================ 3. population
def population_cells(data, geom, bnd):
    src = rasterio.open(os.path.join(data, FILES['population']))
    w = from_bounds(*POP_WINDOW, src.transform)
    a = src.read(1, window=w).astype(float); t = src.window_transform(w); a[a < 0] = 0
    m = ~geometry_mask([geom], a.shape, t)
    rows, cols = np.where(m)
    lon = t.c + (cols + 0.5) * t.a; lat = t.f + (rows + 0.5) * t.e
    raw = a[rows, cols]
    pop = raw * CENSUS_2021 / raw.sum()          # census-scaled
    P = pyproj.Transformer.from_crs(4326, UTM, always_xy=True)
    cx, cy = P.transform(lon, lat)
    return dict(lon=lon, lat=lat, cx=np.array(cx), cy=np.array(cy), pop=pop, pop_raw_total=float(raw.sum()),
                cell_area=bnd.area / 1e6 / len(lon), res=abs(t.a))


def belt_masks(lat):
    return {'All': np.ones_like(lat, bool), **{b: (lat >= lo) & (lat < hi) for b, (lo, hi) in BELTS.items()}}


# ============================================================================ 4. network
def build_network(data, bnd):
    r = gpd.read_file(os.path.join(data, 'osm_roads_asem.gpkg')).to_crs(UTM)
    zone = bnd.buffer(ROAD_BUFFER_M)
    r = r[r.intersects(zone)].copy(); r['geometry'] = r.intersection(zone)
    info = dict(road_km=float(r.length.sum() / 1000), road_km_inside=float(r.intersection(bnd).length.sum() / 1000),
                classes=r.highway.value_counts().to_dict())
    noded = unary_union(list(r.geometry))                       # split every line at every intersection
    segs = list(noded.geoms)
    tree = STRtree(list(r.geometry)); hw = list(r.highway)
    G = nx.Graph(); key = lambda p: (round(p[0], 1), round(p[1], 1))
    for s in segs:
        if s.length == 0:
            continue
        cls = hw[tree.nearest(s.interpolate(0.5, normalized=True))]
        c = list(s.coords)
        for p1, p2 in zip(c[:-1], c[1:]):
            L = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            G.add_edge(key(p1), key(p2), length=L, walk=L / (WALK_KMH * 1000 / 60),
                       drive=L / (DRIVE_KMH.get(cls, DRIVE_DEFAULT) * 1000 / 60))
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    tot = sum(e['length'] for *_, e in G.edges(data=True))
    info['components'] = len(comps)
    info['main_component_share'] = sum(e['length'] for *_, e in G.subgraph(comps[0]).edges(data=True)) / tot
    G = G.subgraph(comps[0]).copy()
    return G, info


def travel_times(G, fac_xy, cells, groups):
    nodes = list(G.nodes); nidx = {n: i for i, n in enumerate(nodes)}
    nt = cKDTree(np.array(nodes))
    fd, fi = nt.query(fac_xy)
    cd, ci = nt.query(np.c_[cells['cx'], cells['cy']])
    WALK = WALK_KMH * 1000 / 60

    def from_sources(sel, weight, cutoff=None):
        vs = ('src',); G.add_node(vs)
        for i in sel:                                   # facility-to-network access walked
            n = nodes[fi[i]]
            if G.has_edge(vs, n):
                G[vs][n][weight] = min(G[vs][n][weight], fd[i] / WALK)
            else:
                G.add_edge(vs, n, **{weight: fd[i] / WALK})
        dist = nx.single_source_dijkstra_path_length(G, vs, cutoff=cutoff, weight=weight); G.remove_node(vs)
        nd = np.full(len(nodes), np.inf)
        for n, v in dist.items():
            if n in nidx: nd[nidx[n]] = v
        return nd[ci] + cd / WALK                       # cell-to-network access walked

    T = {}
    for g, sel in groups.items():
        sl = cKDTree(fac_xy[sel]).query(np.c_[cells['cx'], cells['cy']])[0]
        T[g] = dict(W=from_sources(sel, 'walk'), D=from_sources(sel, 'drive'), SL=sl)
    per_fac_walk = {j: from_sources([j], 'walk', cutoff=30) for j in range(len(fac_xy))}
    info = dict(fac_snap_median=float(np.median(fd)), fac_snap_max=float(fd.max()),
                cell_road_median=float(np.median(cd)), cell_road_p95=float(np.percentile(cd, 95)))
    return T, per_fac_walk, info


def pw_median(v, w):
    o = np.argsort(v); c = np.cumsum(w[o]); return float(v[o][np.searchsorted(c, c[-1] / 2)])


def accessibility_summary(T, cells):
    pop = cells['pop']; B = belt_masks(cells['lat']); acc = {}
    for g, d in T.items():
        for b, m in B.items():
            p = pop[m]; S = lambda cond: float(100 * p[cond[m]].sum() / p.sum())
            acc[f'{g}|{b}'] = dict(
                pop_w15=S(d['W'] <= 15), pop_w30=S(d['W'] > 30), n_w30=float(p[(d['W'] > 30)[m]].sum()),
                pop_d5=S(d['D'] <= 5), pop_d15=S(d['D'] > 15), n_d15=float(p[(d['D'] > 15)[m]].sum()),
                land_w15=float(100 * (d['W'][m] <= 15).mean()), land_w30=float(100 * (d['W'][m] > 30).mean()),
                med_walk=pw_median(d['W'][m], p), med_drive=pw_median(d['D'][m], p),
                pop_sl1=S(d['SL'] <= 1000), pop_sl2=S(d['SL'] > 2000))
    return acc


# ============================================================================ 5. E2SFCA
def weighted_gini(v, w):
    o = np.argsort(v); v, w = v[o], w[o]
    if (v * w).sum() == 0: return float('nan')
    cw = np.cumsum(w); cv = np.cumsum(v * w)
    return float(1 - 2 * _trapezoid(np.r_[0, cv / cv[-1]], np.r_[0, cw / cw[-1]]))


def e2sfca(per_fac_walk, groups, cells):
    pop = cells['pop']; B = belt_masks(cells['lat'])

    def weight(t):
        w = np.zeros_like(t)
        for lim, wt in reversed(E2SFCA_ZONES):
            w = np.where(t <= lim, wt, w)
        return w
    out, surfaces = {}, {}
    for g in E2SFCA_GROUPS:
        A = np.zeros_like(pop)
        for j in groups[g]:
            wt = weight(per_fac_walk[j]); demand = (pop * wt).sum()
            if demand > 0: A += (1.0 / demand) * wt          # S_j = 1 (no capacity data)
        A *= 10_000; surfaces[g] = A
        out[g] = {b: dict(mean=float((A[m] * pop[m]).sum() / pop[m].sum()), zero=float(100 * pop[m][A[m] == 0].sum() / pop[m].sum()),
                          n_zero=float(pop[m][A[m] == 0].sum()), gini=weighted_gini(A[m], pop[m])) for b, m in B.items()}
    return out, surfaces


# ============================================================================ 6. Thiessen
def unweighted_gini(x):
    x = np.sort(x); n = len(x); return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def thiessen(fac_xy, bnd, cells):
    sites = np.unique(np.round(fac_xy, 0), axis=0)
    vor = voronoi_diagram(MultiPoint([Point(*s) for s in sites]), envelope=bnd.buffer(5000))
    polys = [g.intersection(bnd) for g in vor.geoms]
    area = np.array([p.area / 1e6 for p in polys])
    popc = np.array([cells['pop'][contains_xy(p, cells['cx'], cells['cy'])].sum() for p in polys])
    return dict(n=len(polys), area_min=float(area.min()), area_med=float(np.median(area)), area_max=float(area.max()),
                gini_area=unweighted_gini(area), pop_min=float(popc.min()), pop_med=float(np.median(popc)),
                pop_max=float(popc.max()), gini_pop=unweighted_gini(popc))


# ============================================================================ 7. point pattern
def point_pattern(fac, fac_xy, bnd, cells):
    """Nearest neighbor, L-function and random labelling, with sensitivity to the
    displacement radius and to the population null model. Reproduces Tables 3-4."""
    rng = np.random.default_rng(SEED_PP)
    A = bnd.area; N = len(fac_xy)
    lon, lat, pop, res = cells['lon'], cells['lat'], cells['pop'], cells['res']
    cp = pop / pop.sum()
    P = pyproj.Transformer.from_crs(4326, UTM, always_xy=True)
    _, inv, cnt = np.unique(np.round(fac_xy, 0), axis=0, return_inverse=True, return_counts=True)
    shared = cnt[inv] > 1
    lab = (fac['sector'] != 'Public').to_numpy()
    sub = {'All facilities': np.arange(N), 'Public': np.where(~lab)[0], 'Private/faith-based': np.where(lab)[0],
           'CHPS compounds': np.where(fac['type'].to_numpy() == 'CHPS')[0]}
    rs = L_DISTANCES
    minx, miny, maxx, maxy = bnd.bounds

    def jitter(c, r):
        """Move each co-located facility to a uniform random point within radius r (m),
        redrawing points outside the boundary; unique facilities are not moved."""
        c = c.copy()
        if r == 0: return c
        for i in np.where(shared)[0]:
            while True:
                rr = r * np.sqrt(rng.random()); th = 2 * np.pi * rng.random(); p = c[i] + [rr * np.cos(th), rr * np.sin(th)]
                if contains_xy(bnd, *p): c[i] = p; break
        return c

    def csr(n):
        """Complete spatial randomness within the boundary (rejection sampling)."""
        out = np.empty((0, 2))
        while len(out) < n:
            p = np.c_[rng.uniform(minx, maxx, n * 3), rng.uniform(miny, maxy, n * 3)]
            out = np.r_[out, p[contains_xy(bnd, p[:, 0], p[:, 1])]]
        return out[:n]

    def popsim(n, replace=True):
        """Population-proportional placement: draw WorldPop cells with probability
        proportional to population (with replacement by default, so several facilities
        may share a cell), then a uniform random point within each selected cell."""
        k = rng.choice(len(pop), n, p=cp, replace=replace)
        lo = lon[k] + rng.uniform(-res / 2, res / 2, n); la = lat[k] + rng.uniform(-res / 2, res / 2, n)
        return np.c_[P.transform(lo, la)]

    nn = lambda c: cKDTree(c).query(c, k=2)[0][:, 1].mean()

    def pair_d(c):
        n = len(c); return np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))[np.triu_indices(n, 1)], n

    def K(c):
        d, n = pair_d(c); return A / (n * (n - 1)) * 2 * np.array([(d <= r).sum() for r in rs])

    Lfun = lambda c: np.sqrt(K(c) / np.pi)

    def mad_p(obs, sims):
        mu = sims.mean(0); return float((1 + (np.abs(sims - mu).max(1) >= np.abs(obs - mu).max()).sum()) / (len(sims) + 1))

    # null-model simulations (independent of displacement radius)
    null = {}
    for name, gen in [('csr', csr), ('pop', lambda n: popsim(n, True)), ('pop_norep', lambda n: popsim(n, False))]:
        null[name] = {s: np.array([nn(gen(len(ix))) for _ in range(N_SIM)]) for s, ix in sub.items()}
        null[name]['L'] = np.array([Lfun(gen(N)) for _ in range(N_SIM)])
    dup_share = float(np.mean([len(set(rng.choice(len(pop), N, p=cp))) < N for _ in range(2000)]))

    out = {'radii': {}, 'pop_dup_share': dup_share, 'shared': dict(points_shared=int(shared.sum()),
           groups=int((cnt > 1).sum()), unique_sites=int(len(cnt)))}
    for r in JITTER_RADII:
        jits = [jitter(fac_xy, r) for _ in range(N_JITTER if r > 0 else 1)]
        row = {}
        for s, ix in sub.items():
            n = len(ix); De = 0.5 / np.sqrt(n / A); obs = np.array([nn(j[ix]) for j in jits]); o = np.median(obs)
            row[s] = dict(n=int(n), obs=float(o), obs_lo=float(np.percentile(obs, 2.5)), obs_hi=float(np.percentile(obs, 97.5)),
                          exp=float(De), R=float(o / De), R_lo=float(np.percentile(obs, 2.5) / De), R_hi=float(np.percentile(obs, 97.5) / De),
                          z=float((o - De) / (0.26136 / np.sqrt(n * n / A))),
                          p_csr=float((1 + (null['csr'][s] <= o).sum()) / (N_SIM + 1)),
                          pop_exp=float(null['pop'][s].mean()), R_pop=float(o / null['pop'][s].mean()),
                          p_pop=float((1 + (null['pop'][s] <= o).sum()) / (N_SIM + 1)),
                          R_pop_norep=float(o / null['pop_norep'][s].mean()),
                          p_pop_norep=float((1 + (null['pop_norep'][s] <= o).sum()) / (N_SIM + 1)))
        Ls = [Lfun(j) for j in jits]
        pc = [mad_p(l, null['csr']['L']) for l in Ls]; pp = [mad_p(l, null['pop']['L']) for l in Ls]
        pn = [mad_p(l, null['pop_norep']['L']) for l in Ls]
        prl = []
        for j in jits:                                   # random labelling, studentized MAD
            ob = K(j[lab]) - K(j[~lab])
            sims = np.array([(lambda q: K(j[q]) - K(j[~q]))(rng.permutation(lab)) for _ in range(N_PERM_RL)])
            mu = sims.mean(0); sd = sims.std(0) + 1e-9; dev = lambda x: np.abs((x - mu) / sd).max()
            prl.append((1 + (np.array([dev(s) for s in sims]) >= dev(ob)).sum()) / (N_PERM_RL + 1))
        row['L'] = dict(p_csr=float(np.median(pc)), p_pop=float(np.median(pp)), share_pop05=float(np.mean(np.array(pp) < 0.05)),
                        p_pop_norep=float(np.median(pn)), share_norep05=float(np.mean(np.array(pn) < 0.05)))
        row['RL'] = dict(median_p=float(np.median(prl)), share05=float(np.mean(np.array(prl) < 0.05)))
        if r == MAIN_RADIUS:
            Lo = np.median(np.array(Ls), 0); Lc, Lp = null['csr']['L'], null['pop']['L']
            row['Lcurve'] = dict(r=rs.tolist(), obs=Lo.tolist(), csr_lo=np.percentile(Lc, 2.5, 0).tolist(),
                                 csr_hi=np.percentile(Lc, 97.5, 0).tolist(), pop_lo=np.percentile(Lp, 2.5, 0).tolist(),
                                 pop_hi=np.percentile(Lp, 97.5, 0).tolist(),
                                 above_pop_r=[int(a) for a, o, h in zip(rs, Lo, np.percentile(Lp, 97.5, 0)) if o > h])
        out['radii'][str(r)] = row
        log(f'  point pattern, radius {r} m: NNR {row["All facilities"]["R"]:.3f}, vs pop {row["All facilities"]["R_pop"]:.3f}, '
            f'L p(pop) {row["L"]["p_pop"]:.3f}, random labelling median p {row["RL"]["median_p"]:.3f}')
    return out


# ============================================================================ 8. KDE
def kde(fac_xy, bnd):
    x, y = fac_xy[:, 0], fac_xy[:, 1]; n = len(x); h = n ** (-1 / 6)            # Scott's rule (2-D)
    bx, by = h * x.std(ddof=1), h * y.std(ddof=1)
    minx, miny, maxx, maxy = bnd.bounds
    gx, gy = np.meshgrid(np.arange(minx - 500, maxx + 500, 50), np.arange(miny - 500, maxy + 500, 50))
    dens = np.zeros_like(gx)
    for xi, yi in zip(x, y):
        dens += np.exp(-0.5 * (((gx - xi) / bx) ** 2 + ((gy - yi) / by) ** 2))
    dens = dens / (2 * np.pi * bx * by) * 1e6                                    # facilities per km2
    inside = contains_xy(bnd, gx, gy)
    return dict(bw_x=float(bx), bw_y=float(by), peak=float(dens[inside].max())), (gx, gy, dens, inside)


# ============================================================================ 10. tables
def write_tables(outdir, t1, t2, acc, R, e2, pp):
    os.makedirs(outdir, exist_ok=True)
    t1.to_csv(os.path.join(outdir, 'table1_types.csv'))
    t2.to_csv(os.path.join(outdir, 'table2_services.csv'), index=False)
    main = pp['radii'][str(MAIN_RADIUS)]
    pd.DataFrame([dict(group=s, **{k: v for k, v in main[s].items()}) for s in ['All facilities', 'Public', 'Private/faith-based', 'CHPS compounds']]) \
        .to_csv(os.path.join(outdir, 'table3_nearest_neighbour.csv'), index=False)
    rows = []
    for r in JITTER_RADII:
        x = pp['radii'][str(r)]
        rows.append(dict(radius_m=r, NNR_csr_all=x['All facilities']['R'], NNR_pop_all=x['All facilities']['R_pop'],
                         NNR_csr_public=x['Public']['R'], NNR_csr_private=x['Private/faith-based']['R'],
                         L_pop_p=x['L']['p_pop'], L_pop_share05=x['L']['share_pop05'], RL_median_p=x['RL']['median_p'],
                         RL_share05=x['RL']['share05'], NNR_pop_norep_all=x['All facilities']['R_pop_norep'], L_pop_norep_p=x['L']['p_pop_norep']))
    pd.DataFrame(rows).to_csv(os.path.join(outdir, 'table4_sensitivity.csv'), index=False)
    pd.DataFrame([dict(group=k.split('|')[0], belt=k.split('|')[1], **v) for k, v in acc.items()]) \
        .to_csv(os.path.join(outdir, 'table5_accessibility_all_groups.csv'), index=False)
    rows = []
    for b in ['Northern', 'Middle', 'Kasoa core', 'All']:
        v = R['belt'][b]
        rows.append(dict(belt=b, area_km2=v['area'], residents=v['pop'], facilities=v['fac'], per_10000=v['fac'] / v['pop'] * 1e4,
                         **{f'median_walk_{g}': acc[f'{g}|{b}']['med_walk'] for g in ['Any facility', 'Delivery', 'Emergency', 'Laboratory', 'Hospital or polyclinic']},
                         pct_over30_emergency=acc[f'Emergency|{b}']['pop_w30']))
    pd.DataFrame(rows).to_csv(os.path.join(outdir, 'table6_belts.csv'), index=False)
    pd.DataFrame([dict(service=g, belt=b, **v) for g, d in e2.items() for b, v in d.items()]).to_csv(os.path.join(outdir, 'table7_e2sfca.csv'), index=False)


# ============================================================================ 9. figures 3-8
def figures_3_8(R, C, F, geom, data_dir, OUT):
    """Figures 3-8 (identical to the manuscript figures)."""
    bnd = gpd.GeoSeries([shape(geom)], crs=4326); B = bnd.iloc[0]
    os.makedirs(OUT, exist_ok=True); plt.rcdefaults()
    roads_all = gpd.read_file(os.path.join(data_dir, FILES['roads'])).to_crs(4326)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': '#888', 'axes.linewidth': 0.6})

    roads = roads_all.clip(B)
    lon, lat, pop = C.lon.to_numpy(), C.lat.to_numpy(), C.population.to_numpy()
    res = 0.00083333333                                    # WorldPop cell size (degrees)
    c0, r0 = lon.min(), lat.max(); ci = np.round((lon - c0) / res).astype(int); ri = np.round((r0 - lat) / res).astype(int)
    ext = [c0 - res / 2, c0 + res * (ci.max() + 0.5), r0 - res * (ri.max() + 0.5), r0 + res / 2]
    fx, fy = F.lon.tolist(), F.lat.tolist()
    BLUES = ['#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b']
    save = lambda fig, n: fig.savefig(os.path.join(OUT, n), dpi=300, bbox_inches='tight', pad_inches=0.08)


    def grid(v):
        g = np.full((ri.max() + 1, ci.max() + 1), np.nan); g[ri, ci] = v; return g


    def base(ax, title, sel=None, roadsOn=True):
        if roadsOn: roads.plot(ax=ax, color='white', lw=0.25, alpha=0.55)
        bnd.boundary.plot(ax=ax, color='#222', lw=0.9)
        for y in (5.545, 5.575): ax.plot([-0.512, -0.398], [y, y], ls=(0, (4, 3)), color='#555', lw=0.6)
        if sel is not None:
            ax.scatter([fx[i] for i in sel], [fy[i] for i in sel], s=16, c='#e34948', edgecolor='white', lw=0.6, zorder=5)
        ax.set_title(title, fontsize=9.5, loc='left', fontweight='bold'); ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(''); ax.set_ylabel(''); ax.set_aspect(1 / np.cos(np.radians(5.56)))
        ax.set_xlim(-0.513, -0.396); ax.set_ylim(5.5, 5.632)


    def scalebar(ax):
        x0, y0 = -0.506, 5.505; dx = 2 / 111.32 / np.cos(np.radians(5.56))
        ax.plot([x0, x0 + dx], [y0, y0], color='k', lw=2); ax.text(x0 + dx / 2, y0 + 0.002, '2 km', ha='center', fontsize=7.5)


    def north(ax):
        ax.annotate('N', xy=(-0.401, 5.522), xytext=(-0.401, 5.507), ha='center', fontsize=9, fontweight='bold',
                    arrowprops=dict(arrowstyle='-|>', color='k', lw=1))


    def labels(ax):
        for txt, x, y, ha in [('Northern belt', -0.512, 5.627, 'left'), ('Middle belt', -0.512, 5.565, 'left'), ('Kasoa core', -0.512, 5.535, 'left')]:
            ax.text(x, y, txt, ha=ha, fontsize=7.5, color='#333', style='italic')


    svcidx = lambda s: list(np.where(F['svc_' + s.lower().replace(' ', '_')] == 1)[0])
    hosp = list(np.where(F.type.isin(['Hospital', 'Polyclinic']))[0])
    Z = lambda g, k: C[{'W': 'walk_min_', 'D': 'drive_min_', 'E2': 'e2sfca_'}[k] + g].to_numpy()

    # ---------------- Figure 3: kernel density
    asp = 1 / np.cos(np.radians(5.56)); XL = (-0.515, -0.39); YL = (5.497, 5.634)
    P = pyproj.Transformer.from_crs(4326, 32630, always_xy=True)
    x, y = P.transform(fx, fy); x = np.array(x); y = np.array(y)
    h = len(x) ** (-1 / 6); bx, by = h * x.std(ddof=1), h * y.std(ddof=1)
    minx, miny, maxx, maxy = gpd.GeoSeries([B], crs=4326).to_crs(32630).total_bounds
    gx, gy = np.meshgrid(np.arange(minx - 500, maxx + 500, 50), np.arange(miny - 500, maxy + 500, 50))
    dens = np.zeros_like(gx)
    for xi, yi in zip(x, y): dens += np.exp(-0.5 * (((gx - xi) / bx) ** 2 + ((gy - yi) / by) ** 2))
    dens = dens / (2 * np.pi * bx * by) * 1e6
    inside = contains_xy(gpd.GeoSeries([B], crs=4326).to_crs(32630).iloc[0], gx, gy)
    lon_g, lat_g = pyproj.Transformer.from_crs(32630, 4326, always_xy=True).transform(gx, gy)
    fig, ax = plt.subplots(figsize=(6.6, 6.4))
    bins = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 10]; cm = ListedColormap(['#f2f6fb', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b']); nm = BoundaryNorm(bins, 6)
    im = ax.pcolormesh(lon_g, lat_g, np.ma.masked_where(~inside, np.minimum(dens, 9.9)), cmap=cm, norm=nm, shading='auto')
    bnd.boundary.plot(ax=ax, color='#13201e', lw=1.2); ax.scatter(fx, fy, s=8, c='k', zorder=5, label='Facilities (n = 50)')
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=[0.125, 0.375, 0.625, 0.875, 1.125, 1.5])
    cb.ax.set_yticklabels(['< 0.25', '0.25–0.5', '0.5–0.75', '0.75–1.0', '1.0–1.25', '> 1.25']); cb.set_label('Facilities per km²')
    ax.legend(loc='lower right', fontsize=7.5)
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect(asp)
    xt = np.arange(-0.52, -0.379, 0.02); yt = np.arange(5.50, 5.641, 0.02)
    ax.set_xticks(xt); ax.set_xticklabels([f'{abs(v):.2f}°W' for v in xt], fontsize=7); ax.set_yticks(yt); ax.set_yticklabels([f'{v:.2f}°N' for v in yt], fontsize=7)
    ax.tick_params(length=2); ax.set_xlabel(''); ax.set_ylabel('')
    x0, y0 = -0.512, 5.5; dx = 2 / 111.32 / np.cos(np.radians(5.56)); ax.plot([x0, x0 + dx], [y0, y0], color='k', lw=2); ax.plot([x0, x0 + dx / 2], [y0, y0], color='w', lw=1)
    ax.text(x0, y0 + 0.0025, '0', ha='center', fontsize=7); ax.text(x0 + dx, y0 + 0.0025, '2 km', ha='center', fontsize=7)
    ax.annotate('N', xy=(-0.394, 5.632), xytext=(-0.394, 5.618), ha='center', fontsize=9, fontweight='bold', arrowprops=dict(arrowstyle='-|>', color='k', lw=1))
    save(fig, 'fig3_kde.png'); plt.close()

    # ---------------- Figure 4: population
    fig, ax = plt.subplots(figsize=(6.2, 6.6))
    d4 = pop / (R['area_km2'] / len(pop))
    bins = [0, 500, 2000, 5000, 10000, 15000]; cm = ListedColormap(['#e6efe9'] + BLUES[1:]); nm = BoundaryNorm(bins, cm.N)
    im = ax.imshow(grid(np.minimum(d4, 14999)), extent=ext, cmap=cm, norm=nm, interpolation='nearest')
    base(ax, 'Population density, 2021 (WorldPop, scaled to the 2021 census)', sel=range(len(F)), roadsOn=False); scalebar(ax); north(ax); labels(ax)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=bins[:-1]); cb.ax.set_yticklabels(['0', '500', '2,000', '5,000', '10,000+']); cb.set_label('Persons per km²')
    ax.scatter([], [], s=16, c='#e34948', edgecolor='white', label='Health facility (n = 50)'); ax.legend(loc='lower right', fontsize=7.5, frameon=True)
    fig.tight_layout(); save(fig, 'fig4_population.png'); plt.close()

    # ---------------- Figure 5: L-function
    L = R['point_pattern']['radii']['100']['Lcurve']; r = np.array(L['r']) / 1000
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    ax.fill_between(r, np.array(L['csr_lo']) / 1000, np.array(L['csr_hi']) / 1000, color='#d6d6d3', label='95% envelope: complete spatial randomness')
    ax.fill_between(r, np.array(L['pop_lo']) / 1000, np.array(L['pop_hi']) / 1000, color='#86b6ef', alpha=0.55, label='95% envelope: facilities placed in proportion to population')
    ax.plot(r, np.array(L['obs']) / 1000, color='#0d366b', lw=2, label='Observed facilities (median of 200 jittered realisations)')
    ax.set_xlabel('Distance r (km)'); ax.set_ylabel('L(r) (km)'); ax.grid(color='#eee', lw=0.6); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc='upper left'); fig.tight_layout(); save(fig, 'fig5_Lfunction.png'); plt.close()

    # ---------------- Figure 6: walking
    wb = [0, 15, 30, 45, 60]; wcm = ListedColormap(BLUES[0:1] + BLUES[1:2] + BLUES[3:4] + BLUES[4:5]); wn = BoundaryNorm(wb, 4)
    panels = [('Any facility', '(a) Any facility', range(len(F))), ('Emergency', '(b) Emergency care', svcidx('Emergency')),
              ('Surgery', '(c) Surgery', svcidx('Surgery')), ('Hospital or polyclinic', '(d) Hospital or polyclinic', hosp)]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 8.0))
    for ax, (k, tt, sel) in zip(axs.ravel(), panels):
        im = ax.imshow(grid(np.minimum(Z(k, 'W'), 59)), extent=ext, cmap=wcm, norm=wn, interpolation='nearest'); base(ax, tt, sel)
    scalebar(axs[1, 0]); north(axs[0, 1]); labels(axs[0, 0])
    cax = fig.add_axes([0.2, 0.045, 0.6, 0.018]); cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[7.5, 22.5, 37.5, 52.5])
    cb.ax.set_xticklabels(['≤ 15 min', '15–30 min', '30–45 min', '> 45 min']); cb.set_label('Walking time along the road network to the nearest facility offering the service')
    fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.1, wspace=0.04, hspace=0.1); save(fig, 'fig6_walking.png'); plt.close()

    # ---------------- Figure 7: driving
    db = [0, 5, 10, 15, 20]; dn = BoundaryNorm(db, 4)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.5))
    for ax, (k, tt, sel) in zip(axs, [('Emergency', '(a) Emergency care', svcidx('Emergency')), ('Hospital or polyclinic', '(b) Hospital or polyclinic', hosp)]):
        im = ax.imshow(grid(np.minimum(Z(k, 'D'), 19.9)), extent=ext, cmap=wcm, norm=dn, interpolation='nearest'); base(ax, tt, sel)
    scalebar(axs[0]); north(axs[1]); labels(axs[0])
    cax = fig.add_axes([0.2, 0.08, 0.6, 0.03]); cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[2.5, 7.5, 12.5, 17.5])
    cb.ax.set_xticklabels(['≤ 5 min', '5–10 min', '10–15 min', '> 15 min']); cb.set_label('Driving time along the road network (free-flow speeds)')
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.2, wspace=0.04); save(fig, 'fig7_driving.png'); plt.close()

    # ---------------- Figure 8: E2SFCA
    eb = [-0.5, 1e-9, 0.5, 1, 2, 3]; ecm = ListedColormap(['#f0efec'] + BLUES[1:]); en = BoundaryNorm(eb, 5)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.5))
    for ax, (k, tt, sel) in zip(axs, [('Emergency', '(a) Emergency care', svcidx('Emergency')), ('Surgery', '(b) Surgery', svcidx('Surgery'))]):
        im = ax.imshow(grid(np.minimum(Z(k, 'E2'), 2.99)), extent=ext, cmap=ecm, norm=en, interpolation='nearest'); base(ax, tt, sel)
    scalebar(axs[0]); north(axs[1]); labels(axs[0])
    cax = fig.add_axes([0.15, 0.08, 0.7, 0.03]); cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-0.25, 0.25, 0.75, 1.5, 2.5])
    cb.ax.set_xticklabels(['None within 30 min', '< 0.5', '0.5–1', '1–2', '> 2'])
    cb.set_label('E2SFCA accessibility (facilities per 10,000 residents, 30-minute walking catchment)')
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.2, wspace=0.04); save(fig, 'fig8_e2sfca.png'); plt.close()


# ============================================================================ 10. figures 1-2
def figures_1_2(R, facdf, geom, data_dir, OUT, districts_path, countries_path):
    """Figure 1 (location map) and Figure 2 (facilities and analytical belts)."""
    plt.rcdefaults(); plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})
    fac = [dict(type=r.type, plon=r.display_lon, plat=r.display_lat) for r in facdf.itertuples()]
    bnd = gpd.GeoSeries([shape(geom)], crs=4326); B = bnd.iloc[0]
    dist = gpd.read_file(districts_path).to_crs(4326); reg = dist.dissolve('RGN_NM2012').reset_index()
    if countries_path:
        ne = gpd.read_file(countries_path).to_crs(4326)
        for col in ['name', 'NAME', 'ADMIN', 'NAME_EN']:
            if col in ne.columns: ne = ne.rename(columns={col: 'name'}); break
    else:
        ne = gpd.GeoDataFrame({'name': ['Ghana']}, geometry=[dist.union_all() if hasattr(dist, 'union_all') else dist.unary_union], crs=4326)
    cm_ = pd.read_csv(os.path.join(data_dir, FILES['communities']))
    BG='#e9ece5'; FILL='#f6e7bb'; SEA='#cfe2f1'; LAND='#e4e4e0'; GH='#f3f3f0'; CEN='#f6c46e'; RED='#d62728'; INK='#111'
    XL=(-0.5225,-0.383); YL=(5.4935,5.6395); asp=1/np.cos(np.radians(5.565))
    COMM={r.community:(r.lon,r.lat,r.label_side,r.label_vertical) for r in cm_.itertuples()}
    def dm(v,k):
        a=abs(v)*60; dg=int(round(a)//60); mi=int(round(a)-dg*60); return f"{dg}°{mi}'{'W' if k=='x' else 'N'}"
    def mainmap(ax,fill=FILL):
        ax.set_facecolor(BG)
        bnd.plot(ax=ax,color=fill,edgecolor=INK,lw=1.7,zorder=2)
        ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect(asp)
        xt=[-(31-i)/60 for i in range(1,8)]; yt=[5+(30+i)/60 for i in range(0,8)]
        ax.set_xticks(xt); ax.set_yticks(yt); ax.set_xticklabels([dm(v,'x') for v in xt]); ax.set_yticklabels([dm(v,'y') for v in yt])
        ax.tick_params(top=True,right=True,labeltop=True,labelright=True,direction='in',length=4,width=0.7,labelsize=7.5,colors='#333')
        for t in ax.get_yticklabels(): t.set_rotation(90); t.set_va('center')
        ax.grid(color='#c9cdc4',lw=0.4,ls=':',zorder=1)
        for s in ax.spines.values(): s.set_linewidth(1.0); s.set_color(INK)
        for txt,x,y in [('AWUTU SENYA\nDISTRICT',-0.5,5.633),('GA SOUTH\nMUNICIPAL',-0.394,5.583),('GOMOA EAST\nDISTRICT',-0.5085,5.522)]:
            ax.text(x,y,txt,ha='center',va='center',fontsize=7.5,style='italic',color='#6f6f6f',linespacing=1.1,zorder=3)
        # north arrow
        ax.add_patch(FancyArrow(-0.3925,5.611,0,0.016,width=0.0022,head_width=0.0062,head_length=0.0055,color=INK,zorder=6,length_includes_head=True))
        ax.text(-0.3925,5.6315,'N',ha='center',va='bottom',fontsize=12,fontweight='bold',zorder=6)
        # scale bar
        k=1/111.32/np.cos(np.radians(5.565)); x0,y0,h=-0.515,5.4985,0.0011
        for i in range(4): ax.add_patch(Rectangle((x0+i*k,y0),k,h,facecolor=INK if i%2==0 else 'white',edgecolor=INK,lw=0.6,zorder=6))
        for v in range(5): ax.text(x0+v*k,y0+h+0.001,str(v),ha='center',va='bottom',fontsize=7.5,zorder=6)
        ax.text(x0+4*k+0.0015,y0+h/2,'Kilometres',va='center',fontsize=7.5,zorder=6)
    def keymaps(f):
        # Ghana
        f.text(0.725,0.955,'Ghana',fontsize=9)
        a=f.add_axes([0.725,0.555,0.255,0.39]); a.set_facecolor(SEA)
        ne[ne.name!='Ghana'].plot(ax=a,color=LAND,edgecolor='#bdbdb8',lw=0.5); ne[ne.name=='Ghana'].plot(ax=a,color=GH,edgecolor='none')
        dist.plot(ax=a,color=GH,edgecolor='#a9a9a4',lw=0.2); reg.plot(ax=a,facecolor='none',edgecolor='#8f8f8a',lw=0.45)
        reg[reg.RGN_NM2012=='Central'].plot(ax=a,color=CEN,edgecolor='#8a6a30',lw=0.4); bnd.plot(ax=a,color=RED,edgecolor=RED,lw=1.6)
        cx0,cy0,cx1,cy1=reg[reg.RGN_NM2012=='Central'].total_bounds
        a.add_patch(Rectangle((cx0-0.08,cy0-0.08),cx1-cx0+0.16,cy1-cy0+0.16,fill=False,edgecolor=RED,lw=1.1))
        a.set_xlim(-3.6,1.6); a.set_ylim(4.35,11.4); a.set_aspect(1); a.set_xticks([]); a.set_yticks([])
        a.text(-0.75,10.3,'GHANA',ha='center',fontsize=9,fontweight='bold')
        a.text(0.05,4.75,'Gulf of Guinea',fontsize=7,style='italic',color='#2c6a9c',ha='center')
        for s in a.spines.values(): s.set_linewidth(1.0)
        # Central region
        f.text(0.725,0.505,'Central Region',fontsize=9)
        b=f.add_axes([0.725,0.255,0.255,0.24]); b.set_facecolor(SEA)
        ne.plot(ax=b,color=LAND,edgecolor='none'); dist.plot(ax=b,color=LAND,edgecolor='#c4c4bf',lw=0.25)
        reg[reg.RGN_NM2012=='Central'].plot(ax=b,color=CEN,edgecolor='#8a6a30',lw=0.6); bnd.plot(ax=b,color=RED,edgecolor='#8b0000',lw=0.6)
        b.set_xlim(cx0-0.12,cx1+0.12); b.set_ylim(cy0-0.18,cy1+0.08); b.set_aspect(1); b.set_xticks([]); b.set_yticks([])
        b.text((cx0+cx1)/2,(cy0+cy1)/2-0.15,'CENTRAL REGION',ha='center',fontsize=8,fontweight='bold',color='#3a2a08')
        bx,by=B.representative_point().x,B.representative_point().y
        b.annotate('Awutu Senya East',xy=(bx,by+0.02),xytext=(bx-0.35,cy1-0.02),fontsize=7,ha='center',arrowprops=dict(arrowstyle='-',color=INK,lw=0.7))
        b.text(cx0+0.05,cy0-0.13,'Gulf of Guinea',fontsize=6.5,style='italic',color='#2c6a9c')
        for s in b.spines.values(): s.set_linewidth(1.0)
    def notes(f,y=0.165,src='Boundary: digitized from Doe et al. (2022)\nCommunities: Doe et al. (2022)\nRegions: Ghana district boundaries (2012)'):
        f.add_artist(Rectangle((0.725,y),0.255,0.072,transform=f.transFigure,facecolor='white',edgecolor=INK,lw=0.8))
        f.text(0.732,y+0.036,'Coordinate system:\nGCS WGS 1984 (EPSG:4326)\nAnalysis: WGS 84 / UTM Zone 30N',fontsize=7,va='center',linespacing=1.25)
        f.text(0.732,y-0.012,src,fontsize=6.3,va='top',color='#444',linespacing=1.3)
    def nolab(f):
        for a in f.axes: a.set_xlabel(''); a.set_ylabel('')
    def frame(f):
        nolab(f)
        f.add_artist(Rectangle((0.006,0.008),0.988,0.984,transform=f.transFigure,fill=False,edgecolor=INK,lw=1.0))
    # ---------------- Figure 1
    f=plt.figure(figsize=(9.4,7.2)); ax=f.add_axes([0.06,0.055,0.62,0.9]); mainmap(ax)
    for nm,(x,y,h,v) in COMM.items():
        ax.plot(x,y,'s',ms=4.6,color=RED,mec='#7a0000',mew=0.4,zorder=5)
        ax.text(x+(0.0016 if h=='r' else -0.0016),y+(0.0012 if v=='b' else -0.0012),nm,ha='left' if h=='r' else 'right',va='bottom' if v=='b' else 'top',fontsize=7.6,color=INK,zorder=5)
    ax.text(-0.4725,5.578,'AWUTU SENYA EAST\nMUNICIPAL',ha='center',va='center',fontsize=9,fontweight='bold',color='#6b5320',linespacing=1.1,zorder=5)
    lg=ax.legend(handles=[Patch(facecolor=FILL,edgecolor=INK,label='Awutu Senya East Municipal'),Line2D([],[],marker='s',ls='',color=RED,mec='#7a0000',ms=6,label='Communities')],
        loc='lower right',fontsize=8,title='Legend',title_fontsize=8.5,frameon=True,fancybox=False,edgecolor=INK,borderpad=0.6)
    lg.get_frame().set_linewidth(0.8); lg.set_zorder(7)
    keymaps(f); notes(f); frame(f)
    f.savefig(os.path.join(OUT,'fig1_studyarea.png'),dpi=300); plt.close()
    # ---------------- Figure 2
    TY=[('CHPS','CHPS compound','#2a78d6','o',38),('Clinic','Clinic','#eb6834','s',34),('Health Center','Health centre','#1baf7a','D',32),('Maternity Home','Maternity home','#e87ba4','^',44),('Hospital','Hospital','#4a3aa7','P',60),('Polyclinic','Polyclinic','#e34948','*',120)]
    f=plt.figure(figsize=(9.4,7.2)); ax=f.add_axes([0.06,0.055,0.62,0.9]); mainmap(ax)
    BT={'Northern':(5.575,9),'Middle':(5.545,5.575),'Kasoa core':(0,5.545)}
    tints={'Northern':'#f6e7bb','Middle':'#f1dda3','Kasoa core':'#ead08a'}
    for b,(lo,hi) in BT.items():
        gpd.GeoSeries([B.intersection(box(-1,lo,1,hi))],crs=4326).plot(ax=ax,color=tints[b],edgecolor='none',zorder=2)
    bnd.boundary.plot(ax=ax,color=INK,lw=1.7,zorder=3)
    for y in (5.545,5.575):
        x0,_,x1,_=B.intersection(box(-1,y-1e-5,1,y+1e-5)).bounds; ax.plot([x0,x1],[y,y],ls=(0,(6,3)),color='#5a4612',lw=1.1,zorder=4)
    for txt,x,y in [('NORTHERN BELT',-0.482,5.612),('MIDDLE BELT',-0.483,5.566),('KASOA CORE',-0.474,5.539)]:
        ax.text(x,y,txt,fontsize=8.5,fontweight='bold',color='#6b5320',ha='center',zorder=5)
    for t,lab,c,m,sz in TY:
        sel=[x for x in fac if x['type']==t]
        ax.scatter([x['plon'] for x in sel],[x['plat'] for x in sel],s=sz,c=c,marker=m,edgecolor='white',lw=0.7,zorder=6)
    H=[Line2D([],[],marker=m,ls='',color=c,mec='white',ms=7 if m!='*' else 11,label=f'{lab} ({sum(1 for x in fac if x["type"]==t)})') for t,lab,c,m,sz in TY]
    # right column: belt summary
    f.text(0.725,0.955,'Analytical belts',fontsize=9)
    a=f.add_axes([0.725,0.585,0.255,0.36]); a.axis('off'); a.add_patch(Rectangle((0,0),1,1,transform=a.transAxes,fill=False,lw=1.0,edgecolor=INK))
    BL=R['belt']
    _ks=['Northern','Middle','Kasoa core']; _tot=round(BL['All']['area']*10); _fl=[int(BL[k]['area']*10) for k in _ks]
    for _i in sorted(range(3),key=lambda i:-(BL[_ks[i]]['area']*10-_fl[i]))[:_tot-sum(_fl)]: _fl[_i]+=1
    area={k:f'{v/10:.1f}' for k,v in zip(_ks,_fl)}   # largest-remainder rounding so belts sum to the total
    y=0.93
    for b,lab,lims in [('Northern','Northern belt','north of 5.575°N'),('Middle','Middle belt','5.545–5.575°N'),('Kasoa core','Kasoa core','south of 5.545°N')]:
        a.add_patch(Rectangle((0.05,y-0.1),0.09,0.09,transform=a.transAxes,facecolor=tints[b],edgecolor=INK,lw=0.6))
        a.text(0.18,y-0.01,lab,fontsize=8.5,fontweight='bold',va='top',transform=a.transAxes)
        a.text(0.18,y-0.085,f"{lims}\n{area[b]} km²  ·  {BL[b]['pop']:,.0f} residents\n{BL[b]['fac']} facilities ({BL[b]['fac']/BL[b]['pop']*1e4:.2f} per 10,000)",fontsize=7.2,va='top',transform=a.transAxes,linespacing=1.35)
        y-=0.31
    a2=f.add_axes([0.725,0.255,0.255,0.31]); a2.axis('off')
    a2.add_patch(Rectangle((0,0),1,1,transform=a2.transAxes,fill=False,lw=1.0,edgecolor=INK))
    H2=H+[Patch(facecolor=FILL,edgecolor=INK,lw=1.2,label='Municipal boundary'),Line2D([],[],ls=(0,(6,3)),color='#5a4612',lw=1.1,label='Belt limit')]
    lg=a2.legend(handles=H2,loc='upper left',fontsize=7.5,title='Legend',title_fontsize=8.5,frameon=False,borderaxespad=0.6,labelspacing=0.6); lg._legend_box.align='left'
    notes(f,src='Boundary: digitized from Doe et al. (2022)\nFacilities: ASEM Municipal Health Directorate (2022)\nCo-located facilities drawn slightly apart')
    frame(f)
    f.savefig(os.path.join(OUT, 'fig2_facilities.png'), dpi=300); plt.close()


# ============================================================================ 11. boundary tracing (optional)
# map frame and graticule tick marks (pixels, detected on the 2000 x 1564 figure)
FRAME = dict(left=87, right=1543, top=87, bottom=1450)
LON_TICKS_TOP = [(383, 85), (693, 85), (1001, 85), (1311.5, 85)]
LON_TICKS_BOTTOM = [(390, 1452), (698, 1452), (1008.5, 1452), (1317, 1452)]
LON_VALUES = [-0.5, -0.466667, -0.433333, -0.4]                    # 0°30', 28', 26', 24' W
LAT_TICKS_RIGHT_Y = [91, 433, 773.5, 1113.5]
LAT_VALUES = [5.633333, 5.6, 5.566667, 5.533333]                   # 5°38', 36', 34', 32' N
ROTATION = 0.00475                                                 # px of y per px of x (from top/bottom tick offset)

# straight joins between visible line ends where the boundary is hidden under labels
BRIDGES = [((859, 342), (851, 359)), ((817, 396), (802, 415)), ((718, 399), (706, 385)), ((394, 501), (401, 513)),
           ((406, 572), (418, 597)), ((509, 746), (522, 760)), ((1254, 1288), (1253, 1286)), ((1248, 1278), (1227, 1255)),
           ((1225, 1245), (1197, 1216)), ((1192, 1209), (1204, 1189)), ((1187, 1016), (1184, 982)), ((1187, 952), (1205, 942)),
           ((1205, 925), (1201, 923)), ((1197, 730), (1206, 715)), ((1220, 613), (1218, 599))]
SEED = (650, 1000)                                                 # (row, col) inside the municipality


def georeference():
    xs = np.array([p[0] for p in LON_TICKS_TOP + LON_TICKS_BOTTOM]); ys = np.array([p[1] for p in LON_TICKS_TOP + LON_TICKS_BOTTOM])
    lons = np.array(LON_VALUES * 2)
    ry = np.array(LAT_TICKS_RIGHT_Y); lx = np.r_[[1544] * 4, [85] * 4]; ly = np.r_[ry, ry + ROTATION * 1459]
    lats = np.array(LAT_VALUES * 2)
    cl = np.linalg.lstsq(np.c_[xs, ys, np.ones(8)], lons, rcond=None)[0]
    ct = np.linalg.lstsq(np.c_[lx, ly, np.ones(8)], lats, rcond=None)[0]
    ex = (np.c_[xs, ys, np.ones(8)] @ cl - lons) * 111320 * np.cos(np.radians(5.57))
    ey = (np.c_[[1544] * 4, ry, np.ones(4)] @ ct - lats[:4]) * 110600
    r = np.r_[ex, ey]
    return cl, ct, float(np.sqrt((r ** 2).mean())), float(np.abs(r).max())




def trace_boundary(png_path):
    """Re-digitize the 'new boundary' from Doe et al. (2022) Figure 1 (2000 x 1564 px figure
    extracted from page 3 of the article PDF, e.g. with: pdfimages -f 3 -l 3 -png article.pdf fig).
    Returns the polygon (lon/lat) and the inner-edge, centre-line and outer-edge areas (km2)."""
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    from shapely.geometry import Polygon
    from skimage import measure, morphology
    im = np.array(Image.open(png_path).convert('RGB')).astype(int)
    if im.shape[:2] != (1564, 2000):
        raise ValueError('expected the native 2000 x 1564 figure from the article PDF')
    Rr, Gg, Bb = im[..., 0], im[..., 1], im[..., 2]
    blue = (Bb > 140) & (Bb - Rr > 70) & (Bb - Gg > 35) & (Rr < 130)
    blue[:, FRAME['right']:] = False; blue[:FRAME['top']] = False; blue[FRAME['bottom']:] = False; blue[:, :FRAME['left']] = False
    ring_img = Image.fromarray(morphology.binary_closing(blue, morphology.disk(6)).astype('uint8') * 255)
    d = ImageDraw.Draw(ring_img)
    for p, q in BRIDGES: d.line([p, q], fill=255, width=7)
    ring = np.array(ring_img) > 0
    filled = ndi.binary_fill_holes(ring); inner = filled & ~ring
    lab, n = ndi.label(inner); region = lab == lab[SEED]
    half = int(round(np.median(ndi.distance_transform_edt(ring)[morphology.skeletonize(ring)])))
    cl, ct, rmse, emax = georeference()
    geo = lambda x, y: (cl[0] * x + cl[1] * y + cl[2], ct[0] * x + ct[1] * y + ct[2])
    T = pyproj.Transformer.from_crs(4326, UTM, always_xy=True)
    out = dict(rmse_m=rmse, max_error_m=emax)
    for name, m in [('inner_edge', region), ('centre_line', ndi.binary_dilation(region, iterations=half)), ('outer_edge', filled)]:
        c = max(measure.find_contours(m.astype(float), 0.5), key=len); lo, la = geo(c[:, 1], c[:, 0])
        out[name + '_km2'] = Polygon(zip(*T.transform(lo, la))).area / 1e6
        if name == 'centre_line':
            poly = Polygon(zip(lo, la)).simplify(0.00002)
    return poly, out


# ============================================================================ 12. printing
def section(title):
    print('\n' + '=' * 100 + '\n ' + title + '\n' + '=' * 100)


def print_results(R, t1, t2, pp):
    S = R['services']; m = pp['radii'][str(MAIN_RADIUS)]
    section('STUDY AREA AND DATA')
    print(f"Boundary area (Doe et al. 2022, digitized): {R['area_km2']:.2f} km2")
    print(f"Facilities: {R['n_facilities']} ({R['facilities_inside']} strictly inside; the rest within "
          f"{R['facility_max_distance_outside_m']:.0f} m of the line)")
    print(f"Co-located facilities: {pp['shared']['points_shared']} at {pp['shared']['groups']} shared points; "
          f"{pp['shared']['unique_sites']} distinct locations")
    print(f"Population cells: {R['n_cells']:,}; raw WorldPop total {R['pop_raw']:,.0f} -> scaled to census {CENSUS_2021:,}")
    print(f"Roads: {R['network']['road_km']:,.0f} km (boundary + 2 km), {R['network']['road_km_inside']:,.0f} km inside; "
          f"main connected component {100 * R['network']['main_component_share']:.1f}% of length")
    na = R['network_access']
    print(f"Facility-to-road distance: median {na['fac_snap_median']:.0f} m, max {na['fac_snap_max']:.0f} m; "
          f"cell-to-road distance: median {na['cell_road_median']:.0f} m, 95th pct {na['cell_road_p95']:.0f} m")

    section('TABLE 1. Facilities by type and ownership')
    print(t1.to_string())
    to = S['type_ownership']
    print(f"\nType x sector: chi2 = {to['chi2']:.1f}, permutation p = {to['p_perm']:.4f}, Cramer's V = {to['cramers_v']:.2f}")

    section('TABLE 2. Service availability by sector (Fisher exact, Holm-adjusted)')
    t = t2[['service', 'all_n', 'all_pct', 'public_n', 'public_pct', 'private_n', 'private_pct', 'p_holm']].copy()
    t[['all_pct', 'public_pct', 'private_pct']] = t[['all_pct', 'public_pct', 'private_pct']].round(0).astype(int)
    t['p_holm'] = [('< 0.001' if p < 0.001 else f'{p:.3f}') for p in t['p_holm']]
    print(t.to_string(index=False))
    b = S['breadth']
    print(f"\nServices offered (of 21): median public {b['median_public']}, private/faith-based {b['median_private']} "
          f"(Mann-Whitney p = {b['mann_whitney_p']:.2e}); Kruskal-Wallis across types p = {b['kruskal_p']:.2e}")
    print('Median by type:', {k: v for k, v in b['median_by_type'].items()})
    print(f"Services significantly less available in public facilities (Holm p < 0.05): {S['n_holm_significant']} of 21")

    section('TABLE 3. Nearest-neighbour analysis (100 m displacement, 200 realizations, 999 simulations)')
    rows = []
    for s in ['All facilities', 'Public', 'Private/faith-based', 'CHPS compounds']:
        v = m[s]
        rows.append([s, v['n'], round(v['obs']), round(v['exp']), f"{v['R']:.2f} ({v['R_lo']:.2f}-{v['R_hi']:.2f})", round(v['z'], 2),
                     round(v['pop_exp']), round(v['R_pop'], 2), v['p_csr'], v['p_pop']])
    print(pd.DataFrame(rows, columns=['Group', 'n', 'Obs NN (m)', 'Exp CSR (m)', 'NNR vs CSR', 'z', 'Exp pop (m)', 'NNR vs pop',
                                      'p CSR', 'p pop']).to_string(index=False))
    print(f"With recorded coordinates (no displacement): NNR = {pp['radii']['0']['All facilities']['R']:.2f}")
    print(f"L-function global MAD test: p = {m['L']['p_csr']:.3f} vs CSR; p = {m['L']['p_pop']:.3f} vs population "
          f"(p < 0.05 in {100 * m['L']['share_pop05']:.0f}% of realizations); above population envelope at r = {m['Lcurve']['above_pop_r']} m")
    print(f"Random labelling (private vs public): median p = {m['RL']['median_p']:.3f}; p < 0.05 in {100 * m['RL']['share05']:.0f}% of realizations")
    print(f"Population null model: >= 2 facilities shared a cell in {100 * pp['pop_dup_share']:.0f}% of simulations")

    section('TABLE 4. Sensitivity to the displacement radius')
    rows = []
    for r in JITTER_RADII:
        x = pp['radii'][str(r)]
        rows.append([f'{r} m' if r else 'none', round(x['All facilities']['R'], 2), round(x['All facilities']['R_pop'], 2), round(x['Public']['R'], 2),
                     round(x['Private/faith-based']['R'], 2), f"{x['L']['p_pop']:.3f} ({100 * x['L']['share_pop05']:.0f}%)",
                     f"{x['RL']['median_p']:.3f} ({100 * x['RL']['share05']:.0f}%)", round(x['All facilities']['R_pop_norep'], 2), f"{x['L']['p_pop_norep']:.3f}"])
    print(pd.DataFrame(rows, columns=['Radius', 'NNR CSR', 'NNR pop', 'NNR public', 'NNR private', 'L p pop (share)', 'RL p (share)',
                                      'NNR pop no-repl.', 'L p no-repl.']).to_string(index=False))

    section('KERNEL DENSITY')
    print(f"Bandwidth {R['kde']['bw_x']:.0f} m (E-W) x {R['kde']['bw_y']:.0f} m (N-S); peak {R['kde']['peak']:.2f} facilities/km2")

    section('TABLE 5. Population-weighted network accessibility (whole municipality)')
    rows = []
    for g, n in R['n_offering'].items():
        v = R['acc'][f'{g}|All']; nb = R['acc'][f'{g}|Northern']
        rows.append([g, n, round(v['pop_w15'], 1), f"{v['pop_w30']:.1f} ({v['n_w30']:,.0f})", round(v['med_walk'], 1), round(v['pop_d5'], 1),
                     round(v['pop_sl1'], 1), round(nb['pop_w30'], 1)])
    print(pd.DataFrame(rows, columns=['Nearest facility offering', 'n', '<=15 min walk %', '>30 min walk % (n)', 'Median walk',
                                      '<=5 min drive %', '<=1 km straight %', 'North >30 min %']).to_string(index=False))

    section('Accessibility by belt (all services)')
    df = pd.DataFrame([dict(group=k.split('|')[0], belt=k.split('|')[1], **v) for k, v in R['acc'].items()])
    print(df[['group', 'belt', 'pop_w15', 'pop_w30', 'n_w30', 'pop_d5', 'pop_d15', 'med_walk', 'med_drive']].round(1).to_string(index=False))

    section('TABLE 6. Belts: population, supply and median walking time (minutes)')
    # belt areas rounded with the largest-remainder method so the three belts add up to the total
    ks = ['Northern', 'Middle', 'Kasoa core']; tot = round(R['belt']['All']['area'] * 10); fl = [int(R['belt'][k]['area'] * 10) for k in ks]
    for i in sorted(range(3), key=lambda i: -(R['belt'][ks[i]]['area'] * 10 - fl[i]))[:tot - sum(fl)]: fl[i] += 1
    area_disp = dict(zip(ks, [f / 10 for f in fl])); area_disp['All'] = tot / 10
    rows = []
    for bname in ['Northern', 'Middle', 'Kasoa core', 'All']:
        v = R['belt'][bname]
        rows.append([bname, area_disp[bname], round(v['pop']), v['fac'], round(v['fac'] / v['pop'] * 1e4, 2),
                     *[round(R['acc'][f'{g}|{bname}']['med_walk'], 1) for g in ['Any facility', 'Delivery', 'Emergency', 'Laboratory', 'Hospital or polyclinic']],
                     round(R['acc'][f'Emergency|{bname}']['pop_w30'], 1)])
    print(pd.DataFrame(rows, columns=['Belt', 'Area km2', 'Residents', 'Facilities', 'Per 10,000', 'Any', 'Delivery', 'Emergency', 'Lab',
                                      'Hosp/poly', '>30 min to emergency %']).to_string(index=False))

    section('TABLE 7. E2SFCA: mean index per 10,000 residents (% with none within 30 min)')
    rows = []
    for g, d in R['e2sfca'].items():
        rows.append([g, *[f"{d[b]['mean']:.2f} ({d[b]['zero']:.1f})" for b in ['Northern', 'Middle', 'Kasoa core', 'All']], round(d['All']['gini'], 2)])
    print(pd.DataFrame(rows, columns=['Service', 'Northern', 'Middle', 'Kasoa core', 'Whole', 'Gini']).to_string(index=False))

    section('THIESSEN CATCHMENTS')
    th = R['thiessen']
    print(f"{th['n']} sites; area {th['area_min']:.2f}-{th['area_max']:.1f} km2 (median {th['area_med']:.2f}; Gini {th['gini_area']:.2f}); "
          f"residents {th['pop_min']:,.0f}-{th['pop_max']:,.0f} (median {th['pop_med']:,.0f}; Gini {th['gini_pop']:.2f})")


# ============================================================================ 13. main
def check_inputs():
    missing = [FILES[k] for k in ['facilities', 'boundary', 'population', 'roads'] if not os.path.exists(os.path.join(DATA_DIR, FILES[k]))]
    if missing:
        raise FileNotFoundError(f"These required files are missing from\n  {DATA_DIR}\n  -> " + '\n  -> '.join(missing))


def figure_7(R, fig_dir):
    """Fig. 7: each belt's value relative to the whole municipality for area-based,
    population-based and service-specific (E2SFCA) measures (log scale)."""
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    plt.rcdefaults()
    belts = ['Northern', 'Middle', 'Kasoa core']
    B = R['belt']
    rows = [('Facilities per km\u00b2 (area-based)', [B[b]['fac'] / B[b]['area'] for b in belts], B['All']['fac'] / B['All']['area']),
            ('Facilities per 10,000 residents', [B[b]['fac'] / B[b]['pop'] for b in belts], B['All']['fac'] / B['All']['pop'])]
    for g, lab in [('Any facility', 'any facility'), ('Delivery', 'delivery'), ('Laboratory', 'laboratory'),
                   ('Emergency', 'emergency care'), ('Surgery', 'surgery'), ('Hospital or polyclinic', 'hospital or polyclinic')]:
        d = R['e2sfca'][g]
        rows.append((f'E2SFCA, {lab}', [d[b]['mean'] for b in belts], d['All']['mean']))
    cols = ['#257de0', '#f47230', '#00b894']; mk = ['o', 's', 'D']; names = ['Northern belt', 'Middle belt', 'Kasoa core']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=300)
    for i, (lab, v, m) in enumerate(rows):
        y = len(rows) - 1 - i; r = np.array(v) / m
        ax.plot([r.min(), r.max()], [y, y], color='#c8c8c8', lw=1.2, zorder=1)
        close = abs(r[0] - r[1]) < 0.03                       # separate near-identical markers
        for k in range(3):
            dy = (0.13 if k == 0 else -0.13 if k == 1 else 0) if close else 0
            ax.scatter(r[k], y + dy, s=46, marker=mk[k], color=cols[k], edgecolor='white', linewidth=1.2, zorder=3,
                       label=names[k] if i == 0 else None)
        lo = int(np.argmin(r))
        txt = f'{r[lo]:.2f}' + (f' ({names[lo].split()[0].lower()}; {names[1 - lo].split()[0].lower()} {r[1 - lo]:.2f})' if close and lo < 2 else '')
        ax.text(r[lo] / 1.12, y, txt, ha='right', va='center', fontsize=7.5, color='#444')
    ax.axvline(1, color='#666', lw=0.9, ls='--', zorder=0)
    ax.text(1.03, len(rows) - 0.35, 'municipal level', fontsize=7.5, color='#555', va='bottom')
    ax.axhline(5.5, color='#e2e2e2', lw=0.8)
    ax.set_xscale('log'); ax.set_xlim(0.03, 3.5)
    t = [0.05, 0.1, 0.25, 0.5, 1, 2]
    ax.xaxis.set_major_locator(FixedLocator(t)); ax.xaxis.set_major_formatter(FixedFormatter([str(x) for x in t])); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlabel('Belt value relative to the whole municipality (log scale; 1 = municipal level)')
    for sp in ['top', 'right', 'left']: ax.spines[sp].set_visible(False)
    ax.tick_params(axis='y', length=0); ax.grid(axis='x', color='#eeeeee', lw=0.6); ax.set_axisbelow(True)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.1), ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.6)
    fig.tight_layout(); os.makedirs(fig_dir, exist_ok=True)
    fig.savefig(os.path.join(fig_dir, 'fig7_metric_comparison.png'), dpi=300, facecolor='white'); plt.close(fig)
    plt.rcdefaults()


def main():
    check_environment()
    print('Data folder  :', DATA_DIR)
    print('Output folder:', OUTPUT_DIR)
    check_inputs()

    if RUN_BOUNDARY_TRACING:
        png = os.path.join(DATA_DIR, FILES['doe_figure'])
        poly, info = trace_boundary(png)
        section('BOUNDARY DIGITIZATION (Doe et al. 2022, Fig. 1)')
        print(f"Georeferencing RMSE {info['rmse_m']:.1f} m (max {info['max_error_m']:.1f} m); areas: inner {info['inner_edge_km2']:.2f}, "
              f"centre line {info['centre_line_km2']:.2f}, outer {info['outer_edge_km2']:.2f} km2 (published 95.94 km2)")

    log('loading inputs'); fac, geom, bnd = load_inputs(DATA_DIR)
    P = pyproj.Transformer.from_crs(4326, UTM, always_xy=True)
    fac_xy = np.c_[P.transform(fac.lon.to_numpy(), fac.lat.to_numpy())]
    R = {'area_km2': bnd.area / 1e6, 'n_facilities': len(fac),
         'facilities_inside': int(sum(bnd.contains(Point(*p)) for p in fac_xy)),
         'facility_max_distance_outside_m': float(max([bnd.exterior.distance(Point(*p)) for p in fac_xy if not bnd.contains(Point(*p))] or [0]))}
    log('service availability statistics'); R['services'], t1, t2 = service_statistics(fac)
    log('population'); cells = population_cells(DATA_DIR, geom, bnd)
    R['pop_raw'] = cells['pop_raw_total']; R['n_cells'] = len(cells['pop'])
    Bm = belt_masks(cells['lat'])
    flat = fac.lat.to_numpy()
    fbelt = np.where(flat >= 5.575, 'Northern', np.where(flat >= 5.545, 'Middle', 'Kasoa core'))
    R['belt'] = {b: dict(area=float(m.sum() * cells['cell_area']), pop=float(cells['pop'][m].sum()),
                         fac=int((fbelt == b).sum()) if b != 'All' else len(fac)) for b, m in Bm.items()}
    log('road network'); G, R['network'] = build_network(DATA_DIR, bnd)
    sel = lambda s: list(np.where(fac[svc_col(s)].to_numpy() == 1)[0])
    groups = {'Any facility': list(range(len(fac))), 'Public facility': list(np.where(fac.sector == 'Public')[0]),
              'Immunization': sel('Immunisation'),
              **{s: sel(s) for s in ['Antenatal care', 'Delivery', 'Pharmacy', 'Laboratory', 'Emergency', 'Ultrasound', 'Surgery']},
              'Hospital or polyclinic': list(np.where(fac.type.isin(['Hospital', 'Polyclinic']))[0])}
    R['n_offering'] = {g: len(v) for g, v in groups.items()}
    log('travel times (walking and driving, every service)'); T, per_fac, R['network_access'] = travel_times(G, fac_xy, cells, groups)
    R['acc'] = accessibility_summary(T, cells)
    log('E2SFCA'); R['e2sfca'], E2S = e2sfca(per_fac, groups, cells)
    log('Thiessen catchments'); R['thiessen'] = thiessen(fac_xy, bnd, cells)
    log('point-pattern analysis and sensitivity (the longest step)'); pp = point_pattern(fac, fac_xy, bnd, cells); R['point_pattern'] = pp
    log('kernel density'); R['kde'], _ = kde(fac_xy, bnd)

    # -------- 1) print everything in the console
    print_results(R, t1, t2, pp)

    # -------- 2) save everything to the output folder
    section('SAVING OUTPUTS')
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    json.dump(R, open(os.path.join(OUTPUT_DIR, 'results.json'), 'w'), indent=1, default=float)
    write_tables(OUTPUT_DIR, t1, t2, R['acc'], R, R['e2sfca'], pp)
    cell_df = pd.DataFrame(dict(lon=cells['lon'], lat=cells['lat'], population=cells['pop']))
    for g, d in T.items():
        cell_df[f'walk_min_{g}'] = d['W']; cell_df[f'drive_min_{g}'] = d['D']; cell_df[f'straight_m_{g}'] = d['SL']
    for g, v in E2S.items(): cell_df[f'e2sfca_{g}'] = v
    cell_df.to_csv(os.path.join(OUTPUT_DIR, 'cells_travel_times.csv'), index=False)
    if RUN_BOUNDARY_TRACING:
        json.dump({'type': 'FeatureCollection', 'features': [{'type': 'Feature', 'properties': {'source': 'Doe et al. (2022) Fig. 1'},
                   'geometry': {'type': 'Polygon', 'coordinates': [list(map(list, poly.exterior.coords))]}}]},
                  open(os.path.join(OUTPUT_DIR, 'boundary_retraced.geojson'), 'w'))
    if MAKE_FIGURES:
        fig_dir = os.path.join(OUTPUT_DIR, 'figures')
        figures_3_8(R, cell_df, fac, geom, DATA_DIR, fig_dir)
        figure_7(R, fig_dir)
        dpath = os.path.join(DATA_DIR, FILES['districts'])
        cpath = next((os.path.join(DATA_DIR, c) for c in FILES['countries'] if os.path.exists(os.path.join(DATA_DIR, c))), None)
        if os.path.exists(dpath) and os.path.exists(os.path.join(DATA_DIR, FILES['communities'])):
            figures_1_2(R, fac, geom, DATA_DIR, fig_dir, dpath, cpath)
        else:
            print('Figures 1-2 skipped (put 216_ghana_district_shapefile.* and communities_doe2022.csv in the Data folder to draw them)')
    for root, _, files in os.walk(OUTPUT_DIR):
        for fn in sorted(files):
            print('  saved:', os.path.join(root, fn))
    print('\nDone.')


if __name__ == '__main__':
    main()
