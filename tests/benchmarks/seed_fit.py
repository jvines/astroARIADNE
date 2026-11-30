"""One ARIADNE II refit (fit_plot_one.py settings but the library sampler defaults, no plots) with a fresh out
folder; per-grid ln Z and the IRX ln B to JSON. Usage: seed_fit.py <gaia_id> <seed> <out_root>"""
import os, sys, json, glob, pickle, warnings, socket
import numpy as np
warnings.filterwarnings('ignore')
socket.setdefaulttimeout(60)
from astroARIADNE.star import Star
from astroARIADNE.fitter import Fitter
gaia_id, seed, root = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
np.random.seed(seed)
out = f'{root}/{gaia_id}_s{seed}'
os.makedirs(out, exist_ok=True)
s = Star.from_nc(os.path.join(os.environ['IRX_FROZEN'], f'{gaia_id}.nc'), verbose=False)
ex = json.load(open(os.environ['IRX_EXCLUDE'])).get(f'survey:{gaia_id}') or {}
for b in [b for b in ex.get('drop', []) if b in list(s.filter_names)]:
    s.remove_mag(b)
_ast = json.load(open(os.environ['IRX_ASTROMETRY'])).get(str(int(gaia_id))) or {}
for _k in ('ruwe', 'astrometric_excess_noise_sig', 'non_single_star'):
    if _ast.get(_k) is not None:
        setattr(s, _k, _ast[_k])
f = Fitter(); f.star = s
f.setup = ['dynesty']   # library defaults: nlive 2000, dlogz 0.01, one run
f.seed = seed
f.av_law = 'fitzpatrick'; f.estimate_age = False
f.irx_error_budget = 'covariant'
f.out_folder = out
f.prior_setup = {'teff': 'default', 'logg': 'default', 'z': 'default',
                 'dist': 'default', 'rad': 'default', 'Av': 'default'}
f.fit_irx()
res = {'gaia_id': gaia_id, 'seed': seed, 'lnZ': {}, 'lnZerr': {}}
for p in sorted(glob.glob(f'{out}/*_out.pkl')):
    g = os.path.basename(p)[:-8]
    o = pickle.load(open(p, 'rb'))
    if 'global_lnZ' in o:
        res['lnZ'][g] = float(o['global_lnZ']); res['lnZerr'][g] = float(o.get('global_lnZerr', np.nan))
d = Fitter.read_netcdf(f'{out}/ariadne_result.nc')
sm = (d.get('irx') or {}).get('_summary') or {}
res['lnbf'] = sm.get('lnbf_disk_companion'); res['excess_class'] = sm.get('excess_class')
res['noise_params'] = [n for n in (f.star.filter_names if hasattr(f.star, 'filter_names') else [])][:0]
json.dump(res, open(f'{root}/res_{gaia_id}_s{seed}.json', 'w'), indent=1, default=float)
print(json.dumps(res, default=float))
# provenance of each grid (commit, sampler settings, ln Z error method)
res['provenance'] = {}
for p in sorted(glob.glob(f'{out}/*_out.pkl')):
    o = pickle.load(open(p, 'rb'))
    res['provenance'][os.path.basename(p)[:-8]] = o.get('provenance')
json.dump(res, open(f'{root}/res_{gaia_id}_s{seed}.json', 'w'), indent=1, default=float)
