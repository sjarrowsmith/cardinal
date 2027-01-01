"""Made the *_v1.npz files here: runs Cardinal v1 (git tag v1.0, in its own conda environment) on
one example bolide. Kept as a record; the paths are those of the v1 repository.

    python make_v1_reference.py <v1 folder> <v1 folder> I57US is57.site <start> <end> I57US.npz
"""
import sys, time
sys.path.insert(0, sys.argv[1]); repo, arr, site, t0, t1, out = sys.argv[2:8]
import numpy as np, cardinal as c1
from obspy import read, UTCDateTime
d = f'{repo}/Data/Bolide_Infrasound/{arr}'
st = read(f'{d}/{arr}.mseed')
print(arr, [(tr.id, tr.stats.sampling_rate, tr.stats.npts, str(tr.stats.starttime)[:19]) for tr in st][:14], flush=True)
st = st.select(channel='BDF')
t = st[0].stats.starttime
st.trim(UTCDateTime(t0), UTCDateTime(t1))
c1.append_location_info(st, f'{d}/{site}')
fb = c1.make_custom_fbands(f_min=0.02, f_max=11, win_min=30, win_max=335.4, type='third_octave')
fb['fmax'].values[-1] = np.round(fb['fmax'].values[-1], 0)
a = time.time(); T,B,V,S = c1.sliding_time_array_fk_multifreq(st, fb, None, signal_type='infrasound'); dt = time.time()-a
ref = st[0].stats.starttime.matplotlib_date; r = {}
for name, kw in dict(default={}, percentile=dict(dist_threshold=1, min_pixels=100, sigma_b=10, p_threshold=0.075)).items():
    ix, pix, fam = c1.make_families(T,B,V,S,fb,ref,family_grouping='adaptive_kdtree_window', **kw)
    df = c1.df_families(ref, fam); r['det_'+name] = df.values; print(arr, name); print(df.round(3).to_string())
np.savez_compressed(out, T=T, B=B, V=V, S=S, bands=fb.values.astype(float), seconds=dt, **r)
print(arr, 'fk seconds', round(dt,1), S.shape)
