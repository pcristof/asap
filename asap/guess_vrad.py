import numpy as np
from scipy.interpolate import interp1d
from asap.analysis_tools import doppler
from asap.ccf import ccf_2d
from asap import mask_tools as msk_tls
from importlib.resources import files
import glob

def guess_vrad_5_old(med_wvl, med_spectrum, teff=None, return_ccf=False):
    '''New attempt at deriving the radial velocity from a star.
    In this version we try to nor resample the observation spectrum
    TODO: Could be improve by fitting a gaussian onto the central peak
    TODO: Handle cases were we have different wavelength ranges !
    '''
    #
    # order = 33 # order used to compute cross corr
    resample=True
    # data_folder = paths.data_folder
    
    ## Here we want to check the temperatures against the available files to take the closest temperature?
    # p = files("asap.support_data")    
    # available_files = glob.glob(str(p)+'/vald*')  
    # teffs = []
    # for file in available_files:
    #     if file.split('/')[-1]=='vald-lines': continue ## Backward compatibility
    #     else: _teff = int(file.split('/')[-1].split('_')[2]); teffs.append(_teff)
    # res = np.abs(teff-np.array(teffs))
    # ii = np.where(res==res.min())[0][0]
    # ## Overwrite the passed teff, because now we are useing the closest available value.
    # _teff = teffs[ii]

    _teff = teff
    
    w1 = np.nanmin(med_wvl); w2 = np.nanmax(med_wvl)
    dlam1 = 300*w1/(3*1e5); dlam2 = 300*w2/(3*1e5) 
    bounds=[w1-dlam1, w2+dlam2]
    w, f = msk_tls.read_vald_lines(teff=_teff, 
                                   wave_bounds=bounds,
                                   units='nm') ## VALD line list
    if w is None:
        ## Raise error if we could not find a proper mask
        message = 'Could not find adequate mask for guess_vrad.\n'\
                  + 'Check that you have the correct support data, '\
                  + 'Contact the author, '\
                  + 'or run the code with guess_vrad=False.\n'
        raise Exception(message)

    ## Find the very raw first estimate
    w = np.array(w, dtype=float)
    f = np.array(f, dtype=float)
    med_wvl = np.array(med_wvl, dtype=float)
    med_spectrum = np.array(med_spectrum, dtype=float)
    rvshifts, corrp, div = ccf_2d(w, f, med_wvl, med_spectrum, step=2, span=500, function='cubic')
    rvshifts1, corrp1, div1 = np.copy(rvshifts), np.copy(corrp), np.copy(div)
    # from IPython import embed
    # embed()
    idx = np.where(corrp/div==np.min(corrp/div))
    rv0 = rvshifts[idx][0]



    rvshifts, corrp, div = ccf_2d(w*doppler(-rv0), f, med_wvl, med_spectrum, step=.1, span=50, function='cubic')

    new_rvshifts = np.arange(rvshifts[1], rvshifts[-2], 0.01)
    fun = interp1d(rvshifts, corrp/div, 'cubic')
    new_corrpdiv = fun(new_rvshifts)

    idx = np.where(new_corrpdiv==np.min(new_corrpdiv))
    rv =new_rvshifts[idx][0]

    # from IPython import embed; embed()

    #import matplotlib.pyplot as plt
    #plt.figure()
    #plt.plot(rvshifts+rv0, corrp/div, color='black')
    ## plt.plot(rvshifts1, corrp1/div1, color='red')
    #plt.plot(new_rvshifts+rv0, new_corrpdiv, '--',  color='black')
    ## plt.plot(rvshifts_c, corrp_c/div_c, '--',  color='red')
    ## plt.plot(new_rvshifts1, new_corrpdiv1, '--', color='red')
    #plt.show()

    if return_ccf:
        return rv+rv0, rvshifts1, corrp1/div1, rvshifts, corrp/div
    else:
        return rv+rv0


'''Robust radial-velocity guess for ASAP.

Drop-in replacement for asap/guess_vrad.py: ``guess_vrad_5`` keeps the same
signature, return values and sign convention as the original, i.e. it returns
the velocity ``v`` such that the template evaluated at ``line_wvl * doppler(-v)``
matches the mask (the caller then applies ``med_wvl * doppler(v)``).

Changes with respect to the original implementation:
 1. Mask weights are the (positive) VALD central depths; weak lines are cut.
 2. Telluric bands, chromospheric lines, order edges, spikes and NaNs are
    masked in the spectrum before computing the CCF.
 3. The coarse CCF peak is validated (Gaussian fit, significance, width);
    other VALD masks are tried if it fails; optional fallback value.
 4. Optional RV prior restricts the coarse search window.
 5. Orders are weighted by S/N x line content.
 6. All available VALD masks are tried; the most significant peak wins.
 7. Linear interpolation everywhere (no ringing on spikes).
 8. The final value is the centre of a Gaussian fit to the fine CCF.

The CCF arrays returned with ``return_ccf=True`` have the absorption signal
as a POSITIVE peak (the original returned a minimum).
'''
import warnings
import numpy as np
from scipy.optimize import curve_fit
from scipy.ndimage import percentile_filter
from asap.analysis_tools import doppler
from asap import mask_tools as msk_tls

C_KMS = 299792.458

## ---------------------------------------------------------------- settings
MIN_DEPTH = 0.15          # keep VALD lines with central depth >= MIN_DEPTH
MAX_LINES = 20000         # keep at most the MAX_LINES deepest lines
EDGE_FRAC = 0.03          # fraction of each order dropped at both ends
MIN_LINES_ORDER = 5       # orders with fewer mask lines are ignored
COARSE_SPAN = 250.        # km/s, half-width of the blind coarse search
COARSE_STEP = 1.0         # km/s
FINE_STEP = 0.1           # km/s
MIN_SIGNIFICANCE = 5.     # peak height / CCF noise required
MIN_FWHM = 3.             # km/s, below that the peak is a spike
MAX_FWHM = 200.           # km/s, above that it is not a stellar CCF
MASK_TEFFS = (3500, 4000, 5000)   # VALD masks shipped with ASAP

## Vacuum wavelengths (nm)
TELLURIC_BANDS = [(686.0, 696.0), (716.0, 736.0), (759.0, 772.0),
                  (810.0, 836.0), (893.0, 990.0)]
CHROMO_LINES = {  # wavelength (nm): half-width (km/s)
    393.48: 150., 397.01: 150., 410.29: 150., 434.17: 150., 486.27: 150.,
    656.46: 200., 587.73: 80., 589.16: 80., 589.76: 80.,
    850.04: 100., 854.44: 100., 866.45: 100.}


def _gauss(v, a, v0, s, b):
    return a * np.exp(-0.5 * ((v - v0) / s) ** 2) + b


def _split_orders(wvl, flux):
    '''Return a list of (wvl, flux) segments with strictly increasing wvl.'''
    wvl = np.asarray(wvl, float); flux = np.asarray(flux, float)
    if wvl.ndim == 1:                     # 1D (e.g. merged orders): split at
        cut = np.where(np.diff(wvl) <= 0)[0] + 1   # every wavelength reversal
        wvl, flux = np.split(wvl, cut), np.split(flux, cut)
    out = []
    for w, f in zip(wvl, flux):
        ok = np.isfinite(w)
        w, f = w[ok], f[ok]
        if len(w) < 50 or np.any(np.diff(w) <= 0):
            continue
        out.append((w, f))
    return out


def _prepare_order(w, f):
    '''Return absorption signal y = 1 - f/continuum, with bad parts set to 0,
    and an S/N estimate. Returns None if the order is unusable.'''
    n = len(w)
    good = np.isfinite(f)
    if good.sum() < 0.5 * n:
        return None
    ff = np.interp(np.arange(n), np.where(good)[0], f[good])
    cont = percentile_filter(ff, 95, size=max(51, n // 5), mode='nearest')
    if np.any(cont <= 0):
        return None
    y = 1.0 - ff / cont
    bad = ~good
    e = int(EDGE_FRAC * n)
    bad[:e] = True; bad[n - e:] = True
    for lo, hi in TELLURIC_BANDS:
        bad |= (w > lo) & (w < hi)
    for lc, hw in CHROMO_LINES.items():
        bad |= np.abs(w / lc - 1.0) * C_KMS < hw
    bad |= (y < -0.2) | (y > 1.05)        # emission, cosmics, negative flux
    y[bad] = 0.0
    if np.all(bad):
        return None
    d = np.diff(ff[~bad])
    noise = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2) if len(d) > 10 else np.nan
    snr = np.median(cont[~bad]) / noise if noise and np.isfinite(noise) and noise > 0 else 1.0
    return y, snr


def _ccf(orders, lw, ld, vels):
    '''S/N- and depth-weighted CCF over all orders (absorption -> positive).'''
    num = np.zeros(len(vels)); wsum = 0.
    for (w, y, snr) in orders:
        vmax = np.max(np.abs(vels)) + 5.
        sel = (lw * doppler(vmax) > w[0]) & (lw * doppler(-vmax) < w[-1])
        if sel.sum() < MIN_LINES_ORDER:
            continue
        lwo, ldo = lw[sel], ld[sel]
        dsum = ldo.sum()
        prof = np.array([np.sum(ldo * np.interp(lwo * doppler(-v), w, y))
                         for v in vels]) / dsum
        wo = snr ** 2 * dsum
        num += wo * prof; wsum += wo
    return num / wsum if wsum > 0 else None


def _fit_peak(vels, ccf):
    '''Gaussian fit around the highest CCF point. Returns
    (v0, sigma, amplitude, significance) or None.'''
    i = int(np.argmax(ccf))
    far = np.abs(vels - vels[i]) > 0.25 * (vels[-1] - vels[0])
    if far.sum() < 10:
        far = np.ones(len(vels), bool); far[max(0, i - 5):i + 6] = False
    base = np.median(ccf[far])
    noise = 1.4826 * np.median(np.abs(ccf[far] - base))
    amp = ccf[i] - base
    above = np.where(ccf - base > 0.5 * amp)[0]          # crude FWHM guess
    left = above[above <= i]; right = above[above >= i]
    lo = left[0] if len(left) else i; hi = right[-1] if len(right) else i
    s0 = max((vels[hi] - vels[lo]) / 2.355, np.diff(vels).mean())
    win = np.abs(vels - vels[i]) < max(4 * s0, 15.)
    try:
        p, _ = curve_fit(_gauss, vels[win], ccf[win],
                         p0=[amp, vels[i], s0, base], maxfev=5000)
    except Exception:
        return None
    a, v0, s, b = p
    s = abs(s)
    if not (vels[0] < v0 < vels[-1]):
        return None
    sig = a / noise if noise > 0 else np.inf
    return v0, s, a, sig


def _valid(fit):
    if fit is None:
        return False
    v0, s, a, sig = fit
    fwhm = 2.355 * s
    return (a > 0) and (sig >= MIN_SIGNIFICANCE) and (MIN_FWHM <= fwhm <= MAX_FWHM)


def guess_vrad_5(med_wvl, med_spectrum, teff=None, return_ccf=False,
                 rv_prior=None, prior_halfwidth=50., fallback_rv=None,
                 verbose=True):
    '''Estimate the radial-velocity shift of a template spectrum.

    Inputs (same as the original):
    - med_wvl      : wavelengths in nm (vacuum), 2D (orders x pixels) or 1D
    - med_spectrum : normalized flux, same shape as med_wvl
    - teff         : Teff used to pick the VALD mask first (None: try all)
    - return_ccf   : also return the coarse and fine CCFs
    Optional:
    - rv_prior     : expected value, in the convention of the returned value
                     (i.e. minus the stellar RV); restricts the coarse search
                     to rv_prior +/- prior_halfwidth km/s
    - fallback_rv  : returned (with a warning) if no significant peak is found
    Returns rv, or (rv, rvs_coarse, ccf_coarse, rvs_fine_relative, ccf_fine).
    '''
    segs = _split_orders(med_wvl, med_spectrum)
    orders = []
    for w, f in segs:
        r = _prepare_order(w, f)
        if r is not None:
            orders.append((w, r[0], r[1]))
    if len(orders) == 0:
        raise Exception('guess_vrad: no usable order in the spectrum.')
    wmin = min(o[0][0] for o in orders); wmax = max(o[0][-1] for o in orders)
    bounds = [wmin * (1 - 300 / C_KMS), wmax * (1 + 300 / C_KMS)]

    if rv_prior is None:
        vels = np.arange(-COARSE_SPAN, COARSE_SPAN + COARSE_STEP / 2, COARSE_STEP)
    else:
        vels = np.arange(rv_prior - prior_halfwidth,
                         rv_prior + prior_halfwidth + COARSE_STEP / 2, COARSE_STEP)

    ## All masks are tried (closest to teff first); the one with the most
    ## significant valid peak is kept
    cand = list(MASK_TEFFS) if teff is None else \
        sorted(MASK_TEFFS, key=lambda t: abs(t - float(teff)))
    best = None
    for t in cand:
        lw, ld = msk_tls.read_vald_lines(teff=t, wave_bounds=bounds, units='nm')
        if lw is None:
            continue
        lw = np.asarray(lw, float); ld = np.asarray(ld, float)
        keep = ld >= MIN_DEPTH
        lw, ld = lw[keep], ld[keep]
        if len(lw) > MAX_LINES:
            idx = np.argsort(ld)[::-1][:MAX_LINES]
            lw, ld = lw[idx], ld[idx]
        if len(lw) == 0:
            continue
        ccf = _ccf(orders, lw, ld, vels)
        if ccf is None:
            continue
        fit = _fit_peak(vels, ccf)
        if verbose and fit is not None:
            print(f'guess_vrad: mask {t} K -> v={fit[0]:.2f} km/s, '
                  f'FWHM={2.355*fit[1]:.1f} km/s, S/N={fit[3]:.1f}')
        ## Keep the mask giving the most significant valid peak
        better = best is None or (
            (_valid(fit), fit[3] if fit is not None else -np.inf) >
            (_valid(best[1]), best[1][3] if best[1] is not None else -np.inf))
        if better:
            best = (t, fit, ccf, lw, ld)

    if best is None:
        raise Exception('guess_vrad: could not find an adequate VALD mask.')
    t, fit, ccf_coarse, lw, ld = best

    if not _valid(fit):
        msg = 'guess_vrad: no significant CCF peak found'
        if fallback_rv is not None:
            warnings.warn(msg + f'; using fallback_rv={fallback_rv}.')
            rv = float(fallback_rv)
            if return_ccf:
                return rv, vels, ccf_coarse, np.array([0.]), np.array([np.nan])
            return rv
        warnings.warn(msg + '; returning the best (unreliable) estimate.')
        if fit is None:
            v0 = vels[int(np.argmax(ccf_coarse))]; s = 5.
        else:
            v0, s = fit[0], fit[1]
    else:
        v0, s = fit[0], fit[1]

    ## Fine pass around the coarse peak
    hw = max(3 * s, 10.)
    rel = np.arange(-hw, hw + FINE_STEP / 2, FINE_STEP)
    ccf_fine = _ccf(orders, lw, ld, v0 + rel)
    ffit = _fit_peak(v0 + rel, ccf_fine) if ccf_fine is not None else None
    rv = ffit[0] if (ffit is not None and abs(ffit[0] - v0) < hw) else v0
    if verbose:
        print(f'guess_vrad: adopted {rv:.3f} km/s (mask {t} K)')

    if return_ccf:
        return rv, vels, ccf_coarse, rel, ccf_fine
    return rv


## Keep the name used elsewhere
guess_vrad = guess_vrad_5