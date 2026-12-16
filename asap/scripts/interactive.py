"""Interactive view of an ASAP fit (entry point: asap.interactive).

Usage:  asap.interactive [OUTPUT_DIR] [--grid PATH] [--data PATH]
                         [--vald FILE | --no-vald] [--vald-depth D]

OUTPUT_DIR is the output folder of one run (output_<star>/, default: the current
folder). The script rebuilds the model with the tools of ASAP
(SpectralAnalysis.gen_spec) and lets you change its parameters by hand. It writes
nothing.

Inputs
  OUTPUT_DIR/config_copy.ini   settings of the run (grid, broadening, ...).
  OUTPUT_DIR/results.txt       starting parameters (Teff, log g, [M/H], [a/Fe],
                               vb, v sin i, zeta_RT, RV, guessed RV, magnetic
                               components and filling factors, veiling), the
                               observation file and the line list of the run.
  OUTPUT_DIR/fit-data.fits     optional: the saved best fit, drawn dashed.
Relative paths in these files are taken relative to the folder containing
OUTPUT_DIR (the folder the run was started from).

Run done on another machine (e.g. a cluster): --grid gives the grid folder and
--data the folder of the observation files (the file name of results.txt is
looked for in it). config_copy.ini is read from a copy in a temporary folder,
deleted at once, with these two paths; a normFactorFile that does not exist here
is replaced by ASAP's default, so that ASAP does not try to create it.

The observation is shifted by the guessed RV of results.txt (no new RV guess), so
the spectrum and the model are those of the run.

Figure 1 (one region at a time)
  top     data (all pixels grey, fitted pixels black), model (red), saved best
          fit (blue dashed), VALD lines (ticks with labels)
  bottom  residuals data - model (all pixels grey, fitted pixels black)
  left    Teff, log g, [M/H], [a/Fe], v sin i, zeta_RT, RV: type a value and press
          Enter, or use - / +; veiling per band; second temperature and its
          filling factor (the second temperature is used only once you move
          its slider)
  right   one slider per magnetic component; the 0 kG factor is 1 - sum of the
          others (shown in red if the sum exceeds 1); <B> = sum f_i B_i
  buttons Reset (all values back to results.txt), ReLim, << >> (also the left /
          right arrow keys)
Figure 2 (whole spectrum): data, fitted pixels and model for all regions (current
  region shaded), and reduced chi2 per region (grey: start; blue: current).

chi2_r = sum(((data - model) / error)**2) / N over the fitted pixels, with the
errors of the observation (not rescaled); the value divided by the norm_factor
of results.txt (errors rescaled as in the run) is also shown.
"""
import argparse
import os

import numpy as np

# ------------------------------------------------------------------ settings
STEPS = {"teff": 5., "logg": 0.05, "mh": 0.05, "alpha": 0.05,
         "vsini": 0.05, "vmac": 0.05, "rv": 0.05}     # - / + steps
VEIL_RANGE = (-4., 5.)        # veiling slider range
VALD_DEPTH = 0.1              # default minimum depth of the VALD lines shown
VALD_NLABELS = 30             # at most this many labels per region (deepest first)
REQUIRED_KEYS = ["star", "input_filename", "input_lineListFile", "teff", "logg", "mh",
                 "afe", "vb", "vsini", "vmac", "rv", "guess_rv", "mag_components",
                 "mag_ff", "veiling_bands", "veiling", "norm_factor"]
# ---------------------------------------------------------------------------


def parse_args():
    ap = argparse.ArgumentParser(description="Interactive view of an ASAP fit.")
    ap.add_argument("outdir", nargs="?", default=".", help="output folder of the run")
    ap.add_argument("--grid", help="path to the grid (overrides config_copy.ini)")
    ap.add_argument("--data", help="folder of the observation files "
                    "(overrides the folder of results.txt)")
    ap.add_argument("--vald", help="VALD file for line identification "
                    "(default: the asap/support_data file closest in Teff)")
    ap.add_argument("--no-vald", action="store_true", help="no line identification")
    ap.add_argument("--vald-depth", type=float, default=VALD_DEPTH,
                    help="minimum depth of the VALD lines shown")
    return ap.parse_args()


def resolve(path, base):
    """Absolute path; a relative path is taken relative to `base`."""
    path = os.path.expanduser(path)
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(base, path))


def local_config(config, base, grid, data, tmpdir):
    """Copy of `config` in `tmpdir`, with pathToGrid and pathToData replaced by
    `grid` and `data` when given, and a missing normFactorFile set to none."""
    from configparser import RawConfigParser
    cp = RawConfigParser()
    cp.optionxform = str                       # keep the case of the keys
    cp.read(config)
    if cp.has_section("PATHS"):
        for key, val in cp.items("PATHS"):
            k = key.lower()
            if k == "pathtogrid" and grid is not None:
                cp.set("PATHS", key, grid)
            elif k == "pathtodata" and data is not None:
                cp.set("PATHS", key, data)
            elif k == "normfactorfile":
                v = val.strip()
                if v and "none" not in v.lower() and not os.path.isfile(resolve(v, base)):
                    print(f"normFactorFile {v} not found here: using ASAP's default")
                    cp.set("PATHS", key, "none")
    out = os.path.join(tmpdir, "config_copy.ini")
    with open(out, "w") as f:
        cp.write(f)
    return out


def load_run(outdir, grid=None, data=None):
    """SpectralAnalysis object set up as in the run, the results.txt dictionary
    and the saved best fit (dict or None)."""
    from asap.SpectralAnalysis import SpectralAnalysis
    from asap.reader import read_res_v2

    outdir = os.path.abspath(outdir)
    rundir = os.path.dirname(outdir)
    for f in ("config_copy.ini", "results.txt"):
        if not os.path.isfile(os.path.join(outdir, f)):
            raise SystemExit(f"{f} not found in {outdir}")
    res = read_res_v2(os.path.join(outdir, "results.txt"))
    missing = [k for k in REQUIRED_KEYS if k not in res]
    if missing:
        raise SystemExit("results.txt lacks: " + ", ".join(missing))

    # relative paths of the config are relative to the folder of the run
    import tempfile
    grid = None if grid is None else os.path.abspath(os.path.expanduser(grid))
    data = None if data is None else os.path.abspath(os.path.expanduser(data))
    os.chdir(rundir)
    SA = SpectralAnalysis()
    with tempfile.TemporaryDirectory() as tmp:
        cfg = local_config(os.path.join(outdir, "config_copy.ini"), rundir, grid, data, tmp)
        SA.read_config(cfg, interactive=False, safe=False)
    gridpath = grid if grid is not None else resolve(res.get(
        "input_pathToGrid", getattr(SA, "pathtogrid", "")), rundir)
    if not os.path.isdir(gridpath):
        raise SystemExit(f"Grid not found: {gridpath}  (use --grid PATH)")
    SA.set_pathtogrid(gridpath if gridpath.endswith("/") else gridpath + "/")
    linelist = resolve(res["input_lineListFile"], rundir)
    if data is not None:
        obsfile = os.path.join(data, os.path.basename(res["input_filename"]))
    else:
        obsfile = resolve(res["input_filename"], rundir)
    for f in (linelist, obsfile):
        if not os.path.isfile(f):
            raise SystemExit(f"File not found: {f}"
                             + ("  (use --data PATH)" if f == obsfile else ""))
    SA.set_linelist(linelist)
    SA.set_star(res["star"])

    # observation in the frame of the run: guessed RV of results.txt, no new guess
    SA.set_guessRV(False)
    SA.set_guessed_rv(res["guess_rv"])
    med_wvl, med_spectrum, med_err, berv = SA.load_obs(obsfile)
    _, _, _, _, regions = SA.create_regions(linelist, med_wvl, med_spectrum, med_err, berv)
    SA.load_grid(SA.pathtogrid, regions)

    fit_data = None
    fd = os.path.join(outdir, "fit-data.fits")
    if os.path.isfile(fd):
        from astropy.io import fits
        with fits.open(fd) as h:
            fit_data = {"wvl": np.array(h["WVL"].data, float),
                        "fit": np.array(h["FIT"].data, float)}
    return SA, res, fit_data


def results_state(res):
    """Starting values of the adjustable parameters, from results.txt."""
    return {"teff": res["teff"], "logg": res["logg"], "mh": res["mh"],
            "alpha": res["afe"], "vb": res["vb"], "vsini": res["vsini"],
            "vmac": res["vmac"], "rv": res["rv"],
            "bs": np.asarray(res["mag_components"], float),
            "coeffs": np.asarray(res["mag_ff"], float),
            "veilingBands": res["veiling_bands"],
            "veilingFac": np.asarray(res["veiling"], float)}


def apply_state(SA, st):
    SA.set_teff(st["teff"]); SA.set_logg(st["logg"])
    SA.set_mh(st["mh"]); SA.set_alpha(st["alpha"])
    SA.set_vb(st["vb"]); SA.set_vsini(st["vsini"])
    SA.set_vmac(st["vmac"]); SA.set_rv(st["rv"])
    if len(SA.bs) != len(st["bs"]) or not np.allclose(SA.bs, st["bs"]):
        raise SystemExit("Magnetic components of results.txt (%s) differ from those of the "
                         "run setup (%s)." % (st["bs"], SA.bs))
    SA.coeffs = np.array(st["coeffs"])         # as saved, incl. the 0 kG component
    SA.set_veilingBands(st["veilingBands"])
    SA.set_veilingFac(np.array(st["veilingFac"]))
    SA.set_fitBands(SA.fitBands)               # recompute veilingFacToFit


def load_vald(path, wmin_a, wmax_a, teff):
    """VALD lines in [wmin_a, wmax_a] (Angstrom, vacuum): wavelengths, depths,
    species, or None. The file is `path`, or the asap/support_data file closest
    in Teff."""
    from asap.line_list_editor import read_vald_file, vald_files
    if path is None:
        files = vald_files()
        if not files:
            print("No VALD file found in asap/support_data: no line identification.")
            return None
        path = files[min(files, key=lambda t: abs(t - teff))]
    print(f"VALD lines from {path}")
    w, dep, sp = read_vald_file(path, wmin_a / 10. - 1., wmax_a / 10. + 1.)
    return w * 10., dep, sp


class Viewer:
    def __init__(self, SA, res, fit_data, vald, vald_depth):
        import matplotlib.pyplot as plt
        from asap import analysis_tools as tls
        self.plt, self.tls = plt, tls
        self.SA, self.res, self.fit_data = SA, res, fit_data
        self.vald, self.vald_depth = vald, vald_depth
        self.normfac = float(res["norm_factor"])
        self.state0 = results_state(res)
        apply_state(SA, self.state0)
        if SA.bs[0] != 0:
            raise SystemExit("The first magnetic component is not 0 kG: not supported.")
        self.T2_0 = SA._T2
        self.fill0 = np.array(SA.fillTeffs, float)
        self.region = 0
        self.nreg = len(SA.obs_wvl)
        self.vald_artists = []
        idx = SA.IDXTOFIT
        self.fitted = np.zeros(np.shape(SA.obs_flux), bool)
        self.fitted[idx] = True
        self.model = self.gen()
        self.chi2_0 = self.chi2_regions(self.model)
        self.build()
        self.replot(rescale=True)

    # ------------------------------------------------------------ model
    def gen(self):
        SA = self.SA
        return np.asarray(SA.gen_spec(SA.obs_wvl, SA.obs_flux, SA.obs_err, SA.nan_mask,
                                      SA.nwvls, SA.grid_n, SA.coeffs, SA._T, SA._L, SA._M,
                                      SA._A, SA.teffs, SA.loggs, SA.mhs, SA.alphas, SA.vb,
                                      SA.rv, SA.vsini, SA.vmac, SA.veilingFacToFit,
                                      SA._T2, SA.fillTeffs), float)

    def chi2_terms(self, model):
        SA = self.SA
        z = ((np.asarray(SA.obs_flux, float) - model) / np.asarray(SA.obs_err, float)) ** 2
        return np.where(self.fitted & np.isfinite(z), z, np.nan)

    def chi2_regions(self, model):
        z = self.chi2_terms(model)
        n = np.sum(np.isfinite(z), axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.nansum(z, axis=1) / n

    def chi2_total(self, model):
        z = self.chi2_terms(model)
        return np.nansum(z) / np.sum(np.isfinite(z))

    # ------------------------------------------------------------ figure
    def build(self):
        plt = self.plt
        from matplotlib.widgets import Button, Slider, TextBox
        SA = self.SA

        # figure 2: whole spectrum
        self.fig2, (self.ax21, self.ax22) = plt.subplots(2, 1, figsize=(12.8, 4.8), sharex=True)
        w, d = self.concat(SA.obs_wvl), self.concat(SA.obs_flux)
        self.ax21.plot(w, d, "-", color="0.6", lw=1)
        self.l21_fit, = self.ax21.plot(w, self.concat(np.where(self.fitted, SA.obs_flux, np.nan)),
                                       "-", color="k", lw=1)
        self.l21_mod, = self.ax21.plot(w, self.concat(self.model), "-", color="r", lw=1)
        self.wmid = np.array([np.nanmean(x) for x in SA.obs_wvl])
        self.ax22.plot(self.wmid, self.chi2_0, "o", color="0.6", label="start")
        self.l22, = self.ax22.plot(self.wmid, self.chi2_0, "o", color="C0", label="current")
        self.ax22.set_ylabel(r"$\chi^2_r$ per region")
        self.ax22.set_xlabel("Wavelength (Å)")
        self.ax22.legend(fontsize=8)
        self.span2 = None

        # figure 1: one region
        self.fig, (self.ax, self.ax2) = plt.subplots(2, 1, figsize=(12.8, 6.0), sharex=True,
                                                     gridspec_kw={"height_ratios": [3, 1]})
        self.fig.subplots_adjust(left=0.24, right=0.80, bottom=0.08, top=0.88, hspace=0.05)
        self.l_all, = self.ax.plot([], [], "-", color="0.6", lw=1.5, label="data")
        self.l_fit, = self.ax.plot([], [], "-", color="k", lw=1.5, label="fitted pixels")
        self.l_mod, = self.ax.plot([], [], "-", color="r", lw=1.5, label="model")
        self.l_best, = self.ax.plot([], [], "--", color="C0", lw=1.2, label="saved best fit")
        self.r_all, = self.ax2.plot([], [], "-", color="0.6", lw=1)
        self.r_fit, = self.ax2.plot([], [], "-", color="k", lw=1)
        self.ax2.axhline(0, color="r", lw=0.8)
        self.ax.legend(fontsize=8, loc="lower left")
        self.ax2.set_xlabel("Wavelength (Å)")
        self.ax2.set_ylabel("Res.")

        # left: atmospheric and broadening parameters
        self.boxes = {}
        specs = [("teff", r"$T_{\rm eff}$"), ("logg", r"$\log g$"), ("mh", r"[M/H]"),
                 ("alpha", r"[$\alpha$/Fe]"), ("vsini", r"$v\sin i$"),
                 ("vmac", r"$\zeta_{\rm RT}$"), ("rv", "RV")]
        self.buttons = []
        for k, (key, lab) in enumerate(specs):
            y = 0.90 - 0.05 * k
            tb = TextBox(self.fig.add_axes([0.06, y, 0.07, 0.04]), lab, textalignment="center")
            tb.on_submit(lambda text, key=key: self.on_text(key, text))
            bm = Button(self.fig.add_axes([0.13, y, 0.03, 0.04]), "-")
            bp = Button(self.fig.add_axes([0.16, y, 0.03, 0.04]), "+")
            bm.on_clicked(lambda ev, key=key: self.on_step(key, -1))
            bp.on_clicked(lambda ev, key=key: self.on_step(key, +1))
            self.boxes[key] = tb
            self.buttons += [bm, bp]

        # left: veiling, one slider per band
        self.veil_sliders = {}
        y = 0.90 - 0.05 * len(specs) - 0.01
        for i, band in enumerate(SA.veilingBands):
            v = SA.veilingFac[i]
            s = Slider(self.fig.add_axes([0.06, y, 0.10, 0.03]), r"$r_{\rm %s}$" % band,
                       VEIL_RANGE[0], VEIL_RANGE[1], valinit=0. if np.isnan(v) else v)
            s.on_changed(lambda val, i=i: self.on_veil(i, val))
            self.veil_sliders[band] = s
            y -= 0.04

        # left: second temperature
        t0 = SA._T if SA._T2 is None else SA._T2
        self.s_T2 = Slider(self.fig.add_axes([0.06, y, 0.10, 0.03]), r"$T_{\rm eff,2}$",
                           float(np.min(SA.teffs)), float(np.max(SA.teffs)), valinit=t0)
        self.s_T2.on_changed(self.on_T2)
        y -= 0.04
        self.s_fill = Slider(self.fig.add_axes([0.06, y, 0.10, 0.03]), r"$f_{T_2}$",
                             0., 1., valinit=float(SA.fillTeffs[1]))
        self.s_fill.on_changed(self.on_fill)

        # right: magnetic filling factors
        self.ff_sliders = []
        for i in range(1, len(SA.bs)):
            s = Slider(self.fig.add_axes([0.86, 0.90 - 0.04 * (i - 1), 0.08, 0.03]),
                       r"$f_{\rm %g\,kG}$" % SA.bs[i], 0., 1., valinit=float(SA.coeffs[i]))
            s.on_changed(lambda val, i=i: self.on_ff(i, val))
            self.ff_sliders.append(s)
        yb = 0.90 - 0.04 * (len(SA.bs) - 1) - 0.03
        self.txt_sum = self.fig.text(0.83, yb, "", fontsize=10, va="top")
        self.txt_B = self.fig.text(0.83, yb - 0.05, "", fontsize=10, va="top")
        self.txt_chi = self.fig.text(0.83, yb - 0.12, "", fontsize=9, va="top")

        # navigation
        for (x, lab, fn) in [(0.06, "Reset", self.on_reset), (0.13, "ReLim", self.on_relim)]:
            b = Button(self.fig.add_axes([x, 0.02, 0.065, 0.04]), lab)
            b.on_clicked(fn)
            self.buttons.append(b)
        for (x, lab, step) in [(0.86, "<<", -1), (0.92, ">>", +1)]:
            b = Button(self.fig.add_axes([x, 0.02, 0.05, 0.04]), lab)
            b.on_clicked(lambda ev, step=step: self.goto(self.region + step))
            self.buttons.append(b)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    @staticmethod
    def concat(arr):
        """Regions joined with a NaN in between (no line drawn across regions)."""
        out = []
        for a in arr:
            out.append(np.asarray(a, float))
            out.append([np.nan])
        return np.concatenate(out)

    # ------------------------------------------------------------ callbacks
    def set_param(self, key, val):
        SA = self.SA
        {"teff": SA.set_teff, "logg": SA.set_logg, "mh": SA.set_mh, "alpha": SA.set_alpha,
         "vsini": SA.set_vsini, "vmac": SA.set_vmac, "rv": SA.set_rv}[key](val)

    def get_param(self, key):
        SA = self.SA
        return {"teff": SA._T, "logg": SA._L, "mh": SA._M, "alpha": SA._A,
                "vsini": SA.vsini, "vmac": SA.vmac, "rv": SA.rv}[key]

    def on_text(self, key, text):
        try:
            val = float(text)
        except ValueError:
            print(f"Not a number: {text!r}")
            self.replot()
            return
        self.set_param(key, val)
        self.replot()

    def on_step(self, key, sign):
        self.set_param(key, self.get_param(key) + sign * STEPS[key])
        self.replot()

    def on_veil(self, i, val):
        SA = self.SA
        SA.veilingFac = np.array(SA.veilingFac, float)
        SA.veilingFac[i] = val
        SA.set_fitBands(SA.fitBands)
        self.replot()

    def on_T2(self, val):
        self.SA.set_teff2(float(val))
        self.replot()

    def on_fill(self, val):
        self.SA.update_fillTeffs(np.array([1. - val, val]))
        self.replot()

    def on_ff(self, i, val):
        SA = self.SA
        SA.coeffs = np.array(SA.coeffs, float)
        SA.coeffs[i] = val
        SA.coeffs[0] = max(0., 1. - np.sum(SA.coeffs[1:]))
        self.replot()

    def on_reset(self, event=None):
        SA = self.SA
        apply_state(SA, self.state0)
        SA.set_teff2(self.T2_0)
        SA.update_fillTeffs(np.array(self.fill0))
        for i, s in enumerate(self.ff_sliders):
            self.silent(s, SA.coeffs[i + 1])
        for i, band in enumerate(SA.veilingBands):
            v = SA.veilingFac[i]
            self.silent(self.veil_sliders[band], 0. if np.isnan(v) else v)
        self.silent(self.s_T2, SA._T if SA._T2 is None else SA._T2)
        self.silent(self.s_fill, SA.fillTeffs[1])
        self.replot(rescale=True)

    def on_relim(self, event=None):
        self.replot(rescale=True)

    def on_key(self, event):
        if event.key == "right":
            self.goto(self.region + 1)
        elif event.key == "left":
            self.goto(self.region - 1)

    def goto(self, r):
        r = int(np.clip(r, 0, self.nreg - 1))
        if r != self.region:
            self.region = r
            self.replot(rescale=True)

    @staticmethod
    def silent(widget, val):
        """Set a widget value without triggering its callbacks."""
        widget.eventson = False
        widget.set_val(val)
        widget.eventson = True

    # ------------------------------------------------------------ drawing
    def replot(self, rescale=False):
        SA, r = self.SA, self.region
        self.model = self.gen()
        w = np.asarray(SA.obs_wvl[r], float)
        d = np.asarray(SA.obs_flux[r], float)
        m = self.model[r]
        f = self.fitted[r]
        self.l_all.set_data(w, d)
        self.l_fit.set_data(w, np.where(f, d, np.nan))
        self.l_mod.set_data(w, m)
        self.r_all.set_data(w, d - m)
        self.r_fit.set_data(w, np.where(f, d - m, np.nan))
        self.l_best.set_data(*self.best_fit(w[0], w[-1]))

        c2r = self.chi2_regions(self.model)
        c2 = self.chi2_total(self.model)
        self.ax.set_title(r"Region %d/%d  (%.2f-%.2f Å)   $\chi^2_r$ = %.3f"
                          r"   [$\chi^2_r$/norm_factor = %.3f]"
                          % (r + 1, self.nreg, w[0], w[-1], c2r[r], c2r[r] / self.normfac),
                          fontsize=10, pad=38)
        if rescale:
            self.ax.set_xlim(w[0], w[-1])
            ok = np.isfinite(d) | np.isfinite(m)
            lo = np.nanmin(np.concatenate([d[ok], m[ok]]))
            hi = np.nanmax(np.concatenate([d[ok], m[ok]]))
            pad = 0.05 * (hi - lo) if hi > lo else 0.05
            self.ax.set_ylim(lo - pad, hi + 3 * pad)
            res = (d - m)[np.isfinite(d - m)]
            a = np.max(np.abs(res)) if res.size else 0.04
            self.ax2.set_ylim(-1.1 * a, 1.1 * a)
        self.draw_vald(w[0], w[-1])

        # values
        for key, tb in self.boxes.items():
            self.silent(tb, "%.2f" % self.get_param(key))
        smag = float(np.sum(SA.coeffs[1:]))
        self.txt_sum.set_text(r"$\sum f_{B>0}$ = %.3f" % smag)
        self.txt_sum.set_color("red" if smag > 1. else "black")
        self.txt_B.set_text(r"$\langle B\rangle$ = %.2f kG" % float(np.sum(SA.coeffs * SA.bs)))
        self.txt_chi.set_text("all regions:\n" + r"$\chi^2_r$ = %.3f" % c2
                              + "\n" + r"$\chi^2_r$/norm_factor = %.3f" % (c2 / self.normfac))

        # figure 2
        self.l21_mod.set_ydata(self.concat(self.model))
        self.l22.set_ydata(c2r)
        if self.span2 is not None:
            self.span2.remove()
        self.span2 = self.ax21.axvspan(w[0], w[-1], color="C1", alpha=0.2)
        self.ax22.relim()
        self.ax22.autoscale_view()
        self.fig.canvas.draw_idle()
        self.fig2.canvas.draw_idle()

    def best_fit(self, wlo, whi):
        """Saved best fit (fit-data.fits) over [wlo, whi]."""
        if self.fit_data is None:
            return [], []
        xs, ys = [], []
        for wf, ff in zip(self.fit_data["wvl"], self.fit_data["fit"]):
            sel = (wf >= wlo) & (wf <= whi)
            if sel.any():
                xs += [wf[sel], [np.nan]]
                ys += [ff[sel], [np.nan]]
        if not xs:
            return [], []
        return np.concatenate(xs), np.concatenate(ys)

    def draw_vald(self, wlo, whi):
        for a in self.vald_artists:
            a.remove()
        self.vald_artists = []
        if self.vald is None:
            return
        w, dep, sp = self.vald
        w = w * self.tls.doppler(self.SA.rv)            # shifted by the current RV
        sel = (w >= wlo) & (w <= whi) & (dep >= self.vald_depth)
        if not sel.any():
            return
        tr = self.ax.get_xaxis_transform()
        for x in w[sel]:
            self.vald_artists.append(self.ax.axvline(x, ymin=0.92, ymax=1.0, color="C2", lw=0.8))
        order = np.argsort(dep[sel])[::-1][:VALD_NLABELS]
        for x, s in zip(w[sel][order], sp[sel][order]):
            self.vald_artists.append(self.ax.text(x, 1.0, s, transform=tr, rotation=90,
                                                  fontsize=7, ha="center", va="bottom",
                                                  color="C2", clip_on=False))


def main():
    args = parse_args()
    SA, res, fit_data = load_run(args.outdir, args.grid, args.data)
    vald = None
    if not args.no_vald:
        wv = np.concatenate([np.asarray(x, float) for x in SA.obs_wvl])
        vald = load_vald(args.vald, np.nanmin(wv), np.nanmax(wv), res["teff"])
    Viewer(SA, res, fit_data, vald, args.vald_depth)
    import matplotlib.pyplot as plt
    plt.show()


if __name__ == "__main__":
    main()