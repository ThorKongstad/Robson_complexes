"""Generic free-energy diagram plotting (computational hydrogen electrode)."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, TypedDict, Union

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.textpath import TextPath

# --- types -------------------------------------------------------------------------
FloatSeq = Union[Sequence[float], np.ndarray]
ColorType = Union[str, Tuple[float, float, float], Tuple[float, float, float, float]]
# One state: a float, or several floats (branches drawn side by side at that step).
EnergyLike = Union[float, Sequence[float]]
Potential = Union[float, Literal["limiting"]]
UncertaintyMode = Optional[Literal["bar", "area", "both", "auto"]]
LimRule = Literal["min", "min_abs"]
ErrDigits = Union[int, Literal["auto"]]
LegendLoc = Union[str, Tuple[float, float]]   # e.g. "upper right" or (x, y) in axes coords


class _PathwayRequired(TypedDict):
    energies: Sequence[EnergyLike]            # G at U = 0 (eV), one entry per state


class Pathway(_PathwayRequired, total=False):
    label: str
    color: ColorType
    colors: Sequence[ColorType]               # one per entry of `potentials`
    n_electrons: Sequence[float]              # cumulative electrons per state
    lim_pot: float                            # fixed limiting potential (V)
    errors: Sequence[EnergyLike]              # sd at U = 0 (eV), same shape as energies
    errors_lim: Sequence[EnergyLike]          # sd at U = U_lim (eV), same shape
    lim_pot_err: float                        # sd of U_lim (V)


class _ExtraLevelRequired(TypedDict):
    x: float
    energy: float


class ExtraLevel(_ExtraLevelRequired, total=False):
    label: str
    color: ColorType
    width: float
    error: float


class LimPotInfo(TypedDict):
    U_lim: float
    U_lim_sd: Optional[float]

TOL = ['#1965B0', '#7BAFDE', '#90C987', '#F1932D', '#DC050C']


def _lighten(c: ColorType, f: float) -> Tuple[float, float, float]:
    r = np.array(to_rgb(c))
    return tuple(r + (1 - r) * f)


def _levels(entry: EnergyLike) -> List[float]:
    """Each step is a float or a list of floats (branches drawn side by side)."""
    return [float(e) for e in np.atleast_1d(entry)]


def format_with_error(val: float, err: Optional[float],
                      err_digits: ErrDigits = "auto") -> Tuple[str, Optional[str]]:
    """Round err to 1 significant figure (2 if its leading digit is 1, the usual
    convention) and val to the same decimal place. err_digits=int forces n sig. figs.
    Returns (val_str, err_str)."""
    if not err or err <= 0 or not np.isfinite(err):
        return f"{val:.3f}", None
    for _ in range(2):  # second pass handles carries such as 0.096 -> 0.10
        e = int(np.floor(np.log10(err)))
        lead = int(err / 10 ** e)
        n = err_digits if err_digits != "auto" else (2 if lead == 1 else 1)
        dec = max(0, n - 1 - e)
        err = np.floor(err * 10 ** dec + 0.5 + 1e-9) / 10 ** dec  # round half up
    return f"{val:.{dec}f}", f"{err:.{dec}f}"


def _lim_from_drops(first: np.ndarray, rule: LimRule) -> np.ndarray:
    """first: (..., n_states) energies of the main level of every step."""
    d = first[..., :-1] - first[..., 1:]
    if rule == "min":
        return d.min(-1)
    if rule == "min_abs":   # smallest |drop|, as in the Excel MC scripts
        return np.take_along_axis(d, np.abs(d).argmin(-1)[..., None], -1)[..., 0]
    raise ValueError('lim_rule must be "min" or "min_abs"')


def limiting_potential(energies: Sequence[EnergyLike], rule: LimRule = "min") -> float:
    """U at which every step is downhill. Branched steps: first level is used."""
    first = np.array([_levels(e)[0] for e in energies])
    return float(_lim_from_drops(first, rule))


def propagate_lim_errors(
    energies: Sequence[EnergyLike],
    errors: Sequence[EnergyLike],
    n_electrons: Optional[FloatSeq] = None,
    rule: LimRule = "min",
    lim_pot: Optional[float] = None,
    n_mc: int = 20000,
    seed: int = 0,
) -> Tuple[float, List[np.ndarray]]:
    """Monte-Carlo propagation of U=0 energy errors to (i) the limiting potential
    and (ii) every level shifted to U = U_lim, keeping the sample-wise correlation
    between U_lim and the levels (same approach as the Excel STATE_SD / LIM_POT_SD
    scripts; with rule="min_abs" and no branches it reproduces them exactly).

    Returns (sd_U_lim, list of arrays of sd per level, same nesting as `energies`).
    If `lim_pot` is given the potential is treated as fixed (sd_U_lim = 0).
    """
    steps = [_levels(e) for e in energies]
    N = len(steps)
    errs = [np.broadcast_to(_levels(e), len(s)) for e, s in zip(errors, steps)]
    ne = np.asarray(range(N) if n_electrons is None else n_electrons, float)

    g = np.concatenate(steps)
    sd = np.concatenate([np.asarray(e, float) for e in errs])
    step_of = np.concatenate([[i] * len(s) for i, s in enumerate(steps)])
    first_idx = np.cumsum([0] + [len(s) for s in steps[:-1]])

    rng = np.random.default_rng(seed)
    samples = rng.normal(loc=g, scale=sd, size=(n_mc, len(g)))
    if lim_pot is None:
        u = _lim_from_drops(samples[:, first_idx], rule)
    else:
        u = np.full(n_mc, float(lim_pot))
    shifted = samples - u[:, None] * (ne[-1] - ne[step_of])[None, :]
    sd_lvl = shifted.std(axis=0)
    out, k = [], 0
    for s in steps:
        out.append(sd_lvl[k:k + len(s)])
        k += len(s)
    return float(u.std()), out


def free_energy_diagram(
    pathways: Sequence[Pathway],
    potentials: Sequence[Potential] = (0.0, "limiting"),
    n_electrons: Optional[Sequence[float]] = None,
    ax: Optional[Axes] = None,
    xticklabels: Optional[Sequence[str]] = None,
    extra_levels: Optional[Sequence[ExtraLevel]] = None,
    bar_width: float = 0.4,
    branch_gap: float = 0.1,
    lw_bar: float = 1.7,
    lw_outline: float = 2.1,
    lw_end: float = 3.0,
    lw_connector: float = 0.2,
    text_size: float = 5.5,
    label_potentials: bool = True,
    legend: bool = True,
    legend_loc: LegendLoc = "upper right",
    legend_size: float = 6,
    label_size: float = 7,
    tick_size: float = 6,
    uncertainty: UncertaintyMode = "auto",
    err_alpha: float = 0.25,
    err_capsize: float = 1.5,
    err_lw: float = 0.7,
    err_separate: bool = True,
    err_connect: bool = True,
    err_spread: float = 0.08,
    lim_rule: LimRule = "min",
    show_lim_pot_err: bool = True,
    err_digits: ErrDigits = "auto",
    n_mc: int = 20000,
    seed: int = 0,
    return_info: bool = False,
    savepath: Optional[str] = None,
    crop: bool = True,
    pad_inches: float = 0.03,
) -> Union[Axes, Tuple[Axes, Dict[str, LimPotInfo]]]:
    """
    pathways : list of dicts
        label      : str, legend label
        energies   : list, one entry per state at U = 0 (eV). An entry may be a
                     list of floats -> several levels (branches) at that step.
        color      : base color (default: first of `colors`, else Tol palette)
        colors     : optional list, one color per entry of `potentials`
        n_electrons: optional per-pathway override of cumulative electrons
        lim_pot    : optional override of limiting potential (V), treated as fixed
        errors     : sd of the energies at U = 0 (eV), same shape as `energies`.
                     Used as is for every numeric potential (shift is deterministic).
        errors_lim : sd of the levels at U = U_lim (eV), same shape. If given it is
                     used directly for the "limiting" potential. If omitted but
                     `errors` is given, it is obtained by Monte-Carlo propagation
                     (see propagate_lim_errors).
        lim_pot_err: optional sd of U_lim (V). If omitted and `errors` is given it
                     comes from the same Monte-Carlo propagation.
    potentials : sequence of float or "limiting"
    n_electrons: cumulative electrons transferred at each state (default 0..N-1).
                 Energy at U: G_i - (n_tot - n_i) * U (final state is the reference).
    extra_levels : list of dicts {x, energy, label, color, width, error}.
    uncertainty : "bar", "area", "both", None, or "auto" ("bar" if any pathway has
                 errors/errors_lim, else None).
    err_alpha, err_capsize, err_lw : styling of the uncertainty bars / areas.
    err_connect : in "area"/"both" mode, join the uncertainty boxes of consecutive states
                 with shaded bands, so each pathway gets one continuous area.
    err_separate : move error bars sideways when their vertical extents overlap at the
                 same step (bars only; areas are translucent and stay centred).
    err_spread : x distance (step units) between neighbouring separated bars; shrinks
                 automatically so all bars stay inside the level width.
    lim_rule   : "min" (U_lim = smallest drop; matches the original plot script) or
                 "min_abs" (drop with smallest |value|, as in the Excel scripts).
                 Identical whenever all drops at U=0 are positive.
    legend_size, label_size, tick_size : font sizes (pt) for legend, axis labels, tick labels.
    show_lim_pot_err : append "± sd" as a second line of the U_lim label when sd is available.
    err_digits : significant figures of the U_lim uncertainty in the label; "auto" = 1,
                 or 2 if the leading digit is 1. U_lim is rounded to the same decimal.
    savepath, crop, pad_inches : if savepath is given the figure is tight-laid-out and saved;
                 crop=True also trims the saved file to the artists (bbox_inches="tight"),
                 leaving pad_inches of border. NB: the file is then slightly smaller than
                 figsize. If you call savefig yourself, use bbox_inches="tight", pad_inches=0.03.
    return_info: also return {label: {"U_lim", "U_lim_sd"}}.
    """
    if ax is None:
        ax = plt.gca()

    n_states = max(len(p["energies"]) for p in pathways)
    has_err = lambda p: "errors" in p or "errors_lim" in p
    if uncertainty == "auto":
        uncertainty = "bar" if any(has_err(p) for p in pathways) else None
    modes = {"both": {"bar", "area"}, None: set()}.get(uncertainty, {uncertainty})
    if not modes <= {"bar", "area"}:
        raise ValueError('uncertainty must be "bar", "area", "both", None or "auto"')

    bar_items: List[list] = []   # [xl, xr, g, e, colour, x offset]

    def draw_err(xl: float, xr: float, g: float, e: float, c: ColorType,
                 area: bool = True) -> None:
        if not e or not modes:
            return
        if "area" in modes and area:
            ax.fill_between([xl, xr], g - e, g + e, color=c, alpha=err_alpha, lw=0, zorder=1)
        if "bar" in modes:
            bar_items.append([xl, xr, g, e, c, 0.0])   # last entry: x offset, set below

    def resolve_and_draw_bars() -> None:
        """Error bars whose vertical extent overlaps another bar at the same step are
        spread sideways (symmetric about the level centre, ordered by energy)."""
        groups: Dict[Tuple[float, float], List[list]] = {}
        for it in bar_items:
            groups.setdefault((round(it[0], 6), round(it[1], 6)), []).append(it)
        for items in groups.values():
            if not err_separate:
                continue
            items.sort(key=lambda it: it[2])
            cluster: List[list] = []
            hi = -np.inf
            seq: List[Optional[list]] = [*items, None]
            for entry in seq:
                if entry is not None and (not cluster or entry[2] - entry[3] <= hi):
                    cluster.append(entry)
                    hi = max(hi, entry[2] + entry[3])
                    continue
                n = len(cluster)
                if n > 1:
                    width = cluster[0][1] - cluster[0][0]
                    step = min(err_spread, 0.8 * width / (n - 1))
                    for k, c_it in enumerate(cluster):
                        c_it[5] = (k - (n - 1) / 2) * step
                cluster, hi = ([entry], entry[2] + entry[3]) if entry is not None else ([], -np.inf)
        for xl, xr, g, e, c, dx in bar_items:
            ax.errorbar((xl + xr) / 2 + dx, g, yerr=e, fmt="none", ecolor=c, elinewidth=err_lw,
                        capsize=err_capsize, capthick=err_lw, zorder=3)

    def step_bars(i: int, n_branch: int) -> List[Tuple[float, float]]:
        c = float(i)
        if n_branch == 1:
            return [(c - bar_width / 2, c + bar_width / 2)]
        w = (bar_width - branch_gap * (n_branch - 1)) / n_branch
        x0 = c - bar_width / 2
        return [(x0 + b * (w + branch_gap), x0 + b * (w + branch_gap) + w) for b in range(n_branch)]

    handles: list = []
    labels: List[str] = []
    info: Dict[str, LimPotInfo] = {}
    pending_labels, start_obst = [], []
    seen_U = set()   # one label per distinct potential across pathways
    for ip, p in enumerate(pathways):
        steps = [_levels(e) for e in p["energies"]]
        N = len(steps)
        ne = np.asarray(p.get("n_electrons", n_electrons if n_electrons is not None else range(N)), float)
        given = p.get("colors")
        base = p.get("color") or (given[0] if given else TOL[ip % len(TOL)])
        cols = given or [_lighten(base, 0.45 * k) if k else base for k in range(len(potentials))]

        def as_err(x):
            return [np.broadcast_to(_levels(e), len(s)) for e, s in zip(x, steps)]

        zeros = [np.zeros(len(s)) for s in steps]
        errs0 = as_err(p["errors"]) if "errors" in p else zeros
        U_lim = p.get("lim_pot", limiting_potential(p["energies"], lim_rule))
        U_lim_sd = p.get("lim_pot_err")
        errs_lim = as_err(p["errors_lim"]) if "errors_lim" in p else None

        if "errors" in p and ("limiting" in potentials):
            sd_u, mc = propagate_lim_errors(
                p["energies"], p["errors"], ne, lim_rule, p.get("lim_pot"), n_mc, seed)
            if errs_lim is None:
                errs_lim = mc
            if U_lim_sd is None:
                U_lim_sd = sd_u
        if errs_lim is None:
            errs_lim = zeros
        info[p.get("label", f"path {ip}")] = dict(U_lim=U_lim, U_lim_sd=U_lim_sd)

        drawn = set()
        for k, U in enumerate(potentials):
            is_lim = U == "limiting"
            Uval = U_lim if is_lim else float(U)
            errs = errs_lim if is_lim else errs0
            shifted = [[g - (ne[-1] - ne[i]) * Uval for g in s] for i, s in enumerate(steps)]
            col = cols[k]
            bars = [step_bars(i, len(s)) for i, s in enumerate(shifted)]

            # unbranched path: draw the area as ONE polygon (no seams between boxes and bands)
            single = err_connect and "area" in modes and all(len(sh) == 1 for sh in shifted)
            if single:
                lo = [(x, shifted[i][0] - errs[i][0]) for i in range(N) for x in bars[i][0]]
                hi = [(x, shifted[i][0] + errs[i][0]) for i in reversed(range(N))
                      for x in reversed(bars[i][0])]
                ax.fill(*zip(*(lo + hi)), color=col, alpha=err_alpha, lw=0, zorder=1)

            for i in range(N - 1):
                for (_, xr), gi in zip(bars[i], shifted[i]):
                    for (xl, _), gj in zip(bars[i + 1], shifted[i + 1]):
                        ax.plot([xr, xl], [gi, gj], c="k", ls=":", lw=lw_connector, zorder=0)

            for i, s in enumerate(shifted):
                for b, ((xl, xr), g) in enumerate(zip(bars[i], s)):
                    key = (i, round(g, 6), xl)
                    if key in drawn:
                        continue
                    drawn.add(key)
                    is_end = (i == 0 and k == 0) or i == N - 1
                    if is_end:
                        ax.plot([xl, xr], [g, g], c="#191919", lw=lw_end, solid_capstyle="round")
                    else:
                        ax.plot([xl, xr], [g, g], c="#191919", lw=lw_outline, solid_capstyle="round")
                        ax.plot([xl, xr], [g, g], c=col, lw=lw_bar, solid_capstyle="round")
                    draw_err(xl, xr, g, float(errs[i][b]), "#191919" if is_end else col,
                             area=not single)
                    if i == 0:
                        start_obst.append((g, float(errs[i][b])))

            if err_connect and "area" in modes and not single:
                for i in range(N - 1):
                    for (_, xr), gi, ei in zip(bars[i], shifted[i], errs[i]):
                        for (xl, _), gj, ej in zip(bars[i + 1], shifted[i + 1], errs[i + 1]):
                            if ei or ej:
                                ax.fill([xr, xr, xl, xl],
                                        [gi - ei, gi + ei, gj + ej, gj - ej],
                                        color=col, alpha=err_alpha, lw=0, zorder=1)

            if label_potentials and round(Uval, 4) not in seen_U:
                seen_U.add(round(Uval, 4))
                pm = is_lim and show_lim_pot_err and U_lim_sd
                pending_labels.append(dict(
                    y0=shifted[0][0], x0=bars[0][0][0] - 0.03, Uval=Uval,
                    vd=format_with_error(Uval, U_lim_sd, err_digits) if pm else None))

        handles.append((Line2D([0], [0], color="#191919", lw=lw_outline, solid_capstyle="round"),
                        Line2D([0], [0], color=base, lw=lw_bar, solid_capstyle="round")))
        labels.append(p.get("label", f"path {ip}"))

    for e in (extra_levels or []):
        w = e.get("width", bar_width)
        ax.plot([e["x"] - w / 2, e["x"] + w / 2], [e["energy"]] * 2,
                c=e.get("color", "#191919"), lw=lw_end, solid_capstyle="butt")
        draw_err(e["x"] - w / 2, e["x"] + w / 2, e["energy"], e.get("error", 0.0),
                 e.get("color", "#191919"))
        if "label" in e:
            ax.text(e["x"] - w / 2, e["energy"] + 0.1, e["label"], size=text_size)

    resolve_and_draw_bars()

    def place_labels() -> None:
        """Draw the U labels just above the start levels. Labels are moved up only past
        other start levels and earlier labels (error bars may be overlapped), and the
        y-range is extended if needed so every label stays inside the axes."""
        if not pending_labels:
            return
        ax.relim()
        ax.autoscale_view()
        tw = lambda t: TextPath((0, 0), t, size=text_size).get_extents().width
        line_h = text_size * 1.25
        order = sorted(pending_labels, key=lambda l: l["y0"])

        def layout():
            ax.apply_aspect()
            ylo, yhi = ax.get_ylim()
            h_pt = ax.get_window_extent().height * 72.0 / ax.figure.dpi
            ppe = h_pt / (yhi - ylo)                   # points per eV
            P = lambda y: (y - ylo) * ppe
            boxes = [(P(g) - 1.5, P(g) + 1.5) for g, _ in start_obst]
            offs, top = [], -np.inf
            for lab in order:
                h = (2 if lab["vd"] else 1) * line_h
                bottom = P(lab["y0"]) + 2
                moved = True
                while moved:
                    moved = False
                    for lo, hi in boxes:
                        if lo < bottom + h and hi > bottom:
                            bottom, moved = hi + 1, True
                boxes.append((bottom, bottom + h))
                offs.append(bottom - P(lab["y0"]))
                top = max(top, bottom + h)
            return offs, ylo + (top + 3) / ppe, yhi

        for _ in range(3):                             # extend y-range until labels fit
            offs, need, yhi = layout()
            if need <= yhi:
                break
            ax.set_ylim(ax.get_ylim()[0], need)

        kw: Dict[str, Any] = dict(textcoords="offset points", size=text_size, va="bottom", linespacing=1.0)
        for lab, off in zip(order, offs):
            xy = (lab["x0"], lab["y0"])
            if lab["vd"]:
                v, d = lab["vd"]
                # No \phantom (missing in older matplotlib): "U", the symbols (= / ±) and
                # the values are three aligned columns, so = and ± line up.
                w_sym = max(tw("$=$"), tw("$\\pm$"))
                dx_sym = tw("$U$") + 0.45 * text_size
                dx_val = dx_sym + w_sym + 0.45 * text_size
                ax.annotate("$U$\n ", xy, xytext=(0, off), **kw)
                ax.annotate("$=$\n$\\pm$", xy, xytext=(dx_sym + w_sym / 2, off),
                            ha="center", multialignment="center", **kw)
                ax.annotate(f"${v}\\ $V\n${d}\\ $V", xy, xytext=(dx_val, off), **kw)
            else:
                u_txt = f"{lab['Uval']:.3f}".rstrip("0").rstrip(".")   # 0.000 -> 0, 0.800 -> 0.8
                ax.annotate(f"$U = {u_txt}\\ $V", xy, xytext=(0, off), **kw)

    place_labels()

    if legend:
        kwl: Dict[str, Any] = dict(frameon=False, fontsize=legend_size, handlelength=1.2, handletextpad=0.4,
                   borderpad=0.1, labelspacing=0.3)
        if isinstance(legend_loc, str):                # e.g. "upper right"
            ax.legend(handles, labels, loc=legend_loc, borderaxespad=0.4, **kwl)
        else:                                          # (x, y) axes coords of the upper-left corner
            ax.legend(handles, labels, loc="upper left", bbox_to_anchor=legend_loc,
                      borderaxespad=0.0, **kwl)

    ax.set_xticks(range(n_states))
    if xticklabels is not None:
        ax.set_xticklabels(xticklabels)
    ax.set_xlabel("Reaction coordinate", fontsize=label_size)
    ax.set_ylabel("Free energy / eV", fontsize=label_size)
    ax.tick_params(labelsize=tick_size)
    ax.set_box_aspect(1)
    if savepath:
        fig = ax.figure
        save_kw: Dict[str, Any] = dict(bbox_inches="tight", pad_inches=pad_inches) if crop else {}
        fig.tight_layout(pad=0.3)
        fig.savefig(savepath, **save_kw)
    return (ax, info) if return_info else ax


if __name__ == "__main__":
    # ------------------------------------------------------------------------------
    # Usage example. Run this file to produce fed_example_bar.png / fed_example_area.png
    # ------------------------------------------------------------------------------

    # Figure setup is up to you (size, fonts, ...); the function draws on the current axes
    # unless you pass ax=...
    plt.figure(dpi=300, figsize=[2.75, 2.75])

    # One dict per pathway.
    #   energies : free energy of every state at U = 0 (eV)
    #   errors   : sd of those energies at U = 0 (eV); the error at the limiting potential
    #              and the sd of U_lim are propagated automatically (Monte Carlo)
    #   color    : colour at U = 0;  colors: one colour per entry of `potentials`
    pathway_a = dict(
        label="Co2N",
        energies=[4.92, 3.512, 2.536, 0.907, 0.0],
        errors=[0, 0.08, 0.10, 0.06, 0],
        colors=["red", "tomato"],
    )
    # If you already know the errors at U = U_lim, give them directly with `errors_lim`
    # (nothing is propagated for the levels then).
    pathway_b = dict(
        label="Co2P",
        energies=[4.92, 3.408, 2.440, 0.864, 0.0],
        errors=[0, 0.07, 0.09, 0.05, 0],
        errors_lim=[0, 0.12, 0.12, 0.08, 0],
        colors=["#729c07", "#a4e10a"],
    )

    # Error bars (default when errors are given). The same pathways could also use
    # uncertainty="area", "both" or None.
    ax, info = free_energy_diagram(
        pathways=[pathway_a, pathway_b],
        potentials=[0.0, "limiting"],       # numbers in V and/or "limiting"
        xticklabels=["*+O$_2$", "*OOH", "*O", "*OH", "*+H$_2$O"],
        extra_levels=[dict(x=2, energy=3.53, label="* + H$_2$O$_2$", error=0.05)],
        uncertainty="bar",
        return_info=True,                   # also return U_lim and its sd per pathway
        savepath="fed_example_bar.png",
    )
    print(info)                             # {"Co2N": {"U_lim": ..., "U_lim_sd": ...}, ...}

    # Second figure: shaded area instead of bars. A state with several levels
    # (branches) is given as a list, here two levels at the third state.
    plt.figure(dpi=300, figsize=[2.75, 2.75])
    free_energy_diagram(
        pathways=[
            dict(label="Co2P switch",
                 energies=[4.92, 3.299, [1.612, 1.4], 0.864, 0.0],
                 errors=[0, 0.07, [0.10, 0.15], 0.05, 0],
                 colors=["#729c07", "#a4e10a"]),
        ],
        xticklabels=["*+O$_2$", "*OOH", "*O\n2*OH", "*OH", "*+H$_2$O"],
        uncertainty="area",
        savepath="fed_example_area.png",
    )