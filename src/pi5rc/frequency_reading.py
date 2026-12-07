"""Frequency reading of the conditioned response: coherence, frequency fit and reading rule, Eqs. (28)-(29).

Port of the development prototype `scripts/frf_dev.py` of the paper workspace (odd/tasks/frf-coherence-identification.md,
T1), numerics unchanged. For inputs u_j (outdoor temperature first) the hourly energy follows
    y_k = c + sum_j d_j u_jk + sum_j g_j m_jk + e_k,   m_jk = rho m_j,k-1 + (1 - rho) u_j,k-1,
so H_j(q) = d_j + g_j (1 - rho) / (q - rho), the form of (Ec. 26) with d = a0 and g = a1 (pi5rc.transfer). The
scale-free readings are tau = -1 / ln(rho) hours and the direct share d_j / (d_j + g_j) of (Ec. 27); the DC gain
d_j + g_j carries the declared coefficient of performance.

(Ec. 28) is `multiple_coherence` (Welch, Hann, 50 per cent overlap) averaged over the bins of `selected_bins`
(periods of at least 12 h at the declared setting, each daily harmonic and one bin on each side excluded).
(Ec. 29) is `reading_rule`: the mean coherence reaches max(Gamma_0.95, Gamma_lin) and the 95 per cent
profile-likelihood interval of `fit_frequency` lies inside the searched range and spans at most a factor of four.
Gamma_0.95 is the larger of the toy null `NULL_THRESHOLD` and the record's own phase-randomized surrogate quantile
(`surrogate_threshold`); `NULL_THRESHOLD` and `LINEAR_THRESHOLD` were fixed on the calibration seeds 91000-91023
before protocol v18 (task log L3, L5) and are never tuned here.
"""

from __future__ import annotations

__provenance__ = {
    "revision": "research-concept-physics-informed-machine-learning-for-hourly-energy-demand-f-r18.md",
    "sections": ["State assimilation and frequency reading"],
    "equations": ["28", "29"],
    "invariants": [
        "memory_recursion",
        "daily_harmonics_excluded",
        "segments_lie_inside_valid_runs",
        "exact_frequency_recovery",
        "exact_time_and_joint_recovery",
        "coherence_separates_response_from_noise",
        "surrogate_threshold_bounds_null",
        "partial_coherence_removes_conditioning",
        "highpass_removes_slow_drift",
        "two_pole_recovery",
        "linearity_threshold_balanced_accuracy",
        "reading_rule_ec29",
        "prior_pulls_uninformed_tau",
    ],
}

import math

import numpy as np

# Declared constants of protocol v18, E9 Parameters table (calibrated on seeds 91000-91023, task log L3 and L5).
NULL_THRESHOLD = 0.08580623733990192  # 95th percentile of F coherence on calibration null worlds ("0.0858")
LINEAR_THRESHOLD = 0.4475932641128723  # balanced-accuracy cut between always and scheduled worlds ("0.448")
MAX_RATIO = 4.0  # largest tau_hi / tau_lo of a read interval
SEGMENT_LENGTH = 672  # hours, levels T and C
UPPER_PERIOD = 12.0  # shortest period of the fitted band, hours
SURROGATES = 200  # phase-randomized input surrogates of the record's own null
BANDS = (("12-24 h", 12, 24), ("1-3 d", 24, 72), ("3-7 d", 72, 168), ("7-28 d", 168, 672))

TAU_GRID = np.geomspace(0.5, 2000.0, 121)
CI_CHI2 = 3.841  # 95 per cent profile-likelihood threshold for one parameter


def _columns(u):
    u = np.asarray(u, dtype=float)
    return u[:, None] if u.ndim == 1 else u


def memory(u, rho, start=None):
    """m_k = rho m_{k-1} + (1 - rho) u_{k-1}, m_0 = start (default u_0); u is (n,) or (n, J)."""
    flat = np.ndim(u) == 1
    u2 = _columns(u)
    n = len(u2)
    m0 = u2[0] if start is None else np.asarray(start, dtype=float)
    size = 1 << int(math.ceil(math.log2(2 * n)))
    kernel = (1 - rho) * rho ** np.arange(n)
    conv = np.fft.irfft(np.fft.rfft(kernel, size)[:, None] * np.fft.rfft(u2, size, axis=0), size, axis=0)
    m = np.zeros_like(u2)
    m[1:] = conv[:n - 1]
    m += (rho ** np.arange(n))[:, None] * m0
    return m[:, 0] if flat else m


def runs(valid, minimum=1):
    """(start, stop) of the contiguous True runs of `valid` that are at least `minimum` long."""
    valid = np.asarray(valid, dtype=bool)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], valid.astype(int), [0]))))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= minimum]


def segments(valid, L, overlap=0.0):
    """Starts of windows of length L lying wholly inside one valid run, hop L * (1 - overlap)."""
    hop = max(1, int(round(L * (1 - overlap))))
    return np.array([s for a, b in runs(valid, L) for s in range(a, b - L + 1, hop)], dtype=int)


def selected_bins(L, upper_period=6.0, exclude_period=24.0, width=1):
    """DFT bins 1..L/2 with period >= upper_period hours, minus `width` bins around each daily harmonic."""
    k = np.arange(1, L // 2 + 1)
    keep = L / k >= upper_period - 1e-9
    if exclude_period:
        step = L / exclude_period
        order = np.round(k / step)
        keep &= ~((order >= 1) & (np.abs(k - order * step) <= width + 1e-9))
    return k[keep]


def _detrended(x, how):
    """Remove each segment's mean (axis 1) or its least-squares line."""
    if how == 'mean':
        return x - x.mean(axis=1, keepdims=True)
    t = np.linspace(-1, 1, x.shape[1])
    shape = (1, -1) + (1,) * (x.ndim - 2)
    t = t.reshape(shape)
    slope = (x * t).sum(axis=1, keepdims=True) / (t * t).sum()
    return x - x.mean(axis=1, keepdims=True) - slope * t


def _spectra(y, inputs, starts, L, bins, window=None, detrend='mean'):
    idx = starts[:, None] + np.arange(L)
    yy, uu = np.asarray(y, dtype=float)[idx], _columns(inputs)[idx]
    if window is not None:
        yy = window * _detrended(yy, detrend)
        uu = window[None, :, None] * _detrended(uu, detrend)
    return np.fft.rfft(yy, axis=1)[:, bins], np.fft.rfft(uu, axis=1)[:, bins, :]


def multiple_coherence(y, inputs, valid, L, bins, detrend='mean'):
    """Per-bin multiple coherence of y on the inputs (Hann, 50 per cent overlap) and the segment count."""
    starts = segments(valid, L, overlap=.5)
    J = _columns(inputs).shape[1]
    if len(starts) <= J:
        return None, len(starts)
    Y, U = _spectra(y, inputs, starts, L, bins, window=np.hanning(L), detrend=detrend)
    suu = np.einsum('sbi,sbj->bij', U.conj(), U) / len(starts)
    suy = np.einsum('sbi,sb->bi', U.conj(), Y) / len(starts)
    syy = np.mean(np.abs(Y) ** 2, axis=0)
    h = np.linalg.solve(suu + 1e-12 * np.eye(J), suy[..., None])[..., 0]
    return np.clip(np.real(np.einsum('bi,bi->b', suy.conj(), h)) / syy, 0, 1), len(starts)


def partial_coherence(y, inputs, conditioning, valid, L, bins, detrend='mean'):
    """Per-bin coherence of y with `inputs` after removing what `conditioning` explains linearly.

    (gamma2(y | inputs, conditioning) - gamma2(y | conditioning)) / (1 - gamma2(y | conditioning)).
    """
    both = np.hstack((_columns(inputs), _columns(conditioning)))
    full, segments_used = multiple_coherence(y, both, valid, L, bins, detrend)
    base, _ = multiple_coherence(y, conditioning, valid, L, bins, detrend)
    if full is None or base is None:
        return None, segments_used
    return np.clip((full - base) / np.maximum(1 - base, 1e-12), 0, 1), segments_used


def highpass(x, valid, window=672):
    """x minus its centred moving average over window + 1 hours inside each valid run.

    Returns (filtered, kept): hours whose averaging window leaves the run are not kept.
    """
    flat = np.ndim(x) == 1
    x2 = _columns(x)
    half = window // 2
    out = np.full(x2.shape, np.nan)
    kept = np.zeros(len(x2), dtype=bool)
    for a, b in runs(valid, window + 1):
        csum = np.vstack((np.zeros((1, x2.shape[1])), np.cumsum(x2[a:b], axis=0)))
        centre = np.arange(half, b - a - half)
        mean = (csum[centre + half + 1] - csum[centre - half]) / (window + 1)
        out[a + centre] = x2[a + centre] - mean
        kept[a + centre] = True
    return (out[:, 0] if flat else out), kept


def phase_randomized(inputs, valid, rng):
    """Inputs with the same random Fourier phases applied to every input inside each valid run.

    Keeps each input's spectrum and the cross-spectra among inputs; breaks their relation to the load.
    """
    u = _columns(inputs).copy()
    for a, b in runs(valid, 4):
        spec = np.fft.rfft(u[a:b], axis=0)
        phase = np.exp(1j * rng.uniform(0, 2 * np.pi, len(spec)))
        phase[0] = 1
        if (b - a) % 2 == 0:
            phase[-1] = 1
        u[a:b] = np.fft.irfft(spec * phase[:, None], b - a, axis=0)
    return u


def surrogate_threshold(y, inputs, valid, L, bins, n=200, seed=0, q=.95):
    """q-quantile of mean multiple coherence against phase-randomized inputs (the case's own null)."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        coherence, _ = multiple_coherence(y, phase_randomized(inputs, valid, rng), valid, L, bins)
        if coherence is not None:
            values.append(coherence.mean())
    return float(np.quantile(values, q)) if values else None


class _Frequency:
    """Exact DFT output-error system with one real transient unknown per rectangular segment."""

    def __init__(self, y, inputs, valid, L, bins):
        self.starts = segments(valid, L)
        self.Y, self.U = _spectra(y, inputs, self.starts, L, bins)
        self.z = np.exp(2j * np.pi * bins / L)
        self.weights = np.ones(len(bins))

    def system(self, rho):
        S, B, J = self.U.shape
        rhos = np.atleast_1d(rho)
        parts = [self.U]
        trans = np.zeros((S, B, S * len(rhos)), dtype=complex)
        for i, r in enumerate(rhos):
            pole = 1 / (self.z - r)
            parts.append(self.U * ((1 - r) * pole)[None, :, None])
            trans[np.arange(S), :, i * S + np.arange(S)] = self.z * pole
        A = np.concatenate(parts + [trans], axis=2)
        w = np.sqrt(np.broadcast_to(self.weights, (S, B))).reshape(-1)
        A, b = A.reshape(S * B, -1) * w[:, None], self.Y.reshape(-1) * w
        return np.vstack((A.real, A.imag)), np.concatenate((b.real, b.imag))

    def reweight(self, rho, coef):
        """Second pass: weight each bin by the inverse residual power averaged over segments and neighbours."""
        A, b = self.system(rho)
        half = len(b) // 2
        r = (b[:half] - A[:half] @ coef) + 1j * (b[half:] - A[half:] @ coef)
        power = np.mean(np.abs(r.reshape(self.U.shape[:2])) ** 2, axis=0) / self.weights
        smooth = np.convolve(np.pad(power, 2, mode='edge'), np.ones(5) / 5, mode='valid')
        self.weights = 1 / np.maximum(smooth, 1e-12 * smooth.max())


class _Time:
    """Hourly output-error system: inputs, their memory, a constant, nuisance and one transient per run."""

    def __init__(self, y, inputs, valid, nuisance=None, minimum=48):
        self.y, self.u = np.asarray(y, dtype=float), _columns(inputs)
        self.runs = runs(valid, minimum)
        self.nuisance = None if nuisance is None else _columns(nuisance)
        self.rows = np.concatenate([np.arange(a, b) for a, b in self.runs])

    def memory_rows(self, rho):
        return np.concatenate([memory(self.u[a:b], rho) for a, b in self.runs])

    def system(self, rho):
        n = len(self.rows)
        rhos = np.atleast_1d(rho)
        trans = np.zeros((n, len(self.runs) * len(rhos)))
        for k, r in enumerate(rhos):
            at = 0
            for i, (a, b) in enumerate(self.runs):
                trans[at:at + b - a, k * len(self.runs) + i] = r ** np.arange(b - a)
                at += b - a
        parts = [self.u[self.rows]] + [self.memory_rows(r) for r in rhos] + [np.ones((n, 1)), trans]
        if self.nuisance is not None:
            parts.append(self.nuisance[self.rows])
        return np.hstack(parts), self.y[self.rows]


def _solve(A, b):
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    r = b - A @ coef
    return coef, float(r @ r)


def _golden(objective, lo, hi, iterations=60):
    phi = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = objective(c), objective(d)
    for _ in range(iterations):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = objective(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = objective(d)
    return (a + b) / 2


def _profile(build, taus, penalty):
    """Grid profile of the penalized objective over log tau, golden refinement, and the coefficient at the optimum."""
    logs = np.log(taus)

    def objective(log_tau):
        _, sse, scale = build(math.exp(-1 / math.exp(log_tau)))
        return sse / scale + penalty(log_tau)
    values = np.array([objective(v) for v in logs])
    i = int(np.argmin(values))
    best = _golden(objective, logs[max(i - 1, 0)], logs[min(i + 1, len(logs) - 1)])
    if objective(best) > values[i]:
        best = logs[i]
    coef, sse, scale = build(math.exp(-1 / math.exp(best)))
    return math.exp(best), coef, sse, values, objective(best)


def _no_penalty(_):
    return 0.0


def _prior_penalty(prior):
    if prior is None:
        return _no_penalty
    centre, sd = prior
    return lambda log_tau: ((log_tau - math.log(centre)) / sd) ** 2


def _summary(tau, coef, J, extra=None):
    d, g = coef[:J], coef[J:2 * J]
    out = {'tau': float(tau), 'rho': math.exp(-1 / tau), 'd': d.tolist(), 'g': g.tolist(),
           'dc_gain': (d + g).tolist(),
           'direct_share': [float(a / (a + c)) if abs(a + c) > 1e-12 else None for a, c in zip(d, g)]}
    out.update(extra or {})
    return out


def fit_frequency(y, inputs, valid, L=336, upper_period=6.0, exclude_period=24.0, width=1, taus=TAU_GRID,
                  weighted=True, prior=None):
    """Frequency-domain fit on the selected bins of non-overlapping rectangular segments; None if < 2 segments."""
    bins = selected_bins(L, upper_period, exclude_period, width)
    system = _Frequency(y, inputs, valid, L, bins)
    if len(system.starts) < 2:
        return None
    J = system.U.shape[2]

    def build(rho, scale=1.0):
        coef, sse = _solve(*system.system(rho))
        return coef, sse, scale
    tau, coef, *_ = _profile(build, taus, _no_penalty)
    if weighted:
        system.reweight(math.exp(-1 / tau), coef)
        tau, coef, *_ = _profile(build, taus, _no_penalty)
    rows, cols = 2 * system.U.shape[0] * system.U.shape[1], 2 * J + len(system.starts)
    _, sse_min, _ = build(math.exp(-1 / tau))
    sigma2 = max(sse_min / max(rows - cols, 1), 1e-300)
    scaled = lambda rho: build(rho, sigma2)
    tau, coef, _, values, best = _profile(scaled, taus, _prior_penalty(prior))
    inside = np.append(np.asarray(taus)[values - best <= CI_CHI2], tau)
    coherence, welch = multiple_coherence(y, inputs, valid, L, bins)
    return _summary(tau, coef, J, {
        'ci': (float(inside.min()), float(inside.max())),
        'ci_at_edge': bool(values[0] - best <= CI_CHI2 or values[-1] - best <= CI_CHI2),
        'coherence': None if coherence is None else float(coherence.mean()),
        'segments': int(len(system.starts)), 'welch_segments': int(welch), 'bins': int(len(bins)),
        'sigma2': float(sigma2)})


def fit_time(y, inputs, valid, nuisance=None, taus=TAU_GRID, prior=None):
    """Hourly output-error fit; with `prior` = (centre hours, sd of log tau) a log-normal penalty is added."""
    system = _Time(y, inputs, valid, nuisance)
    J = system.u.shape[1]

    def build(rho, scale=1.0):
        coef, sse = _solve(*system.system(rho))
        return coef, sse, scale
    tau, coef, sse, *_ = _profile(build, taus, _no_penalty)
    cols = build(math.exp(-1 / tau))[0].size
    sigma2 = sse / max(len(system.rows) - cols, 1)
    if prior is not None:
        tau, coef, *_ = _profile(lambda rho: build(rho, sigma2), taus, _prior_penalty(prior))
    return _summary(tau, coef, J, {'sigma2': float(sigma2)})


def fit_joint(y, inputs, valid, L=336, lam=1.0, nuisance=None, prior=None, taus=TAU_GRID, **bins):
    """Joint loss SSE_time / s_t^2 + lam SSE_freq / s_f^2 + prior, sharing (d, g, tau); the PINN-loss analogue.

    Both blocks transform the same record, so lam > 0 re-weights evidence rather than adding independent data.
    """
    freq = fit_frequency(y, inputs, valid, L=L, taus=taus, **bins)
    time_fit = fit_time(y, inputs, valid, nuisance, taus)
    if freq is None:
        return None
    tsys = _Time(y, inputs, valid, nuisance)
    fsys = _Frequency(y, inputs, valid, L, selected_bins(L, **bins))
    fsys.reweight(freq['rho'], np.concatenate((freq['d'], freq['g'], _transients(fsys, freq))))
    J = tsys.u.shape[1]
    st, sf = math.sqrt(time_fit['sigma2']), math.sqrt(freq['sigma2'])

    def build(rho):
        At, bt = tsys.system(rho)
        Af, bf = fsys.system(rho)
        top = np.hstack((At[:, :2 * J] / st, At[:, 2 * J:] / st, np.zeros((len(bt), Af.shape[1] - 2 * J))))
        bottom = math.sqrt(lam) / sf * np.hstack((Af[:, :2 * J], np.zeros((len(bf), At.shape[1] - 2 * J)),
                                                   Af[:, 2 * J:]))
        coef, sse = _solve(np.vstack((top, bottom)), np.concatenate((bt / st, math.sqrt(lam) * bf / sf)))
        return coef, sse, 1.0
    tau, coef, *_ = _profile(build, taus, _prior_penalty(prior))
    return _summary(tau, coef, J, {'lam': lam})


def _transients(system, fit):
    A, b = system.system(fit['rho'])
    J = system.U.shape[2]
    known = A[:, :2 * J] @ np.concatenate((fit['d'], fit['g']))
    coef, _ = _solve(A[:, 2 * J:], b - known)
    return coef


def fit_two_pole(y, inputs, valid, domain='time', L=336, nuisance=None, taus=None, **bins):
    """Grid fit of H_j(z) = d_j + sum_p g_jp (1 - rho_p) / (z - rho_p) with tau_fast < tau_slow.

    Returns both time constants, the profile interval of tau_slow (minimum over tau_fast), the DC gain of each
    input and the slow share g_0,slow / DC gain of the first input. Frequency domain reweights once.
    """
    taus = np.geomspace(1.0, 2000.0, 34) if taus is None else np.asarray(taus)
    J = _columns(inputs).shape[1]
    if domain == 'time':
        system = _Time(y, inputs, valid, nuisance)
    else:
        system = _Frequency(y, inputs, valid, L, selected_bins(L, **bins))
        if len(system.starts) < 3:
            return None
    pairs = [(i, j) for i in range(len(taus)) for j in range(i + 1, len(taus))]

    def scan():
        out = []
        for i, j in pairs:
            coef, sse = _solve(*system.system((math.exp(-1 / taus[i]), math.exp(-1 / taus[j]))))
            out.append((sse, i, j, coef))
        return out
    results = scan()
    if domain != 'time':
        _, i, j, coef = min(results, key=lambda r: r[0])
        system.reweight((math.exp(-1 / taus[i]), math.exp(-1 / taus[j])), coef)
        results = scan()
    sse_min, i, j, coef = min(results, key=lambda r: r[0])
    rows = system.system(0.5)[0].shape[0]
    sigma2 = max(sse_min / max(rows - coef.size, 1), 1e-300)
    profile = np.full(len(taus), np.inf)
    for sse, _, jj, _ in results:
        profile[jj] = min(profile[jj], sse)
    inside = np.flatnonzero((profile - sse_min) / sigma2 <= CI_CHI2)
    d, fast, slow = coef[:J], coef[J:2 * J], coef[2 * J:3 * J]
    dc = d + fast + slow
    return {'tau_fast': float(taus[i]), 'tau_slow': float(taus[j]),
            'slow_ci': (float(taus[inside.min()]), float(taus[inside.max()])),
            'slow_ci_at_edge': bool(inside.max() == len(taus) - 1), 'dc_gain': dc.tolist(),
            'slow_share': float(slow[0] / dc[0]) if abs(dc[0]) > 1e-12 else None,
            'fast_share': float(fast[0] / dc[0]) if abs(dc[0]) > 1e-12 else None}


def linear_threshold(linear, switched):
    """Coherence threshold maximizing balanced accuracy of reading linear and abstaining on switched worlds.

    Candidates are midpoints between adjacent observed values; ties go to the higher threshold.
    """
    values = np.unique(np.concatenate((linear, switched)))
    best = None
    for low, high in zip(values, values[1:]):
        cut = (low + high) / 2
        score = (np.mean(np.asarray(linear) >= cut) + np.mean(np.asarray(switched) < cut)) / 2
        if best is None or score >= best[0]:
            best = (score, cut)
    return float(best[1])


def reading_decision(fit, threshold, max_ratio):
    """Read tau physically only when the response is coherent and its profile interval is bounded and narrow."""
    if fit is None or fit.get('coherence') is None:
        return False
    low, high = fit['ci']
    return bool(fit['coherence'] >= threshold and not fit['ci_at_edge'] and high / low <= max_ratio)


def exogenous_prediction(fit, y, inputs, valid, train, nuisance=None):
    """Hourly prediction from (tau, d, g) with constant and nuisance refitted on `train`; uses inputs only."""
    u = _columns(inputs)
    J = u.shape[1]
    rho, d, g = fit['rho'], np.asarray(fit['d']), np.asarray(fit['g'])
    m = np.full(u.shape, np.nan)
    for a, b in runs(np.all(np.isfinite(u), axis=1), 1):
        m[a:b] = memory(u[a:b], rho)
    physical = u @ d + m @ g
    design = np.ones((len(u), 1)) if nuisance is None else np.hstack((np.ones((len(u), 1)), _columns(nuisance)))
    rows = np.flatnonzero(np.asarray(valid) & train & np.isfinite(physical))
    coef, *_ = np.linalg.lstsq(design[rows], np.asarray(y)[rows] - physical[rows], rcond=None)
    assert J == len(d)
    return physical + design @ coef


def reading_rule(fit, null_threshold=NULL_THRESHOLD, linear_threshold=LINEAR_THRESHOLD, max_ratio=MAX_RATIO):
    """(Ec. 29): read tau when the mean coherence reaches max(null, linearity) and the interval is bounded and narrow.

    `null_threshold` is Gamma_0.95 of the record (the larger of the toy null and its surrogate quantile).
    """
    return reading_decision(fit, max(null_threshold, linear_threshold), max_ratio)


def coherence_by_band(y, u, valid, L, upper_period=UPPER_PERIOD):
    """Mean multiple coherence per period band of `BANDS` on the fitted bins (daily harmonics +-1 bin excluded).

    A band without a fitted bin at this segment length is None.
    """
    bins = selected_bins(L, upper_period)
    coherence, _ = multiple_coherence(y, u, valid, L, bins)
    if coherence is None:
        return {name: None for name, _, _ in BANDS}
    period = L / bins
    out = {}
    for name, low, high in BANDS:
        inside = (period > low) & (period <= high)
        out[name] = float(coherence[inside].mean()) if inside.any() else None
    return out
