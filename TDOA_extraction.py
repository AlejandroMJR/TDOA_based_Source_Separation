import numpy as np
from maad import sound, rois
from maad.util import power2dB

"""
Convention
----------------------
All TDOA / delay variables (tau) in this module are expressed in samples,
unless explicitly stated otherwise.
 
Pipeline:
  1) Extract local sub-band TDOA observations via GCC argmax.
  2) Aggregate those observations into a smoothed histogram on a tau grid.
  3) Apply matching pursuit on the histogram to obtain peak_taus (samples).
"""


# ============================================================
# Frequency band construction
# ============================================================

def build_frequency_bands(fs, nfft, fmin, fmax, omega_size_hz, overlap_hz):
    """
    Build overlapping frequency-band index sets for sub-band processing.

    Parameters
    ----------
    fs : float
        Sampling rate.
    nfft : int
        FFT size (defines frequency bin spacing df = fs/nfft).
    fmax : float
        Maximum frequency considered [Hz] (upper cutoff).
    omega_size_hz : float
        Sub-band width [Hz].
    overlap_hz : float
        Sub-band overlap [Hz].

    Returns
    -------
    freqs_hz : (F,) ndarray
        Frequency axis for rFFT bins in Hz, where F = nfft//2 + 1.
    omega_bins_full : (F,) ndarray
        Angular frequency axis (rad/s) for the same rFFT bins.
    Omega_list : list of 1D ndarrays
        List of arrays of bin indices, one per sub-band.
    """
    F = nfft // 2 + 1
    df = fs / float(nfft)

    freqs_hz = np.arange(F) * df
    omega_bins_full = 2.0 * np.pi * freqs_hz

    omega_bins = int(round(omega_size_hz / df))
    overlap_bins = int(round(overlap_hz / df))
    step_bins = omega_bins - overlap_bins
    if step_bins <= 0:
        raise ValueError("overlap_hz too large: step_bins <= 0.")

    min_bin = int(np.floor(fmin / df))

    max_bin = int(np.floor(fmax / df))
    max_bin = min(max_bin, F - 1)


    Omega_list = []
    start_bin = min_bin
    while start_bin <= max_bin:
        end_bin = min(start_bin + omega_bins, max_bin + 1)
        if end_bin > start_bin:
            Omega_list.append(np.arange(start_bin, end_bin, dtype=np.int32))
        start_bin += step_bins

    return freqs_hz, omega_bins_full, Omega_list


# ============================================================
# Histogram smoothing
# ============================================================

def smooth_tdoa_histogram_gaussian_fast(tau_obs, L, t_min, t_max, sigma_tau):
    """
    Smooth a set of discrete TDOA observations using Gaussian kernel evaluation
    on a fixed tau grid of length L.

    Notes
    -----
    This computes:
        y[k] = sum_n exp(-0.5 * ((bin_center[k] - tau_obs[n]) / sigma_tau)^2)

    Parameters
    ----------
    tau_obs : (N,) array-like
        TDOA observations in samples (typically integer lags from GCC).
    L : int
        Number of histogram bins on [t_min, t_max).
    t_min, t_max : float
        Tau range covered by the grid, in samples.
    sigma_tau : float
        Gaussian standard deviation in samples.

    Returns
    -------
    y : (L,) ndarray
        Smoothed histogram values.
    bin_centers : (L,) ndarray
        Tau grid points (bin centers) in samples.
    """
    tau_obs = np.asarray(tau_obs, dtype=float)
    bin_centers = np.linspace(t_min, t_max, L, endpoint=False)

    diff = bin_centers[:, None] - tau_obs[None, :]
    y = np.exp(-0.5 * (diff / sigma_tau) ** 2).sum(axis=1)

    return y, bin_centers


# ============================================================
# Matching pursuit
# ============================================================

def _blackman_atom(L, Q):
    """
    Build a Blackman-window atom of length L centered at the histogram midpoint.

    Parameters
    ----------
    L : int
        Histogram length.
    Q : int
        Atom width in bins. Forced to be odd for symmetry.
    """
    if Q % 2 == 0:
        Q += 1
    w = np.blackman(Q)

    atom = np.zeros(L, dtype=np.float32)
    mid = L // 2
    half = Q // 2
    start = max(0, mid - half)
    end = min(L, mid + half + 1)
    atom[start:end] = w
    return atom


def _shift_atom_linear(atom, shift):
    """
    Shift an atom by an integer amount without wrap-around (linear shift).

    Parameters
    ----------
    atom : (L,) ndarray
    shift : int
        Positive shift moves content to the right.

    Returns
    -------
    out : (L,) ndarray
        Shifted atom with zero padding.
    """
    L = atom.shape[0]
    out = np.zeros_like(atom)
    s = int(shift)

    if s >= 0:
        if s < L:
            out[s:] = atom[: L - s]
    else:
        s = -s
        if s < L:
            out[: L - s] = atom[s:]
    return out


def _energy(vec):
    """Squared L2 norm."""
    return float(np.dot(vec, vec))


# ============================================================
# Matching pursuit peak extraction
# ============================================================

def matching_pursuit_tdoa_maxSources(
    y,
    L,
    QN,
    QW,
    maxSources,
    t_min,
    t_max,
    verbose=False,
):
    """
    Matching pursuit over a linear 1D histogram defined on a tau grid.

    Parameters
    ----------
    y : (L,) ndarray
        Smoothed histogram values (nonnegative).
    L : int
        Histogram length (kept for compatibility; must match len(y)).
    QN, QW : int
        Atom widths in bins:
          - QN: narrow atom for correlation / peak search
          - QW: wide atom for subtraction (suppresses neighborhood after selecting peak)
    maxSources : int
        Maximum number of peaks to extract (iterations).
    t_min, t_max : float
        Tau range (in samples) of the histogram grid.
    verbose : bool
        If True, returns debug traces and prints iteration info.

    Returns
    -------
    peak_taus : (P,) ndarray
        Estimated peak locations in samples (float grid locations).
    betas : (P,) ndarray
        MP coefficients.
    residual : (L,) ndarray
        Residual histogram after subtraction.
    debug : dict or None
        Debug traces if verbose else None.
    """
    y = np.asarray(y, dtype=float).copy()
    if y.ndim != 1 or len(y) != L:
        raise ValueError("y must be 1D of length L")

    cN = _blackman_atom(L, QN)
    cW = _blackman_atom(L, QW)
    E_CN = _energy(cN)

    span = float(t_max - t_min)

    peak_taus, betas = [], []
    residual = y.copy()

    traces = None
    if verbose:
        traces = {"a_list": [], "i_star": [], "beta": [], "y_snapshots": [residual.copy()]}

    for j in range(int(maxSources)):
        # Padding reduces edge bias when correlating near the boundaries
        pad = int(QW)
        res_padded = np.pad(residual, pad, mode="reflect")
        a_full = np.correlate(res_padded, cN, mode="same")
        a = a_full[pad:pad + L]

        i_star = int(np.argmax(a))

        # i_star -> tau on the same grid used in smoothing
        tau_hat = t_min + i_star * span / L
        beta_j = float(a[i_star] / (E_CN + 1e-12))

        # Subtract a wide atom centered at i_star to avoid selecting the same peak again
        cW_shift = _shift_atom_linear(cW, i_star - L // 2)
        residual = np.maximum(residual - cW_shift, 0.0)

        peak_taus.append(tau_hat)
        betas.append(beta_j)

        if verbose:
            print(f"[j={j}] i*={i_star}, tau_hat={tau_hat:.6f} samp, beta={beta_j:.4f}")
            traces["a_list"].append(a.copy())
            traces["i_star"].append(i_star)
            traces["beta"].append(beta_j)
            traces["y_snapshots"].append(residual.copy())

    return np.asarray(peak_taus), np.asarray(betas), residual, traces


# ============================================================
# Pairwise GCC
# ============================================================

def gcc_pairs(
    signals_dft: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    *,
    tdoa_max: int = None,
    abs_val: bool = True,
    ifft: bool = True,
    n_dft_bins: int = None,
    beta: float = 1.0,
    weighting: str = "beta",
    coh_exponent: float = 1.0,
    eps: float = 1e-10,
    normalize_lag_overlap: bool = True,
    frame_len: int = None,
):
    """
    Pairwise GCC between microphone pairs (pair_i[k], pair_j[k]).

    Notes
    -----
    - If `ifft=True`, this returns time-domain GCC curves indexed by integer lags (samples).
    - The lag axis is centered so that lag=0 is at the center index before cropping.
    - If `tdoa_max` is provided, the output is cropped to lags:
        [-tdoa_max, ..., tdoa_max]  (length 2*tdoa_max + 1)

    Parameters
    ----------
    signals_dft : (M, F) complex ndarray
        rFFT-domain signals per microphone.
    pair_i, pair_j : (P,) int arrays
        Microphone pair indices, P = number of pairs.
    tdoa_max : int or None
        If provided and ifft=True, crop to lags in [-tdoa_max, tdoa_max).
    abs_val : bool
        If True, take abs() of time-domain GCC.
    ifft : bool
        If True, return time-domain GCC via irfft.
        If False, return weighted cross-spectrum (frequency domain).
    n_dft_bins : int or None
        IFFT length. If None, inferred from rFFT length F as n = 2*(F-1).
    weighting : {"beta","phat","gcc","roth","scot","coherence"}
        Weighting scheme for GCC.
    normalize_lag_overlap : bool
        If True and frame_len is provided, divide by (frame_len - |lag|) to account for
        reduced overlap near large lags.
    frame_len : int or None
        Frame length (samples) used for overlap normalization.

    Returns
    -------
    gcc_out : ndarray
        If ifft=True: shape (P, Tlag), real, where Tlag equals len(lags).
        If ifft=False: shape (P, F), complex.
    lags : (Tlag,) ndarray
        Integer lag axis in samples. If cropped, lags are in [-tdoa_max, ..., tdoa_max].
    """
    X = signals_dft
    if X.ndim != 2:
        raise ValueError("signals_dft must have shape (M, F)")

    M, F = X.shape
    pair_i = np.asarray(pair_i, dtype=int)
    pair_j = np.asarray(pair_j, dtype=int)

    # Cross-spectrum for each pair: (P, F)
    cross = X[pair_i] * np.conj(X[pair_j])

    weighting = weighting.lower()
    if weighting in ("roth", "scot", "coherence"):
        auto = (np.abs(X) ** 2).astype(np.float32)  # (M, F)
        Sxx = auto[pair_i]  # (P, F)
        Syy = auto[pair_j]  # (P, F)

    # Weighting. This was used only for testing, all results in the paper are with phat weighting (beta=1).
    if weighting == "beta":
        denom = (np.abs(cross) ** beta) + eps
        G = cross / denom
    elif weighting == "phat":
        denom = np.abs(cross) + eps
        G = cross / denom
    elif weighting == "gcc":
        G = cross
    elif weighting == "roth":
        G = cross / (Sxx + eps)
    elif weighting == "scot":
        denom = np.sqrt(Sxx * Syy) + eps
        G = cross / denom
    elif weighting == "coherence":
        denom = np.sqrt(Sxx * Syy) + eps
        gamma = cross / denom
        if coh_exponent == 1.0:
            G = gamma
        else:
            mag = np.abs(gamma)
            G = (mag ** (coh_exponent - 1.0)) * gamma
    else:
        raise ValueError(f"Unknown weighting: {weighting}")

    if not ifft:
        n = (F - 1) * 2
        half = n // 2
        lags = np.arange(-half, n - half, dtype=int)
        return G, lags

    if n_dft_bins is None:
        n_dft_bins = (F - 1) * 2

    g = np.fft.irfft(G, n=n_dft_bins, axis=-1)

    if abs_val:
        g = np.abs(g)

    # Shift so lag=0 is at the center
    half = g.shape[-1] // 2
    g = np.concatenate((g[..., half:], g[..., :half]), axis=-1)

    # Full lag axis. Keep exactly one lag label per GCC sample.
    n = g.shape[-1]
    half = n // 2
    lags = np.arange(-half, n - half, dtype=int)

    # Crop if requested. Use an inclusive physical lag range:
    # [-tdoa_max, ..., 0, ..., +tdoa_max], length 2*tdoa_max + 1.
    if tdoa_max is not None:
        tdoa_max = int(tdoa_max)
        keep = (lags >= -tdoa_max) & (lags <= tdoa_max)
        g = g[..., keep]
        lags = lags[keep]

        if normalize_lag_overlap and frame_len is not None:
            overlaps = frame_len - np.abs(lags)
            overlaps = np.maximum(overlaps, 1)
            g = g / overlaps[None, :]

    return g, lags


# ============================================================
# Sub-band GCC observation extraction
# ============================================================

def extract_subband_tdoas_gccpairs(
    signalsSTFT,
    W,
    iu,
    ju,
    maxTDOA,
    nfft,
    frameSize,
    B=None,
    beta=0.8,
    weighting="beta",
    normalize_lag_overlap=True,
    abs_val=True,
    valid_mask=None,   # (P, B, T) boolean mask
):
    """
    Extract local TDOA observations (tau) per pair from sub-band GCC maxima.

    For each time frame and each sub-band, compute GCC for all requested pairs and
    store the argmax lag.

    Parameters
    ----------
    signalsSTFT : (M, F, T) complex ndarray
        STFT (or any frequency-domain frame representation) per microphone.
    W : (n_bands, F) ndarray
        Band masks in frequency (one row per sub-band).
    iu, ju : (P,) int arrays
        Pair list: p-th pair is (iu[p], ju[p]).
    maxTDOA : int
        Maximum TDOA lag in samples (GCC is cropped to [-maxTDOA, ..., maxTDOA-1]).
    nfft : int
        IFFT length used inside GCC (passed to gcc_pairs as n_dft_bins).
    frameSize : int
        Frame length in samples (used for lag-overlap normalization).
    B : int or None
        If provided, process only the first B frames.
    beta, weighting, normalize_lag_overlap, abs_val
        Parameters forwarded to gcc_pairs.

    Returns
    -------
    obs_tau : list of length P
        obs_tau[p] is a list of raw lag observations (integer samples) for pair p.
    obs_band : list of length P
        obs_band[p] is the aligned band index for each observation in obs_tau[p].
    obs_frame : list of length P
        obs_frame[p] is the aligned frame index for each observation in obs_tau[p].
    lags : (2*maxTDOA,) ndarray
        Lag axis (samples) returned by gcc_pairs.
    """
    M, F, T = signalsSTFT.shape
    P = len(iu)
    n_bands = W.shape[0]

    T_use = T if B is None else min(int(B), T)

    obs_tau = [[] for _ in range(P)]
    obs_band = [[] for _ in range(P)]
    obs_frame = [[] for _ in range(P)]

    lags_last = None

    for t in range(T_use):
        Xt = signalsSTFT[:, :, t].astype(np.complex64)

        for b in range(n_bands):
            # Select only active pairs for this (band, frame)
            if valid_mask is None:
                active_idx = np.arange(P)
            else:
                active_idx = np.where(valid_mask[:, b, t])[0]

            if active_idx.size == 0:
                continue

            Xb = Xt * W[b][None, :]

            gcc, lags = gcc_pairs(
                Xb,
                iu[active_idx],
                ju[active_idx],
                tdoa_max=maxTDOA,
                beta=beta,
                ifft=True,
                n_dft_bins=nfft,
                weighting=weighting,
                frame_len=frameSize,
                normalize_lag_overlap=normalize_lag_overlap,
                abs_val=abs_val,
            )

            kmax = np.argmax(gcc, axis=-1)
            taus = lags[kmax]

            for local_idx, p in enumerate(active_idx):
                obs_tau[p].append(int(taus[local_idx]))
                obs_band[p].append(int(b))
                obs_frame[p].append(int(t))

            lags_last = lags

    if lags_last is None:
        lags_last = np.arange(-maxTDOA, maxTDOA + 1)

    return obs_tau, obs_band, obs_frame, lags_last

def extract_subband_tdoas_windowed_search(
    signals,
    fs,
    band_ranges_hz,
    iu,
    ju,
    pair_max_tdoa,
    frameSize,
    hop,
    *,
    B=None,
    force_last_frame=True,
    valid_mask=None,   # (P, BANDS, T)
    taper_hz=0.0,
    global_max_tdoa=None,
):
    """
    Extract local TDOA observations using:
      - short analysis window on mic i
      - larger lag-search interval on mic j

    This decouples frameSize from the maximum pair delay.

    Parameters
    ----------
    signals : (M, N) ndarray
        Time-domain microphone signals.
    fs : float
    band_ranges_hz : list[(f_lo, f_hi)]
        Frequency ranges for each sub-band.
    iu, ju : (P,) int arrays
        Pair indices.
    pair_max_tdoa : (P,) int array
        Pair-dependent maximum feasible lag in samples.
    frameSize : int
        Short analysis window size.
    hop : int
        Hop size between frames.
    B : int or None
        Number of frames to use.
    valid_mask : (P, n_bands, T) bool ndarray or None
        Optional mask to skip low-energy zones.
    taper_hz : float
        Optional taper width when building full-signal band masks.
    normalize : bool
        Use normalized cross-correlation.
    abs_val : bool
        Take absolute value before argmax.
    global_max_tdoa : int or None
        Global lag axis returned for downstream histogram code.

    Returns
    -------
    obs_tau : list of length P
    obs_band : list of length P
    obs_frame : list of length P
    lags : ndarray
        Global lag axis for downstream use.
    """
    signals = np.asarray(signals, dtype=np.float32)
    iu = np.asarray(iu, dtype=int)
    ju = np.asarray(ju, dtype=int)
    pair_max_tdoa = np.asarray(pair_max_tdoa, dtype=int)

    if signals.ndim != 2:
        raise ValueError("signals must have shape (M, N)")
    if iu.shape != ju.shape:
        raise ValueError("iu and ju must have the same shape")
    if pair_max_tdoa.shape[0] != iu.shape[0]:
        raise ValueError("pair_max_tdoa must have one entry per pair")

    M, N = signals.shape
    P = iu.size
    n_bands = len(band_ranges_hz)

    if N < frameSize:
        raise ValueError("frameSize is longer than the signals")

    frame_starts = list(range(0, max(1, N - frameSize + 1), hop))
    if force_last_frame:
        last_start = max(0, N - frameSize)
        if len(frame_starts) == 0 or frame_starts[-1] != last_start:
            frame_starts.append(last_start)

    n_frames_total = len(frame_starts)
    T_use = n_frames_total if B is None else min(int(B), n_frames_total)

    if global_max_tdoa is None:
        global_max_tdoa = int(np.max(pair_max_tdoa))

    obs_tau = [[] for _ in range(P)]
    obs_band = [[] for _ in range(P)]
    obs_frame = [[] for _ in range(P)]

    # Full-signal FFT once
    X_full = np.fft.rfft(signals, axis=1)
    freqs_full = np.fft.rfftfreq(N, d=1.0 / fs)

    # win = np.hanning(frameSize).astype(np.float32)

    for b, (f_lo, f_hi) in enumerate(band_ranges_hz):
        mask = build_fullband_rfft_mask(freqs_full, f_lo, f_hi, taper_hz=taper_hz)
        if not np.any(mask > 0):
            continue

        Xb = X_full * mask[None, :]
        xb = np.fft.irfft(Xb, n=N, axis=1).astype(np.float32)

        for t in range(T_use):
            s = frame_starts[t]
            e = s + frameSize

            if valid_mask is None:
                active_idx = np.arange(P, dtype=int)
            else:
                active_idx = np.where(valid_mask[:, b, t])[0]

            if active_idx.size == 0:
                continue

            for p in active_idx:
                i = int(iu[p])
                j = int(ju[p])
                maxlag = int(pair_max_tdoa[p])

                # if s - maxlag < 0 or e + maxlag > N:
                #     continue

                # Use the full lag range when available, but do not discard border
                # frames. Near the beginning/end, clamp the search interval to the
                # available signal. `fast_xcorr_short_in_long` will then return only
                # the feasible lags inside [-maxlag, +maxlag].
                x_ref = xb[i, s:e]
                search_start = max(0, s - maxlag)
                search_end = min(N, e + maxlag)

                # If the available search interval is shorter than the reference
                # window, no valid sliding correlation can be computed.
                if search_end - search_start < frameSize:
                    continue

                y_search = xb[j, search_start:search_end]
                lag_min = search_start - s

                # scores, lags_local = _xcorr_curve_short_in_long(
                #     x_ref,
                #     y_searc3h,
                #     lag_min=lag_min,
                #     window=win,
                #     normalize=normalize,
                #     abs_val=abs_val,
                # )
                scores, lags_local = fast_xcorr_short_in_long(
                    x_ref,
                    y_search,
                    lag_min=lag_min,
                    maxlag=maxlag,
                )

                if scores.size == 0:
                    continue


                k = int(np.argmax(scores))
                tau_hat = -int(lags_local[k])

                # Avoid border biased peaks
                # guard = 5
                # if tau_hat < -maxlag + guard or tau_hat > maxlag - guard:
                #     continue

                # peak = scores[k]
                # median = np.median(scores)
                # mad = np.median(np.abs(scores - median)) + 1e-12
                # prominence = (peak - median) / mad
                # min_corr = 0.1
                # min_prominence = 2.0
                # if peak < min_corr:
                #     continue
                # if prominence < min_prominence:
                #     continue

                obs_tau[p].append(tau_hat)
                obs_band[p].append(int(b))
                obs_frame[p].append(int(t))

    lags = np.arange(-global_max_tdoa, global_max_tdoa + 1, dtype=int)
    return obs_tau, obs_band, obs_frame, lags

# def fast_xcorr_short_in_long(x_ref, y_search, lag_min, maxlag, eps=1e-12):
#     """
#     Correlate short x_ref against all valid length-L windows inside y_search.
#
#     Returns scores indexed by lag where lag means:
#         lag = (start index of y window) - (start index of x window)
#
#     IMPORTANT:
#     This raw lag has the opposite sign of your pipeline convention
#     tau_ij = tof_i - tof_j, so the caller should negate it.
#     """
#     x_ref = np.asarray(x_ref, dtype=np.float32)
#     y_search = np.asarray(y_search, dtype=np.float32)
#
#     L = len(x_ref)
#     M = len(y_search)
#
#     if M < L:
#         return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=int)
#
#     # Reverse x so convolution gives sliding correlation
#     xr = x_ref[::-1]
#
#     nfft = 1
#     while nfft < M + L - 1:
#         nfft *= 2
#
#     X = np.fft.rfft(xr, n=nfft)
#     Y = np.fft.rfft(y_search, n=nfft)
#     conv = np.fft.irfft(X * Y, n=nfft)
#
#     # Valid windows: y[k:k+L], k = 0 ... M-L
#     scores = conv[L-1 : L-1 + (M - L + 1)]
#
#     lags = lag_min + np.arange(M - L + 1, dtype=int)
#
#     valid = (lags >= -maxlag) & (lags <= maxlag)
#     return scores[valid].astype(np.float32), lags[valid]

def fast_xcorr_short_in_long(
    x_ref,
    y_search,
    lag_min,
    maxlag,
    eps=1e-12,
):
    """
    Sliding normalized cross-correlation (PHAT-like but valid for short-in-long).

    Returns scores indexed by lag:
        lag = start(y_window) - start(x_ref)
    """

    x_ref = np.asarray(x_ref, dtype=np.float32)
    y_search = np.asarray(y_search, dtype=np.float32)

    L = len(x_ref)
    M = len(y_search)

    if M < L:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=int)

    # --- FFT-based numerator (same as before)
    xr = x_ref[::-1]

    nfft = 1
    while nfft < M + L - 1:
        nfft <<= 1

    X = np.fft.rfft(xr, n=nfft)
    Y = np.fft.rfft(y_search, n=nfft)
    conv = np.fft.irfft(X * Y, n=nfft)

    scores = conv[L-1 : L-1 + (M - L + 1)]

    # --- denominator (energy normalization)
    # ||x||
    x_norm = np.sqrt(np.sum(x_ref ** 2))

    # ||y_window|| using cumulative sum
    y2 = y_search ** 2
    csum = np.cumsum(y2)

    # sliding window energy
    win_energy = csum[L-1:].copy()
    if L < M:
        win_energy[1:] -= csum[:-L]

    y_norm = np.sqrt(np.maximum(win_energy, 0.0))

    # normalize
    scores = scores / (x_norm * y_norm + eps)

    lags = lag_min + np.arange(M - L + 1, dtype=int)

    valid = (lags >= -maxlag) & (lags <= maxlag)

    return scores[valid].astype(np.float32), lags[valid]

def build_fullband_rfft_mask(freqs_full, f_lo, f_hi, taper_hz=0.0):
    """
    Build a real-valued band mask on a full-signal rFFT frequency axis.
    """
    mask = np.zeros_like(freqs_full, dtype=np.float32)

    if f_hi <= f_lo:
        return mask

    if taper_hz <= 0:
        mask[(freqs_full >= f_lo) & (freqs_full <= f_hi)] = 1.0
        return mask

    # Cosine ramps
    left0 = max(0.0, f_lo - taper_hz)
    left1 = f_lo
    right0 = f_hi
    right1 = f_hi + taper_hz

    passband = (freqs_full >= left1) & (freqs_full <= right0)
    mask[passband] = 1.0

    left = (freqs_full >= left0) & (freqs_full < left1)
    if np.any(left):
        x = (freqs_full[left] - left0) / max(left1 - left0, 1e-12)
        mask[left] = 0.5 - 0.5 * np.cos(np.pi * x)

    right = (freqs_full > right0) & (freqs_full <= right1)
    if np.any(right):
        x = (freqs_full[right] - right0) / max(right1 - right0, 1e-12)
        mask[right] = 0.5 + 0.5 * np.cos(np.pi * x)

    return mask


def omega_list_to_hz_ranges(Omega_list, fs, nfft):
    """
    Convert Omega_list (FFT-bin bands) into frequency ranges in Hz.

    Returns
    -------
    band_ranges_hz : list of tuples
        [(f_lo, f_hi), ...] for each band.
    """
    freqs = np.arange(nfft // 2 + 1) * (fs / float(nfft))
    band_ranges_hz = []

    for Omega_idx in Omega_list:
        Omega_idx = np.asarray(Omega_idx, dtype=int)
        if Omega_idx.size == 0:
            band_ranges_hz.append((0.0, 0.0))
            continue
        f_lo = float(freqs[Omega_idx.min()])
        f_hi = float(freqs[Omega_idx.max()])
        band_ranges_hz.append((f_lo, f_hi))

    return band_ranges_hz

def build_pair_band_reliability_mask(
    signalsSTFT,
    W,
    iu,
    ju,
    *,
    pair_mode="min",
    energy_threshold_mode="percentile",
    energy_percentile=50.0,
    energy_rel_factor=1.5,
    energy_snr_db=6.0,
    noise_percentile=20.0,
    coherence_threshold_mode="percentile",
    coherence_percentile=50.0,
    coherence_rel_factor=1.0,
    combine_mode="and",
    score_alpha=0.5,
    eps=1e-12,
    return_scores=False,
):
    """
    Build a boolean mask indicating which (pair, band, frame) zones are reliable
    for TDOA extraction, using two cheap cues:

      1) pair-band energy
      2) pair-band normalized coherence

    This is intended as a low-cost replacement for a pure energy mask.

    Parameters
    ----------
    signalsSTFT : (M, F, T) complex ndarray
        STFT of microphone signals.
    W : (B, F) real ndarray
        Frequency-band weights/masks.
    iu, ju : (P,) int ndarray
        Pair index arrays. Pair p is (iu[p], ju[p]).
    pair_mode : {"min", "geom_mean", "mean"}
        How to combine the two microphone energies of a pair:
          - "min"       : conservative, requires both mics to have energy
          - "geom_mean" : softer than min
          - "mean"      : least conservative
    energy_threshold_mode : {"percentile", "median_rel", "global_percentile", "band_snr_db"}
        Thresholding mode for pair energy.
        - "percentile" computes a separate threshold over time for each (pair, band).
        - "median_rel" computes rel_factor * median over time for each (pair, band).
        - "global_percentile" computes one global threshold over all pairs, bands, and frames.
        - "band_snr_db" estimates a per-(pair, band) noise floor and keeps frames above it by
          `energy_snr_db` dB.
    energy_percentile : float
        Percentile used if energy_threshold_mode="percentile".
    energy_rel_factor : float
        Factor used if energy_threshold_mode="median_rel".
    energy_snr_db : float
        Minimum energy above the estimated band noise floor, in dB, used if
        energy_threshold_mode="band_snr_db".
    noise_percentile : float
        Percentile used to estimate the noise floor over time for each (pair, band), used if
        energy_threshold_mode="band_snr_db".
    coherence_threshold_mode : {"percentile", "median_rel"}
        Thresholding mode for pair coherence across time, separately for each (pair, band).
    coherence_percentile : float
        Percentile used if coherence_threshold_mode="percentile".
    coherence_rel_factor : float
        Factor used if coherence_threshold_mode="median_rel".
    combine_mode : {"and", "score"}
        How to combine energy and coherence:
          - "and"   : both masks must be true
          - "score" : threshold a normalized weighted score
    score_alpha : float
        Weight for normalized energy in score mode:
            score = score_alpha * E_norm + (1 - score_alpha) * C_norm
    eps : float
        Small constant for numerical stability.
    return_scores : bool
        If True, also return intermediate energies, coherences, thresholds, and masks.

    Returns
    -------
    valid_mask : (P, B, T) bool ndarray
        True where the zone is reliable enough.
    band_energy_mic : (M, B, T) ndarray, optional
    pair_energy : (P, B, T) ndarray, optional
    pair_coherence : (P, B, T) ndarray, optional
    energy_thresholds : (P, B) ndarray, optional
    coherence_thresholds : (P, B) ndarray, optional
    energy_mask : (P, B, T) bool ndarray, optional
    coherence_mask : (P, B, T) bool ndarray, optional
    score : (P, B, T) ndarray, optional
    """
    signalsSTFT = np.asarray(signalsSTFT)
    W = np.asarray(W, dtype=float)
    iu = np.asarray(iu, dtype=int)
    ju = np.asarray(ju, dtype=int)

    if signalsSTFT.ndim != 3:
        raise ValueError("signalsSTFT must have shape (M, F, T)")
    if W.ndim != 2:
        raise ValueError("W must have shape (B, F)")
    if signalsSTFT.shape[1] != W.shape[1]:
        raise ValueError("signalsSTFT and W must have the same frequency dimension")
    if iu.shape != ju.shape:
        raise ValueError("iu and ju must have the same shape")

    # Frequency-local microphone power: (M, F, T)
    mag2 = np.abs(signalsSTFT) ** 2

    # Band energy per microphone: (M, B, T)
    W_energy = W ** 2
    band_energy_mic = np.einsum("bf,mft->mbt", W_energy, mag2, optimize=True)
    Ei = band_energy_mic[iu]
    Ej = band_energy_mic[ju]

    if pair_mode == "min":
        pair_energy = np.minimum(Ei, Ej)
    elif pair_mode == "geom_mean":
        pair_energy = np.sqrt(np.maximum(Ei * Ej, 0.0))
    elif pair_mode == "mean":
        pair_energy = 0.5 * (Ei + Ej)
    else:
        raise ValueError(f"Unknown pair_mode: {pair_mode}")

    # Pair-band normalized coherence, aggregated over each band:
    #   |sum_f W X_i X_j*|^2 / [(sum_f W |X_i|^2)(sum_f W |X_j|^2)]
    Xi = signalsSTFT[iu]                      # (P, F, T)
    Xj = signalsSTFT[ju]                      # (P, F, T)
    cross = Xi * np.conj(Xj)                  # (P, F, T)
    cross_band = np.einsum("bf,pft->pbt", W_energy, cross, optimize=True)
    pair_coherence = (np.abs(cross_band) ** 2) / np.maximum(Ei * Ej, eps)
    pair_coherence = np.clip(pair_coherence, 0.0, 1.0)

    def _threshold_over_time(x, mode, percentile_value, rel_factor_value):
        if mode == "percentile":
            return np.percentile(x, percentile_value, axis=2)
        elif mode == "median_rel":
            return rel_factor_value * np.median(x, axis=2)
        elif mode == "global_percentile":
            return np.percentile(x, percentile_value)
        elif mode == "band_snr_db":
            noise_floor = np.percentile(x, noise_percentile, axis=2)
            return noise_floor * (10.0 ** (energy_snr_db / 10.0))
        else:
            raise ValueError(f"Unknown threshold mode: {mode}")

    energy_thresholds = _threshold_over_time(
        pair_energy,
        energy_threshold_mode,
        energy_percentile,
        energy_rel_factor,
    )
    coherence_thresholds = _threshold_over_time(
        pair_coherence,
        coherence_threshold_mode,
        coherence_percentile,
        coherence_rel_factor,
    )

    if np.ndim(energy_thresholds) == 0:
        energy_mask = pair_energy >= energy_thresholds
    else:
        energy_mask = pair_energy >= energy_thresholds[:, :, None]

    if np.ndim(coherence_thresholds) == 0:
        coherence_mask = pair_coherence >= coherence_thresholds
    else:
        coherence_mask = pair_coherence >= coherence_thresholds[:, :, None]

    combine_mode = combine_mode.lower()
    if combine_mode == "and":
        valid_mask = energy_mask & coherence_mask
        score = None
    elif combine_mode == "score":
        if np.ndim(energy_thresholds) == 0:
            energy_denom = np.maximum(energy_thresholds, eps)
        else:
            energy_denom = np.maximum(energy_thresholds[:, :, None], eps)

        if np.ndim(coherence_thresholds) == 0:
            coherence_denom = np.maximum(coherence_thresholds, eps)
        else:
            coherence_denom = np.maximum(coherence_thresholds[:, :, None], eps)

        energy_norm = pair_energy / energy_denom
        coherence_norm = pair_coherence / coherence_denom
        score = score_alpha * energy_norm + (1.0 - score_alpha) * coherence_norm
        valid_mask = score >= 1.0
    else:
        raise ValueError(f"Unknown combine_mode: {combine_mode}")

    if return_scores:
        return (
            valid_mask,
            band_energy_mic,
            pair_energy,
            pair_coherence,
            energy_thresholds,
            coherence_thresholds,
            energy_mask,
            coherence_mask,
            score,
        )

    return valid_mask

def matching_pursuit_tdoa(
    y,                  # length-L TDOA histogram (smoothed), nonnegative
    L,                  # number of bins (len(y))
    QN, QW,             # odd widths (in bins) for narrow & wide atoms
    t_min, t_max,       # TDOA range covered by the histogram
):
    """
    Matching pursuit on a linear TDOA histogram over [t_min, t_max], using the
    same atom construction, candidate selection, and residual update logic as
    `matching_pursuit_tdoa_maxSources`, but with an automatic stopping rule.

    Parameters
    ----------
    y : array-like, shape (L,)
        Smoothed TDOA histogram.
    L : int
        Number of bins.
    QN, QW : int
        Atom widths (in bins) for narrow and wide atoms.
    u_min : float
        Kept only for API compatibility.
        It is not used in this function.
    t_min, t_max : float
        Min and max TDOA values represented by the histogram.
    verbose : bool
        Print debug info.

    Returns
    -------
    tdoas_hat : (P,) ndarray
        Estimated TDOA peaks (same units as t_min/t_max).
    betas : (P,) ndarray
        MP coefficients for each detected peak.
    residual : (L,) ndarray
        Final residual histogram.
    debug : dict or None
        Internal traces if verbose, else None.
    """
    y = np.asarray(y, dtype=float).copy()
    if y.ndim != 1 or len(y) != L:
        raise ValueError("y must be 1D of length L")

    # y, _ = remove_baseline(y, sigma_base=10*QW)

    cN = _blackman_atom(L, QN)
    cW = _blackman_atom(L, QW)
    E_CN = _energy(cN)

    span = float(t_max - t_min)

    tdoas_hat, betas = [], []
    residual = y.copy()


    def rms(x):
        x = np.asarray(x, dtype=float)
        if x.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(x)) + 1e-12))

    j = 1
    a1_max = None
    while True:
        # Same correlation logic as matching_pursuit_tdoa_maxSources
        pad = int(QW)
        res_padded = np.pad(residual, pad, mode="reflect")

        a_full = np.correlate(res_padded, cN, mode="same")
        a = a_full[pad:pad + L]
        if not np.any(np.isfinite(a)):
            break
        i_star = int(np.argmax(a))
        # i_star = int(np.argmax(residual))
        # correlation at i_star
        # a_star = float(np.dot(residual, _shift_atom_linear(cN, i_star - L // 2)))

        tdoa_hat = t_min + i_star * span / L

        beta_j = float(a[i_star] / (E_CN + 1e-12))
        # beta_j = float(a_star / (E_CN + 1e-12))

        # Automatic stopping rule: compare local peak RMS against residual background.
        half_w = max(1, QW // 2)
        p0 = max(0, i_star - half_w)
        p1 = min(L, i_star + half_w + 1)

        peak_vals = residual[p0:p1]

        noise_mask = np.ones(L, dtype=bool)
        noise_mask[p0:p1] = False
        noise_vals = residual[noise_mask]

        peak_rms = rms(peak_vals)
        noise_rms = rms(noise_vals) if noise_vals.size > 0 else 1e-12
        snr_rms = peak_rms / (noise_rms + 1e-12)

        if j == 1:
            a1_max = a[i_star]
        # if j == 1:
        #     a1_max = a_star

        # if snr_rms < 3.0 and a[i_star] / (a1_max + 1e-12) < 0.2:
        #     break
        # if snr_rms < 3.0 and a[i_star] / (a1_max + 1e-12) < 0.2:
        #     break
        relative_height = a[i_star] / (a1_max + 1e-12)
        if j > 1:
            if relative_height < 0.2 or snr_rms < 2.0:
                break
        #
        # if a_star / (a1_max + 1e-12) < 0.2:
        #     break

        # Same residual update logic as matching_pursuit_tdoa_maxSources
        cW_shift = _shift_atom_linear(cW, i_star - L // 2)
        # mask = cW_shift > 0
        # residual[mask] = np.maximum(residual[mask] - cW_shift[mask], np.min(residual))
        residual = np.maximum(residual - cW_shift, 0.0)


        tdoas_hat.append(tdoa_hat)
        betas.append(beta_j)
        j += 1

    return np.asarray(tdoas_hat), np.asarray(betas), residual

def smooth_source_maps(
    projected_maps,
    freq_sigma=1.0,
    time_sigma=1.0,
    *,
    core_gain=1.0,
    context_gain=0.35,
    background_floor=0.0,
    normalize_peak=True,
    context_mode="gaussian",
):
    """
    Add soft context around projected source maps while preserving the original
    cluster-assigned regions.

    This is different from simple smoothing. The original projected map is kept as
    the hard/core evidence, and a blurred copy is added only as nearby context:

        output = core_gain * original + context_gain * blurred(original)

    Optionally, `background_floor` can add a small nonzero value everywhere so that
    unsupported TF bins are not forced exactly to zero after mask normalization.

    Parameters
    ----------
    projected_maps : list of (F, T) ndarrays
        One projected source-support map per source.
    freq_sigma, time_sigma : float
        Gaussian std in frequency/time bins for the context blur.
        If both are <= 0, no context is added.
    core_gain : float
        Weight of the original cluster-assigned regions. Use 1.0 to keep them.
    context_gain : float
        Weight of the blurred context added around the original regions.
        Larger values make masks bleed more into nearby TF bins.
    background_floor : float
        Small fraction of the map peak added everywhere. For example 0.01 keeps
        a weak 1% floor instead of forcing unsupported regions to zero.
        Use 0.0 to keep unsupported regions exactly zero.
    normalize_peak : bool
        If True, each output map is normalized to max=1 when possible.
    context_mode : {"gaussian", "extend"}
        How to create the context map.
        - "gaussian": blurred context using Gaussian kernels.
        - "extend": hard extension/dilation by approximately freq_sigma and
          time_sigma bins, without Gaussian decay.

    Returns
    -------
    contextual_maps : list of (F, T) ndarrays
    """
    projected_maps = [np.asarray(m, dtype=np.float32) for m in projected_maps]
    if len(projected_maps) == 0:
        return []

    if core_gain < 0 or context_gain < 0:
        raise ValueError("core_gain and context_gain must be >= 0")
    if background_floor < 0:
        raise ValueError("background_floor must be >= 0")

    context_mode = str(context_mode).lower()
    if context_mode not in ("gaussian", "extend"):
        raise ValueError("context_mode must be 'gaussian' or 'extend'")

    def _gaussian_kernel1d(sigma):
        sigma = float(sigma)
        if sigma <= 0:
            return np.array([1.0], dtype=np.float32)
        radius = max(1, int(np.ceil(3.0 * sigma)))
        x = np.arange(-radius, radius + 1, dtype=np.float32)
        k = np.exp(-0.5 * (x / sigma) ** 2)
        # Energy-normalize the kernel. Peak-normalization makes the total blur
        # energy grow with sigma, so context_gain becomes sigma-dependent and
        # hard to interpret.
        k /= (np.sum(k) + 1e-12)
        return k.astype(np.float32)

    def _blur_map(x):
        kf = _gaussian_kernel1d(freq_sigma)
        kt = _gaussian_kernel1d(time_sigma)
        pad_f = len(kf) // 2
        pad_t = len(kt) // 2

        y = x.astype(np.float32, copy=True)

        if len(kf) > 1:
            ypad = np.pad(y, ((pad_f, pad_f), (0, 0)), mode="reflect")
            y = np.apply_along_axis(lambda v: np.convolve(v, kf, mode="valid"), axis=0, arr=ypad)

        if len(kt) > 1:
            ypad = np.pad(y, ((0, 0), (pad_t, pad_t)), mode="reflect")
            y = np.apply_along_axis(lambda v: np.convolve(v, kt, mode="valid"), axis=1, arr=ypad)

        return np.maximum(y, 0.0).astype(np.float32, copy=False)

    def _extend_map(x):
        """
        Hard-extend/dilate a support map by freq_sigma and time_sigma bins.

        Unlike _blur_map, this does not create Gaussian decay. Every bin inside
        the rectangular neighborhood of an active/core bin receives the local
        maximum support value found in that neighborhood.
        """
        rf = max(0, int(np.ceil(float(freq_sigma))))
        rt = max(0, int(np.ceil(float(time_sigma))))

        if rf == 0 and rt == 0:
            return x.astype(np.float32, copy=True)

        x = np.maximum(x, 0.0).astype(np.float32, copy=False)
        y = np.zeros_like(x, dtype=np.float32)

        F, T = x.shape
        active_f, active_t = np.nonzero(x > 0.0)

        for f, t in zip(active_f, active_t):
            f0 = max(0, f - rf)
            f1 = min(F, f + rf + 1)
            t0 = max(0, t - rt)
            t1 = min(T, t + rt + 1)
            y[f0:f1, t0:t1] = np.maximum(y[f0:f1, t0:t1], x[f, t])

        return y.astype(np.float32, copy=False)

    # Bins with original support from any source. The background floor should
    # only fill bins unsupported by all sources, not the core region of this or
    # another source.
    core_stack = np.stack([np.maximum(m, 0.0) for m in projected_maps], axis=0)
    any_source_support = np.any(core_stack > 0.0, axis=0)
    unsupported_by_all_sources = ~any_source_support
    contextual_maps = []
    for m in projected_maps:
        core = np.maximum(m, 0.0).astype(np.float32, copy=False)

        if freq_sigma <= 0 and time_sigma <= 0:
            context = np.zeros_like(core, dtype=np.float32)
        elif context_mode == "gaussian":
            context = _blur_map(core)
        elif context_mode == "extend":
            context = _extend_map(core)
        else:
            raise RuntimeError(f"Unexpected context_mode: {context_mode}")

        out = core_gain * core + context_gain * context

        peak = float(np.max(out)) if out.size else 0.0
        if background_floor > 0 and peak > 0:
            out = out.copy()
            out[unsupported_by_all_sources] += background_floor * peak

        if normalize_peak:
            peak = float(np.max(out)) if out.size else 0.0
            if peak > 0:
                out = out / peak

        contextual_maps.append(np.maximum(out, 0.0).astype(np.float32, copy=False))

    return contextual_maps


def build_soft_masks_from_projected_maps(
    projected_maps,
    eps=1e-8,
    power=1.0,
    *,
    unsupported_mode="zero",
    unsupported_value=0.0,
):
    """
    Convert projected source-support maps into normalized soft masks.

    Parameters
    ----------
    projected_maps : list of (F, T) ndarrays
        One nonnegative map per source, all on the same STFT grid.
    eps : float
        Numerical stabilizer.
    power : float
        Optional exponent applied before normalization.
        - power = 1.0 : standard soft masks
        - power < 1.0 : softer masks with more fade into nearby TF regions
        - power > 1.0 : sharper masks, closer to hard assignment
    unsupported_mode : {"zero", "uniform", "value"}
        How to treat TF bins where all source maps are zero:
        - "zero"    : all source masks remain zero there.
        - "uniform" : unsupported bins are split equally across sources.
        - "value"   : unsupported bins are set to `unsupported_value` for every source.
    unsupported_value : float
        Value used when unsupported_mode="value".

    Returns
    -------
    soft_masks : list of (F, T) ndarrays
        Soft masks that sum to ~1 across sources at each supported TF bin.
    """
    projected_maps = [np.maximum(np.asarray(m, dtype=np.float32), 0.0) for m in projected_maps]
    if len(projected_maps) == 0:
        return []

    if power <= 0:
        raise ValueError("power must be > 0")

    # stack0 = np.stack(projected_maps, axis=0)
    # unsupported = np.sum(stack0, axis=0) <= eps
    # stack = np.maximum(stack0, 0.0)

    stack = np.stack(projected_maps, axis=0)  # (S, F, T)
    if power != 1.0:
        stack = np.power(stack + eps, power)
        # stack = np.power(stack, power)


    denom = np.sum(stack, axis=0, keepdims=True)
    soft = stack / (denom + eps)

    # soft[:, unsupported] = 0.0

    unsupported = denom[0] <= eps
    unsupported_mode = unsupported_mode.lower()

    if unsupported_mode == "zero":
        soft[:, unsupported] = 0.0
    elif unsupported_mode == "uniform":
        soft[:, unsupported] = 1.0 / float(soft.shape[0])
    elif unsupported_mode == "value":
        if unsupported_value < 0:
            raise ValueError("unsupported_value must be >= 0")
        soft[:, unsupported] = float(unsupported_value)
    else:
        raise ValueError(f"Unknown unsupported_mode: {unsupported_mode}")

    return [soft[s].astype(np.float32, copy=False) for s in range(soft.shape[0])]


def separate_sources_with_soft_masks(
    signal,
    tdoas,
    fs,
    soft_masks,
    *,
    nperseg,
    noverlap,
    nfft,
):
    """
    Reconstruct one time-domain signal per source from a reference signal and soft TF masks.
    """
    from scipy.signal import stft, istft

    signal = np.asarray(signal, dtype=np.float32)
    if len(soft_masks) == 0:
        return [], None

    _, _, Zxx = stft(
        signal,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        boundary=None,
        padded=False,
    )

    separated_signals = []
    for sid, mask in enumerate(soft_masks):
        mask = np.asarray(mask, dtype=np.float32)
        if mask.shape != Zxx[0].shape:
            raise ValueError(
                f"Mask {sid} has shape {mask.shape}, but reference STFT has shape {Zxx.shape}"
            )

        # Get closest mic based on TDOA, and apply the mask to that mic's STFT.
        if tdoas is not None:
            tdoa = tdoas[sid]
            if tdoa < 0:
                mic_idx = 0
            else:
                mic_idx = 1
            Zxx_ref = Zxx[mic_idx]
        Z_masked = Zxx_ref * mask
        _, x_rec = istft(
            Z_masked,
            fs=fs,
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            input_onesided=True,
            boundary=False,
        )
        separated_signals.append(np.asarray(x_rec, dtype=np.float32))

    return separated_signals, Zxx

def _maad_roi_mask_from_signal(
        x,
        fs,
        nperseg,
        noverlap,
        dB_max=96,
        bin_std=8,
        bin_per=0.5,
        smooth_std=0.5,
        min_roi=25,
        max_roi=None,
):
    """
    Compute a scikit-maad ROI mask from one waveform.

    Returns
    -------
    roi_mask : bool array, shape (freq_bins, frames)
        True where pixels belong to selected ROIs.
    tn : ndarray
        Time vector returned by maad.sound.spectrogram.
    fn : ndarray
        Frequency vector returned by maad.sound.spectrogram.
    ext : tuple
        Extent returned by maad.sound.spectrogram.
    Sxx_db : ndarray
        Original dB spectrogram, useful for diagnostics.
    im_rois : ndarray
        Integer ROI label image returned by maad.rois.select_rois.
    df_rois : pandas.DataFrame
        ROI table returned by maad.rois.select_rois.
    """
    Sxx_power, tn, fn, ext = sound.spectrogram(
        x=x,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
    )

    Sxx_db = power2dB(Sxx_power) + dB_max

    Sxx_power_noNoise = sound.median_equalizer(
        Sxx=Sxx_power,
        display=False,
    )
    Sxx_db_noNoise = power2dB(Sxx_power_noNoise)

    Sxx_db_noNoise_smooth = sound.smooth(
        Sxx=Sxx_db_noNoise,
        std=smooth_std,
        display=False,
        savefig=None,
    )

    im_mask = rois.create_mask(
        im=Sxx_db_noNoise_smooth,
        mode_bin="relative",
        bin_std=bin_std,
        bin_per=bin_per,
        verbose=False,
        display=False,
    )

    im_rois, df_rois = rois.select_rois(
        im_bin=im_mask,
        min_roi=min_roi,
        max_roi=max_roi,
        display=False,
    )

    roi_mask = im_rois > 0
    return roi_mask, tn, fn, ext, Sxx_db, im_rois, df_rois


def build_maad_roi_valid_mask_from_signals(
        signals_win,
        fs,
        Omega_list,
        iu,
        ju,
        nfft_alg,
        hop_alg,
        nperseg_maad=1024,
        noverlap_maad=512,
        dB_max=96,
        bin_std=8,
        bin_per=0.5,
        smooth_std=0.5,
        min_roi=25,
        max_roi=None,
        pair_mode="min",
):
    """
    Build valid_mask[pair, band, alg_frame] using scikit-maad ROIs.

    scikit-maad ROIs are computed on a shorter visualization-like STFT grid
    and then projected onto the algorithmic sub-band/time grid used by the
    TDOA extractor.
    """
    n_pairs = len(iu)
    n_bands = len(Omega_list)
    n_frames_alg = 1 + max(0, (signals_win.shape[1] - nfft_alg) // hop_alg)
    valid_mask = np.zeros((n_pairs, n_bands, n_frames_alg), dtype=bool)

    roi_masks = []
    for m in range(signals_win.shape[0]):
        roi_mask_m, tn, fn, _, _, _, _ = _maad_roi_mask_from_signal(
            x=signals_win[m],
            fs=fs,
            nperseg=nperseg_maad,
            noverlap=noverlap_maad,
            dB_max=dB_max,
            bin_std=bin_std,
            bin_per=bin_per,
            smooth_std=smooth_std,
            min_roi=min_roi,
            max_roi=max_roi,
        )
        roi_masks.append(roi_mask_m)

    roi_masks = np.asarray(roi_masks, dtype=bool)

    # Map algorithmic frame centers to maad/STFT frame indices.
    maad_hop = nperseg_maad - noverlap_maad
    frame_centers_alg = np.arange(n_frames_alg) * hop_alg + (nfft_alg / 2.0)
    frame_idx_maad = np.rint((frame_centers_alg - (nperseg_maad / 2.0)) / maad_hop).astype(int)
    frame_idx_maad = np.clip(frame_idx_maad, 0, roi_masks.shape[2] - 1)

    # Map algorithmic frequency bins to maad frequency bins.
    freq_res_alg = fs / float(nfft_alg)
    freq_res_maad = fs / float(nperseg_maad)

    for p, (i, j) in enumerate(zip(iu, ju)):
        if pair_mode == "min":
            pair_roi_mask = roi_masks[int(i)] & roi_masks[int(j)]
        elif pair_mode == "max":
            pair_roi_mask = roi_masks[int(i)] | roi_masks[int(j)]
        elif pair_mode == "reference_i":
            pair_roi_mask = roi_masks[int(i)]
        elif pair_mode == "reference_j":
            pair_roi_mask = roi_masks[int(j)]
        else:
            raise ValueError(f"Unknown pair_mode: {pair_mode}")

        for b, omega_idx in enumerate(Omega_list):
            freqs_band = np.asarray(omega_idx, dtype=float) * freq_res_alg
            maad_freq_idx = np.rint(freqs_band / freq_res_maad).astype(int)
            maad_freq_idx = np.clip(maad_freq_idx, 0, pair_roi_mask.shape[0] - 1)
            maad_freq_idx = np.unique(maad_freq_idx)

            valid_mask[p, b, :] = np.any(
                pair_roi_mask[np.ix_(maad_freq_idx, frame_idx_maad)],
                axis=0,
            )

    return valid_mask