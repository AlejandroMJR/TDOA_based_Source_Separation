import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from association import peak_band_vector
from scipy.signal import stft, spectrogram


# ============================================================
# File / folder utilities
# ============================================================

def clear_folder(folder_path, pattern="*"):
    """
    Delete files inside `folder_path` (non-recursive).

    Parameters
    ----------
    folder_path : str
        Path to the directory to clear.
    pattern : str
        Glob pattern for which files to delete (default: '*').
        Examples: '*.png', '*.pdf'
    """
    if not os.path.isdir(folder_path):
        return

    files = glob.glob(os.path.join(folder_path, pattern))
    for file in files:
        if not os.path.isfile(file):
            continue
        try:
            os.remove(file)
        except Exception as e:
            print(f"Error deleting {file}: {e}")


def ensure_dir(folder_path):
    """Create folder if it does not exist."""
    os.makedirs(folder_path, exist_ok=True)


# ============================================================
# Feature utilities
# ============================================================
def build_cluster_color_map(sources, cmap_name="tab10"):
    """
    Returns cid2color: dict {cluster_id: rgba}
    """
    if not sources:
        return {}

    cmap = plt.get_cmap(cmap_name)
    n = len(sources)
    return {cid: cmap(cid % cmap.N) for cid in range(n)}


def build_peak_cluster_map(sources):
    """
    Build lookup (pair, peak_idx) -> cluster_id for coloring / post-processing.

    Parameters
    ----------
    sources : list of dict
        Output of associate_tdoa_peaks_by_band_cosine_constrained(...).
        Each dict has "members", and each member contains:
          - "pair": (i,j)
          - "peak_idx": int

    Returns
    -------
    peak2cid : dict
        Maps ((i,j), peak_idx) -> cluster_id
    """
    peak2cid = {}
    if not sources:
        return peak2cid

    for cid, src in enumerate(sources):
        for m in src.get("members", []):
            peak2cid[(tuple(m["pair"]), int(m["peak_idx"]))] = cid
    return peak2cid

def theoretical_tdoas(src_positions, mic_positions, c=343.0, fs=None):
    src_positions = np.asarray(src_positions)
    mic_positions = np.asarray(mic_positions)
    src_positions = src_positions.reshape(-1, src_positions.shape[-1])
    mic_positions = mic_positions.reshape(-1, mic_positions.shape[-1])

    dists = np.linalg.norm(src_positions[:, None, :] - mic_positions[None, :, :], axis=-1)
    tof = dists / c
    tdoa_seconds = tof[:, :, None] - tof[:, None, :]

    if fs is not None:
        return tdoa_seconds, tdoa_seconds * fs
    return tdoa_seconds, None


# ============================================================
# Geometry plots
# ============================================================

def set_plot_style(base_font=24):
    """Set consistent matplotlib style for plots."""
    plt.rcParams.update({
        "font.size": base_font,
        "axes.titlesize": base_font,
        "axes.labelsize": base_font,
        "xtick.labelsize": base_font - 2,
        "ytick.labelsize": base_font - 2,
        "legend.fontsize": base_font - 2,
        "axes.linewidth": 1.4,
    })


def savefig(fig, path_no_ext, *, save_pdf=True, save_png=False, dpi=300, close=True):
    """
    Save a matplotlib figure with consistent settings.
    """
    import os
    os.makedirs(os.path.dirname(path_no_ext), exist_ok=True)

    if save_pdf:
        fig.savefig(path_no_ext + ".pdf", bbox_inches="tight", pad_inches=0.02)
    if save_png:
        fig.savefig(path_no_ext + ".png", dpi=dpi, bbox_inches="tight", pad_inches=0.02)

    if close:
        plt.close(fig)

def plot_room(micPos, srcPos, ax=None,
              mic_label="Microphones", src_label="Sources",
              mic_color="green", src_color="black",
              mic_marker="o", src_marker="x",
              mic_size=100, src_size=100,
              show_legend=True,
              **scatter_kwargs):
    """
    Plot microphones and sources in a 2D room.


    Parameters
    ----------
    micPos : (M,2) array
        Microphone positions.
    srcPos : (S,2) array
        Source positions (can be empty with shape (0,2)).
    roomDims : float or (W,H)
        Room size. If float -> square [0,roomDims]x[0,roomDims].
    ax : matplotlib Axes or None
        If None, creates a new figure/axes.
    scatter_kwargs : dict
        Extra kwargs passed to ax.scatter.
    """
    micPos = np.asarray(micPos, dtype=float)
    srcPos = np.asarray(srcPos, dtype=float)

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    # Room bounds
    xlim = np.mean(micPos[:, 0]) * 2
    ylim = np.mean(micPos[:, 1]) * 2


    # Microphones
    ax.scatter(
        micPos[:, 0], micPos[:, 1],
        s=mic_size, marker=mic_marker, c=mic_color,
        linewidths=1.5,
        label=mic_label,
        **scatter_kwargs
    )

    # Sources (optional)
    if srcPos.size > 0:
        ax.scatter(
            srcPos[:, 0], srcPos[:, 1],
            s=src_size, marker=src_marker, c=src_color,
            linewidths=1.5,
            label=src_label,
            **scatter_kwargs
        )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal", adjustable="box")

    if show_legend:
        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), loc="best")

    return ax



def plot_tdoa_hyperbola(m0, m1, tdoa,
                        fs=None, c=343.0,
                        xlim=(0, 1), ylim=(0, 1),
                        n_points=400, ax=None,
                        color=None, linewidths=1.0, alpha=1.0,
                        **contour_kwargs):
    """
    Plot the 2D TDOA hyperbola for a microphone pair as a zero-level contour.

    Hyperbola definition:
        ||p - m0|| - ||p - m1|| = c * tau

    Parameters
    ----------
    m0, m1 : (2,) array-like
        Microphone positions [x,y] in meters.
    tdoa : float
        If fs is None -> seconds.
        If fs is given -> samples (converted to seconds).
    fs : float or None
        Sampling frequency.
    c : float
        Speed of sound (m/s).
    xlim, ylim : (min,max)
        Plot bounds in meters.
    n_points : int
        Grid resolution used for contouring.
    ax : matplotlib Axes or None
        Axis to plot on.
    color : any matplotlib color or None
        Can be a string ("C0") OR an RGBA array from a colormap.
    linewidths, alpha : float
        Contour style.
    contour_kwargs : dict
        Passed to ax.contour.
    """
    m0 = np.asarray(m0, dtype=float)
    m1 = np.asarray(m1, dtype=float)

    # Convert to seconds if needed
    tau = (float(tdoa) / float(fs)) if fs is not None else float(tdoa)
    delta_d = c * tau  # distance difference in meters

    xs = np.linspace(xlim[0], xlim[1], n_points)
    ys = np.linspace(ylim[0], ylim[1], n_points)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X, Y], axis=-1)

    d0 = np.linalg.norm(P - m0, axis=-1)
    d1 = np.linalg.norm(P - m1, axis=-1)
    F = d0 - d1 - delta_d

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))

    default_kwargs = dict(linewidths=linewidths, alpha=alpha)
    if color is not None:
        default_kwargs["colors"] = [color]
    default_kwargs.update(contour_kwargs)

    ax.contour(X, Y, F, levels=[0.0], **default_kwargs)
    return ax


# ============================================================
# Band-support histogram plots
# ============================================================

def plot_tdoa_peak_band_histograms_pairs(
    tdoas_hat_pairs,
    pair_left,
    pair_right,
    n_bands,
    band_freqs=None,
    out_dir="Figures",
    base_font=24,
    tick_step=15,
    sources=None,
    unassigned_color="0.75",
):
    """
    Plot band-support histograms for peaks from two microphone pairs (2 columns).

    Coloring
    --------
    If `sources` (association output) is provided:
      - peaks belonging to the same cluster are assigned the same color across pairs.
      - peaks not assigned to any cluster are plotted in `unassigned_color`.

    Expected structure
    ------------------
    tdoas_hat_pairs[(i,j)] is a dict with:
      - "peaks": list of peaks
    Each peak must contain "band_counts" or data usable by `peak_band_vector`.

    Returns
    -------
    fig, axes
    """
    ensure_dir(out_dir)

    def _get_peaks(pair):
        info = tdoas_hat_pairs.get(pair)
        if info is None:
            raise ValueError(f"Microphone pair {pair} not found in tdoas_hat_pairs.")
        return info.get("peaks", [])

    peaks_L = _get_peaks(pair_left)
    peaks_R = _get_peaks(pair_right)

    n_rows = max(len(peaks_L), len(peaks_R))
    if n_rows == 0:
        raise ValueError("No peaks found for the provided microphone pairs.")

    # x-axis
    x = np.arange(n_bands) if band_freqs is None else np.asarray(band_freqs)
    x_label = "Frequency zone index" if band_freqs is None else "Frequency (Hz)"
    bar_width = 1 if band_freqs is None else (x[1] - x[0] if len(x) > 1 else 1.0)

    # Local rcParams
    with plt.rc_context({
        "font.size": base_font,
        "axes.titlesize": base_font,
        "axes.labelsize": base_font,
        "xtick.labelsize": base_font - 2,
        "ytick.labelsize": base_font - 2,
        "legend.fontsize": base_font - 2,
        "axes.linewidth": 1.4,
    }):
        fig_w = 20
        fig_h = max(9, 3.6 * n_rows)
        fig, axes = plt.subplots(
            n_rows, 2,
            figsize=(fig_w, fig_h),
            sharex=True,
            sharey=True,
            constrained_layout=True,
        )
        if n_rows == 1:
            axes = np.array([axes])

        # Cluster coloring
        peak2cid = build_peak_cluster_map(sources) if sources is not None else {}
        cid2color = build_cluster_color_map(sources, cmap_name=("tab10" if len(sources or []) <= 10 else "tab20"))

        def color_for(pair, peak_idx):
            cid = peak2cid.get((tuple(pair), int(peak_idx)))
            if cid is None:
                return unassigned_color
            return cid2color[cid]

        def annotate_peak(ax, k):
            ax.text(
                0.72, 0.92, f"Peak {k}",
                transform=ax.transAxes,
                ha="left", va="top",
                fontsize=base_font,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=2.5),
            )

        pairs = [pair_left, pair_right]
        peaks_all = [peaks_L, peaks_R]

        for k in range(n_rows):
            for col in range(2):
                ax = axes[k, col]
                pair = pairs[col]
                peaks = peaks_all[col]

                if k >= len(peaks):
                    ax.axis("off")
                    continue

                vec = peak_band_vector(peaks[k], n_bands)
                ax.bar(x, vec, width=bar_width, color=color_for(pair, k), linewidth=0)
                annotate_peak(ax, k)
                ax.grid(alpha=0.25, linewidth=1.0)

        # Column titles
        axes[0, 0].set_title(f"Pair {pair_left}")
        axes[0, 1].set_title(f"Pair {pair_right}")

        # x labels only at bottom row
        for c in range(2):
            axes[-1, c].set_xlabel(x_label)

        # Reduce x tick clutter for band indices
        if band_freqs is None:
            ticks = np.arange(0, n_bands, tick_step)
            for c in range(2):
                axes[-1, c].set_xticks(ticks)

    return fig

def plot_tdoa_peak_band_histograms_pairs_windowed(
    tdoas_hat_pairs_by_window,
    sources,
    win_idx,
    pair_left=(0, 1),
    pair_right=(1, 0),
    n_bands=None,
    base_font=24,
    tick_step=15,
):
    """
    Plot pair-band peak support for one local history window.

    This wrapper is for the two-microphone separation case, where the pipeline
    uses two reciprocal pair entries, e.g. (0,1) and (1,0). In the windowed
    pipeline, source members may use pair keys like (0,1,win_idx) for TF-map
    projection. This function converts them back to plain pair keys before
    calling plot_tdoa_peak_band_histograms_pairs().
    """
    if win_idx not in tdoas_hat_pairs_by_window:
        return None

    tdoas_hat_pairs_win = tdoas_hat_pairs_by_window[win_idx]
    if len(tdoas_hat_pairs_win) == 0:
        return None

    pair_left = tuple(pair_left[:2])
    pair_right = tuple(pair_right[:2])

    # Require at least one of the requested pairs. For the normal two-pair
    # separation visualization, both should be present.
    if pair_left not in tdoas_hat_pairs_win and pair_right not in tdoas_hat_pairs_win:
        return None

    sources_win = []
    for src in sources:
        if src.get("history_window_idx", None) != win_idx:
            continue

        src_copy = dict(src)
        members_copy = []

        for m in src.get("members", []):
            if "pair" not in m:
                continue

            plain_pair = tuple(m["pair"][:2])

            # Keep only members belonging to the two pairs being plotted.
            if plain_pair not in (pair_left, pair_right):
                continue

            m_copy = dict(m)
            m_copy["pair"] = plain_pair
            members_copy.append(m_copy)

        # Keep the source only if it contributes to at least one plotted pair.
        if len(members_copy) == 0:
            continue

        src_copy["members"] = members_copy
        sources_win.append(src_copy)

    return plot_tdoa_peak_band_histograms_pairs(
        tdoas_hat_pairs_win,
        pair_left=pair_left,
        pair_right=pair_right,
        n_bands=n_bands,
        sources=sources_win,
        base_font=base_font,
        tick_step=tick_step,
    )


# ============================================================
# Hyperbola plots
# ============================================================

def plot_sources_hyperbolas(
    sources,
    mic_positions,
    fs,
    env_size,
    ax=None,
    c=343.0,
    alpha=0.8,
    linewidth=1.0,
    show_legend=True,
):
    """
    Plot hyperbolas for each associated source hypothesis (one color per hypothesis).

    Parameters
    ----------
    sources : list of dict
        Association output. Each source has "members".
        Each member must have:
          - "pair": (i,j)
          - "tau": TDOA in samples
    mic_positions : (M,2)
    fs : float
    env_size : float
    """
    mic_positions = np.asarray(mic_positions, dtype=float)

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 10))

    colors = build_cluster_color_map(sources, cmap_name=("tab10" if len(sources) <= 10 else "tab20"))

    for s_idx, src in enumerate(sources):
        col = colors[s_idx]

        for member in src.get("members", []):
            i, j = member["pair"]
            tau = member["tau"]

            plot_tdoa_hyperbola(
                m0=mic_positions[i],
                m1=mic_positions[j],
                tdoa=tau,
                fs=fs,
                c=c,
                ax=ax,
                color=col,
                linewidths=linewidth,
                alpha=alpha,
            )

        ax.plot([], [], color=col, label=rf"$\mathcal{{A}}_{{{s_idx+1}}}$")

    ax.set_title("Hyperbolas grouped by associated source")
    ax.set_xlim(0, env_size)
    ax.set_ylim(0, env_size)
    ax.set_aspect("equal")

    if show_legend:
        ax.legend(loc="best")

    return ax


def plot_truth_vs_estimates(micPos, srcPos, estPos, ax=None):
    """
    Plot microphones, true sources, and estimated sources.
    """
    micPos = np.asarray(micPos, float)
    estPos = np.asarray(estPos, float)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))

    if srcPos is None:
        plot_room(micPos, np.zeros((0, 2)), ax=ax)
    else:
        plot_room(micPos, srcPos, ax=ax)

    if estPos.size > 0:
        colors = plt.cm.tab10(np.linspace(0, 1, len(estPos)))
        ax.scatter(
            estPos[:, 0], estPos[:, 1],
            s=120,
            marker="o",
            linewidths=2,
            alpha=0.6,
            color=colors,
            label="Estimated sources",
        )

    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), loc="best")

    ax.set_title("True and estimated sources")
    return ax


def plot_all_pairs_hyperbolas(
    tdoas_hat_pairs,
    micPos,
    fs,
    srcPos=None,
    ax=None,
    c=343.0,
    alpha=0.35,
    linewidth=1.0,
    color_by="none",
    max_hyperbolas=None,
):
    """
    Plot hyperbolas for all pairs and all estimated TDOA peaks.

    Expected structure
    ------------------
    tdoas_hat_pairs[(i,j)] contains:
      - "tdoas": list/array of TDOA peaks (in samples)

    Parameters
    ----------
    color_by : "pair" or "none"
        If "pair", each mic pair uses a different color.
    max_hyperbolas : int or None
        If set, stops plotting after this many hyperbolas.
    """
    micPos = np.asarray(micPos, float)

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 10))

    # Plot microphones and (optionally) true sources
    if srcPos is None:
        plot_room(micPos, np.zeros((0, 2)), ax=ax)
    else:
        plot_room(micPos, srcPos, ax=ax)

    pair_keys = list(tdoas_hat_pairs.keys())
    if color_by == "pair":
        cols = plt.cm.tab10(np.linspace(0, 1, max(len(pair_keys), 1)))
    else:
        cols = [None] * len(pair_keys)

    count = 0
    for idx, (pair, info) in enumerate(tdoas_hat_pairs.items()):
        i, j = pair
        taus = np.asarray(
            info.get("peak_taus", info.get("tdoas", [])),
            dtype=float
        )
        if taus.size == 0:
            continue

        for tau in taus:
            plot_tdoa_hyperbola(
                m0=micPos[i],
                m1=micPos[j],
                tdoa=tau,
                fs=fs,
                c=c,
                ax=ax,
                color=(cols[idx] if color_by == "pair" else None),
                linewidths=linewidth,
                alpha=alpha,
            )
            count += 1
            if max_hyperbolas is not None and count >= int(max_hyperbolas):
                ax.set_title(f"Hyperbolas (stopped at {max_hyperbolas})")
                return ax

    ax.set_title("All hyperbolas from all pairs (all estimated TDOA peaks)")
    return ax

def plot_reference_spectrogram(
    signals,
    fs,
    mic_idx=0,
    t_start=0.0,
    t_end=None,
    nperseg=1024,
    noverlap=None,
    nfft=None,
    db_floor=80.0,
    fmax=None,
    ax=None,
    title=None,
    cmap="gray_r",
):
    """
    Plot a standard spectrogram for one recorder over a chosen time interval.

    Parameters
    ----------
    signals : ndarray, shape (n_mics, n_samples)
    fs : float
    mic_idx : int
        Recorder / microphone index to plot.
    t_start, t_end : float
        Time interval in seconds.
    nperseg : int
        STFT window length.
    noverlap : int or None
        Overlap between windows. If None, uses nperseg // 2.
    nfft : int or None
        FFT size. If None, uses nperseg.
    db_floor : float
        Dynamic range shown in dB below peak.
    ax : matplotlib Axes or None
    title : str or None
    cmap : str

    Returns
    -------
    fig, ax
    """
    x = np.asarray(signals[mic_idx], dtype=float)

    if noverlap is None:
        noverlap = nperseg // 2
    if nfft is None:
        nfft = nperseg

    n_samples = len(x)

    s0 = max(0, int(round(t_start * fs)))
    s1 = n_samples if t_end is None else min(n_samples, int(round(t_end * fs)))

    if s1 <= s0:
        raise ValueError("Chosen interval is empty.")

    x_seg = x[s0:s1]

    freqs, times, Zxx = stft(
        x_seg,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        boundary=None,
        padded=False,
    )

    S = np.abs(Zxx)
    S_db = 20 * np.log10(S + 1e-12)
    S_db -= S_db.max()
    S_db = np.maximum(S_db, -db_floor)

    if fmax is not None:
        keep_f = freqs <= fmax
        freqs = freqs[keep_f]
        S_db = S_db[keep_f, :]

    times = times + t_start  # shift back to global time axis

    if ax is None:
        fig, ax = plt.subplots(figsize=(14, 6))
    else:
        fig = ax.figure

    ax.imshow(
        S_db,
        origin="lower",
        aspect="auto",
        extent=[times[0], times[-1], freqs[0], freqs[-1]],
        cmap=cmap,
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(
        title or f"Recorder {mic_idx} spectrogram (nperseg={nperseg}, nfft={nfft})"
    )

    return fig, ax


def plot_highres_spectrogram_with_projected_clusters(
    signals,
    fs,
    mic_idx,
    cid2color,
    projected_maps,
    t_start=0.0,
    t_end=None,
    nperseg=1024,
    noverlap=None,
    nfft=None,
    alpha=0.5,
    db_floor=80.0,
    fmax=None,
    title="High-resolution spectrogram with projected source regions",
    cmap="gray_r",
):
    """
    Plot a high-resolution spectrogram and overlay projected cluster colors.
    """
    x = np.asarray(signals[mic_idx], dtype=float)

    if noverlap is None:
        noverlap = nperseg // 2
    if nfft is None:
        nfft = nperseg

    n_samples = len(x)
    s0 = max(0, int(round(t_start * fs)))
    s1 = n_samples if t_end is None else min(n_samples, int(round(t_end * fs)))

    if s1 <= s0:
        raise ValueError("Chosen interval is empty.")

    x_seg = x[s0:s1]

    freqs, times, Zxx = stft(
        x_seg,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        boundary=None,
        padded=False,
    )

    S = np.abs(Zxx)
    S_db = 20 * np.log10(S + 1e-12)
    S_db -= S_db.max()
    S_db = np.maximum(S_db, -db_floor)

    if fmax is not None:
        keep_f = freqs <= fmax
        freqs = freqs[keep_f]
        S_db = S_db[keep_f, :]

    times = times + t_start

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.imshow(
        S_db,
        origin="lower",
        aspect="auto",
        extent=[times[0], times[-1], freqs[0], freqs[-1]],
        cmap=cmap,
    )

    n_freq_vis, n_frames_vis = S_db.shape
    if fmax is not None:
        projected_maps = [pm[:n_freq_vis, :] for pm in projected_maps]

    for cid, freq_map in enumerate(projected_maps):
        if freq_map.shape != (n_freq_vis, n_frames_vis):
            raise ValueError(
                f"Projected map for cluster {cid} has shape {freq_map.shape}, "
                f"expected {(n_freq_vis, n_frames_vis)}"
            )

        if np.max(freq_map) <= 0:
            continue

        freq_map = freq_map / (np.max(freq_map) + 1e-12)

        rgba = np.zeros((n_freq_vis, n_frames_vis, 4), dtype=float)
        rgba[..., :3] = cid2color[cid][:3]
        rgba[..., 3] = alpha * freq_map

        ax.imshow(
            rgba,
            origin="lower",
            aspect="auto",
            extent=[times[0], times[-1], freqs[0], freqs[-1]],
        )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(title)

    return fig, ax, freqs, times, Zxx

def project_source_maps_to_visual_grid(
    source_maps,
    Omega_list_alg,
    fs,
    nfft_alg,
    hop_alg,
    n_frames_alg,
    nfft_vis,
    hop_vis,
    n_frames_vis,
):
    """
    Project source maps from the algorithm TF grid to a high-resolution
    visualization TF grid.

    Parameters
    ----------
    source_maps : list of arrays
        Each entry has shape (n_bands_alg, n_frames_alg).
    Omega_list_alg : list
        Algorithm band definition. Omega_list_alg[b] contains FFT-bin indices
        in the algorithm STFT corresponding to band b.
    fs : float
        Sampling rate.
    nfft_alg : int
        FFT size of the algorithm STFT.
    hop_alg : int
        Hop size of the algorithm STFT.
    n_frames_alg : int
        Number of algorithm STFT frames.
    nfft_vis : int
        FFT size of the visualization STFT.
    hop_vis : int
        Hop size of the visualization STFT.
    n_frames_vis : int
        Number of visualization STFT frames.

    Returns
    -------
    projected_maps : list of arrays
        Each entry has shape (n_freq_vis, n_frames_vis).
    """
    n_freq_vis = nfft_vis // 2 + 1
    projected_maps = []

    # Frequencies of the algorithm FFT bins
    freqs_alg = np.arange(nfft_alg // 2 + 1) * fs / nfft_alg
    freqs_vis = np.arange(n_freq_vis) * fs / nfft_vis

    # Times of the frame centers
    times_alg = np.arange(n_frames_alg) * hop_alg / fs
    times_vis = np.arange(n_frames_vis) * hop_vis / fs

    # For each band, estimate its frequency span
    band_ranges_hz = []
    for Omega_idx in Omega_list_alg:
        Omega_idx = np.asarray(Omega_idx, dtype=int)
        if Omega_idx.size == 0:
            band_ranges_hz.append((None, None))
            continue
        fmin = freqs_alg[Omega_idx.min()]
        fmax = freqs_alg[Omega_idx.max()]
        band_ranges_hz.append((fmin, fmax))

    for band_map in source_maps:
        n_bands_alg, _ = band_map.shape

        # --------
        # 1) time interpolation: (n_bands_alg, n_frames_alg) -> (n_bands_alg, n_frames_vis)
        # --------
        band_time_interp = np.zeros((n_bands_alg, n_frames_vis), dtype=float)

        for b in range(n_bands_alg):
            y = band_map[b]
            if np.all(y == 0):
                continue

            band_time_interp[b] = np.interp(
                times_vis,
                times_alg,
                y,
                left=0.0,
                right=0.0,
            )

        # --------
        # 2) frequency expansion: band axis -> high-res FFT bins
        # --------
        freq_map_vis = np.zeros((n_freq_vis, n_frames_vis), dtype=float)

        for b in range(n_bands_alg):
            fmin, fmax = band_ranges_hz[b]
            if fmin is None:
                continue

            freq_mask = (freqs_vis >= fmin) & (freqs_vis <= fmax)
            if not np.any(freq_mask):
                continue

            freq_map_vis[freq_mask, :] = np.maximum(
                freq_map_vis[freq_mask, :],
                band_time_interp[b][None, :]
            )

        projected_maps.append(freq_map_vis)

    return projected_maps

def build_source_tf_maps(
    sources,
    tdoas_hat_pairs,
    n_bands,
    n_frames,
):
    """
    Build TF support map per source cluster.
    Returns list of (n_bands, n_frames) arrays.
    """
    source_maps = []

    for src in sources:

        tf_map = np.zeros((n_bands, n_frames), dtype=float)

        for m in src["members"]:

            pair = tuple(m["pair"])
            peak_idx = int(m["peak_idx"])

            peak = tdoas_hat_pairs[pair]["peaks"][peak_idx]

            # tf_cells = [(band, frame), ...]
            for b, t in peak.get("tf_cells", []):
                tf_map[b, t] += 1

        if tf_map.max() > 0:
            tf_map /= tf_map.max()

        source_maps.append(tf_map)

    return source_maps

def build_tdoa_color_map(sources, max_tdoa, cmap_name="rainbow"):
    if not sources:
        return {}, np.array([]), None, None
    source_taus = []
    for src in sources:
        members = src.get("members", [])
        if len(members) == 0:
            source_taus.append(0.0)
            continue
        # Use the first member TDOA by default
        tau = float(members[0].get("tau", 0.0))
        source_taus.append(tau)
    source_taus = np.asarray(source_taus, dtype=float)
    norm = plt.Normalize(vmin=-float(max_tdoa), vmax=float(max_tdoa))
    cmap = plt.get_cmap(cmap_name)
    cid2color = {
        cid: cmap(norm(source_taus[cid]))
        for cid in range(len(source_taus))
    }
    return cid2color, source_taus, norm, cmap


def add_tdoa_colorbar(fig, ax, norm, cmap, label="Mean source TDOA (samples)", pad=0.015, fraction=0.035):
    if norm is None or cmap is None:
        return None

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=pad, fraction=fraction)
    cbar.set_label(label)
    return cbar

def gps_to_local(coords):
    lat0 = coords[:,0].mean()
    lon0 = coords[:,1].mean()

    R = 6371000
    lat = np.deg2rad(coords[:,0])
    lon = np.deg2rad(coords[:,1])
    lat0 = np.deg2rad(lat0)
    lon0 = np.deg2rad(lon0)

    x = (lon - lon0) * np.cos(lat0) * R
    y = (lat - lat0) * R

    return np.c_[x, y]

def plot_valid_mask_on_reference_spectrogram(
    signal_ref,
    fs,
    valid_mask,
    band_ranges_hz,
    mask_times,
    nperseg=1024,
    noverlap=512,
    nfft=1024,
    alpha=0.35,
    fmax=None,
):

    f, t, S = spectrogram(
        signal_ref,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        mode="magnitude",
    )

    S_db = 20 * np.log10(S + 1e-12)

    if fmax is not None:
        keep_f = f <= fmax
        f = f[keep_f]
        S_db = S_db[keep_f, :]

    nF, nT = S_db.shape
    nB, nTm = valid_mask.shape

    mask_full = np.zeros((nF, nTm), dtype=float)

    for b, (f_low, f_high) in enumerate(band_ranges_hz[:nB]):
        freq_idx = (f >= f_low) & (f < f_high)
        mask_full[freq_idx, :] = valid_mask[b][None, :]

    fig, ax = plt.subplots(figsize=(14, 6))

    ax.imshow(
        S_db,
        origin="lower",
        aspect="auto",
        extent=[t[0], t[-1], f[0], f[-1]],
        cmap="gray_r",
    )

    overlay = np.ma.masked_where(mask_full <= 0, mask_full)

    ax.imshow(
        overlay,
        origin="lower",
        aspect="auto",
        extent=[mask_times[0], mask_times[-1], f[0], f[-1]],
        alpha=alpha,
        cmap="autumn",
        interpolation="nearest",
    )

    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Frequency [Hz]")
    ax.set_title("Valid mask over reference spectrogram")
    plt.tight_layout()
    plt.show()

    return fig, ax