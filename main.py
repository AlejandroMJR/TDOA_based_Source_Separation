import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft
from TDOA_extraction import (
    build_frequency_bands,
    extract_subband_tdoas_gccpairs,
    smooth_tdoa_histogram_gaussian_fast,
    matching_pursuit_tdoa_maxSources,
    extract_subband_tdoas_windowed_search,
    omega_list_to_hz_ranges,
    build_pair_band_reliability_mask,
    matching_pursuit_tdoa
)
from association import (
    associate_tdoa_peaks_by_band_cosine_constrained,
    attach_band_info_to_peaks_fast,
    attach_timefreq_info_to_peaks
)
from simulate_signals import _simulate, _simulate_moving_freefield
from utils import (
    theoretical_tdoas,
    plot_truth_vs_estimates,
    plot_all_pairs_hyperbolas,
    plot_sources_hyperbolas,
    plot_tdoa_peak_band_histograms_pairs,
    savefig,
    set_plot_style,
    clear_folder,
    plot_reference_spectrogram,
    plot_highres_spectrogram_with_projected_clusters,
    build_cluster_color_map,
    build_source_tf_maps,
    project_source_maps_to_visual_grid,
    gps_to_local,
    build_tdoa_color_map,
    add_tdoa_colorbar,
    plot_tdoa_peak_band_histograms_pairs_windowed
)
import librosa
from scipy.signal import butter, filtfilt
import noisereduce as nr


# =============================================================================
# Main
# =============================================================================

def main(args):
    t0 = time.time()

    # -----------------------------
    # High-level flags / settings
    # -----------------------------

    make_plots = bool(args.make_plots)
    fig_dir = args.fig_dir
    if args.clean_figures:
        clear_folder(fig_dir)

    if make_plots:
        set_plot_style(base_font=args.base_font)

    # -----------------------------
    # Simulate signals
    # -----------------------------
    np.random.seed(args.seed)
    if args.moving_sources:
        fs, micPos, signals, src_start_pos, src_end_pos, trajectories = _simulate_moving_freefield(
            nMics=args.nMics,
            environmentSize=args.environmentSize,
            nSources=args.nSources,
            noisePower=args.noisePower,
            sourcePower=args.sourcePower,
            fs=args.fs,
            max_duration=args.sim_duration,
            min_travel=args.min_travel,
        )

        # For plotting/localization diagnostics, use the initial source positions
        # as srcPos. For moving-source evaluation, compare against trajectories
        # or window-wise ground truth instead of this static srcPos.
        srcPos = src_start_pos
    else:
        fs, micPos, signals, srcPos = _simulate(
            nMics=args.nMics,
            environmentSize=args.environmentSize,
            nSources=args.nSources,
            noisePower=args.noisePower,
            sourcePower=args.sourcePower,
            max_duration=args.sim_duration
        )

    # Filter signals if desired
    if args.denoise:
        signals = nr.reduce_noise(y=signals, sr=fs)
    if args.lowfreq:
        nyquist = fs / 2
        lowcut = args.lowfreq
        order = 4
        low = lowcut / nyquist

        # Design Butterworth bandpass filter
        b, a = butter(order, low, btype='highpass')

        # Apply filter (filtfilt for zero-phase filtering)
        if signals.ndim == 1:
            signals = filtfilt(b, a, signals)
        else:
            signals = filtfilt(b, a, signals, axis=1)
    if args.highfreq:
        nyquist = fs / 2
        highcut = args.highfreq
        order = 4
        high = highcut / nyquist

        # Design Butterworth bandpass filter
        b, a = butter(order, high, btype='lowpass')

        # Apply filter (filtfilt for zero-phase filtering)
        if signals.ndim == 1:
            signals = filtfilt(b, a, signals)
        else:
            signals = filtfilt(b, a, signals, axis=1)

    # -----------------------------
    # Plot reference spectrogram
    # -----------------------------
    mic_ref = 0
    nperseg_vis = 1024
    noverlap_vis = nperseg_vis // 2
    nfft_vis = nperseg_vis
    if make_plots:
        fig, ax = plot_reference_spectrogram(
            signals=signals,
            fs=fs,
            mic_idx=mic_ref,
            t_start=0.0,
            t_end=signals.shape[1] / fs,
            nperseg=nperseg_vis,
            noverlap=noverlap_vis,
            nfft=nfft_vis,
            title="Recorder 0 reference spectrogram (1024)",
        )

        savefig(fig, f"{fig_dir}/spectrogram_reference_1024",
                save_pdf=True, save_png=False, close=not args.show_plots)

        if args.show_plots:
            plt.show()

    c = 343.0  # speed of sound [m/s]

    # -----------------------------
    # Build mic pairs
    # -----------------------------
    iu = np.array([0,1], dtype=int)
    ju = np.array([1,0], dtype=int)
    n_pairs = iu.size

    pair_dists = np.linalg.norm(micPos[iu] - micPos[ju], axis=1)
    pair_max_tdoa = np.ceil((pair_dists / c) * fs).astype(int)

    # -----------------------------
    # STFT parameters
    # -----------------------------
    # frameSize = pair_max_tdoa[0] * 2
    frameSize = 2048 * 2
    timeOverlap = frameSize // 2
    nfft = frameSize
    hop = frameSize - timeOverlap

    # Total frames in the selected analysis segment.
    n_frames_total = 1 + max(0, (signals.shape[1]) // hop)

    # Number of frames used to build each local TDOA histogram.
    # This is intentionally independent from the selected signal duration.
    history = args.historyTime
    B_hist = int(np.floor((fs * history ) / hop))
    B_hist = max(1, min(B_hist, n_frames_total))

    # Overlap between consecutive local history windows.
    history_overlap = float(getattr(args, "historyOverlap", 0.0))
    history_overlap = float(np.clip(history_overlap, 0.0, 0.99))
    hist_stride = max(1, int(round(B_hist * (1.0 - history_overlap))))

    # Local history windows over the full selected analysis segment.
    # With historyTime=3s and historyOverlap=0.5, this gives approximately:
    # 0-3s, 1.5-4.5s, 3-6s, ...
    history_windows = []
    for w0 in range(0, n_frames_total, hist_stride):
        w1 = w0 + B_hist
        if w1 > n_frames_total:
            break
        history_windows.append((w0, w1))

    if len(history_windows) == 0:
        history_windows = [(0, n_frames_total)]

    # Extraction should run over the full selected analysis segment.
    # Histogram construction below selects one local history window at a time.
    B_extract = None

    print(f"Analysis duration: {signals.shape[1] / fs:.2f}s")
    print(f"Histogram history: {args.historyTime:.2f}s -> {B_hist} STFT frames")
    print(f"History overlap: {history_overlap:.2f} -> stride {hist_stride} STFT frames")
    print(f"Local history windows: {len(history_windows)}")

    # -----------------------------
    # Sub-band regions
    # -----------------------------
    Omega_size_hz = args.Omega_size
    # fmax = fs // 2
    freqOverlap = Omega_size_hz // 2

    freqs_hz, _, Omega_list = build_frequency_bands(
        fs=fs,
        nfft=nfft,
        fmin=args.lowfreq if args.lowfreq else 0,
        fmax=args.highfreq if args.highfreq else fs / 2,
        omega_size_hz=Omega_size_hz,
        overlap_hz=freqOverlap,
    )
    Omega_list = Omega_list[:-1]  # remove last incomplete band
    n_bands = len(Omega_list)

    # Precompute band weights W[b, f] (Windowing in frequency for each band)
    F_full = (nfft // 2) + 1
    W = np.full((n_bands, F_full), 1e-4, dtype=np.float32)
    for b_idx, Omega_idx in enumerate(Omega_list):
        w_band = np.hanning(len(Omega_idx)).astype(np.float32)
        w_band /= (w_band.max() + 1e-12)
        W[b_idx, Omega_idx] = w_band

    # -----------------------------
    # STFT
    # -----------------------------
    _, _, signalsSTFT = stft(
        signals,
        nperseg=frameSize,
        noverlap=timeOverlap,
        nfft=nfft,
        axis=1,
    )

    valid_mask = build_pair_band_reliability_mask(
        signalsSTFT,
        W,
        iu,
        ju,
        pair_mode="min",
        energy_threshold_mode="percentile",
        energy_percentile=20.0,
        coherence_threshold_mode="percentile",
        coherence_percentile=0.0,
        combine_mode="and",
    )

    # -----------------------------
    # Matching pursuit parameters (in samples)
    # -----------------------------
    Qn = 2 * pair_max_tdoa / 40  # Source peak-finder Atom
    Qw = 2 * pair_max_tdoa / 20  # Source peak-contribution Atom
    Qn = np.array(Qn, dtype=int)
    Qw = np.array(Qw, dtype=int)

    # -----------------------------
    # Extract local (sub-band) tau observations
    # -----------------------------
    band_ranges_hz = omega_list_to_hz_ranges(Omega_list, fs=fs, nfft=nfft)
    obs_tau, obs_band, obs_frame, lags = extract_subband_tdoas_windowed_search(
        signals=signals,
        fs=fs,
        band_ranges_hz=band_ranges_hz,
        iu=iu,
        ju=ju,
        pair_max_tdoa=pair_max_tdoa,
        frameSize=frameSize,
        hop=hop,
        B=B_extract,
        valid_mask=valid_mask,
        taper_hz=0.0,
        normalize=True,
        abs_val=True,
    )
    # obs_tau, obs_band, obs_frame, lags = extract_subband_tdoas_gccpairs(
    #     signalsSTFT=signalsSTFT,
    #     W=W,
    #     iu=iu,
    #     ju=ju,
    #     maxTDOA=pair_max_tdoa[0],
    #     nfft=nfft,
    #     frameSize=frameSize,
    #     B=B_extract,
    #     beta=0.0,
    #     weighting="beta",
    #     normalize_lag_overlap=True,
    #     abs_val=True,
    # )
    # -----------------------------
    # Per-pair: smooth histogram -> MP peaks -> attach band support
    # -----------------------------
    tdoas_hat_pairs = {}
    tdoas_hat_pairs_by_window = {win_idx: {} for win_idx in range(len(history_windows))}

    for p in range(n_pairs):
        i, j = int(iu[p]), int(ju[p])
        if len(obs_tau[p]) == 0:
            continue

        tau_obs_all = np.asarray(obs_tau[p], dtype=np.float32)
        bands_all = np.asarray(obs_band[p], dtype=np.int16)
        frames_all = np.asarray(obs_frame[p], dtype=np.int32)

        L_hist = pair_max_tdoa[p] * 2 + 1
        t_min = -pair_max_tdoa[p]
        t_max = pair_max_tdoa[p]
        sigma_tau = Qw[p] / 10.0

        first_hist = None
        first_bins = None
        all_peak_taus = []
        all_peaks = []

        for win_idx, (w0, w1) in enumerate(history_windows):
            # Build one local histogram from this history window only.
            hist_keep = (frames_all >= w0) & (frames_all < w1)
            if not np.any(hist_keep):
                continue

            tau_obs = tau_obs_all[hist_keep]
            bands = bands_all[hist_keep]
            frames = frames_all[hist_keep]

            hist_ij, bins_ij = smooth_tdoa_histogram_gaussian_fast(
                tau_obs=tau_obs,
                L=L_hist,
                t_min=t_min,
                t_max=t_max,
                sigma_tau=sigma_tau,
            )
            hist_ij = hist_ij / (hist_ij.max() + 1e-12)
            hist_ij = hist_ij - np.median(hist_ij)

            peak_taus, betas, residual, _ = matching_pursuit_tdoa(
                y=hist_ij,
                L=L_hist,
                QN=Qn[p],
                QW=Qw[p],
                t_min=t_min,
                t_max=t_max,
                verbose=False,
            )

            if peak_taus.size == 0:
                continue

            peaks = attach_timefreq_info_to_peaks(
                tau_obs=tau_obs,
                bands=bands,
                frames=frames,
                peak_taus=peak_taus,
                tol_tau=max(1, Qn[p] // 4),
                n_bands=n_bands,
                n_frames=signalsSTFT.shape[-1],
            )

            for peak in peaks:
                peak["history_window_idx"] = int(win_idx)
                peak["history_frame_start"] = int(w0)
                peak["history_frame_end"] = int(w1)

            tdoas_hat_pairs_by_window[win_idx][(i, j)] = dict(
                peak_taus=peak_taus,
                peaks=peaks,
                hist=hist_ij,
                bins=bins_ij,
            )

            all_peak_taus.extend([float(x) for x in peak_taus])
            all_peaks.extend(peaks)

            if first_hist is None:
                first_hist = hist_ij
                first_bins = bins_ij

            if make_plots and args.save_pair_histograms:
                fig = plt.figure(figsize=(15, 10))
                plt.subplots_adjust(bottom=0.15, left=0.18)

                plt.plot(bins_ij, hist_ij, label=f"Pair ({i},{j})")

                if peak_taus.size > 0:
                    plt.stem(
                        peak_taus,
                        betas,
                        linefmt="r-",
                        markerfmt="ro",
                        basefmt=" ",
                        label="MP peaks",
                    )
                t0_win = w0 * hop / fs
                t1_win = w1 * hop / fs
                plt.title(f"TDOA histogram + MP peaks - Pair ({i},{j}) - {t0_win:.2f}s to {t1_win:.2f}s")
                plt.xlabel("TDOA lag (samples)")
                plt.ylabel("Normalized count")
                plt.legend()

                savefig(fig, f"{fig_dir}/tdoa_hist_pair_{i}_{j}_window_{win_idx:03d}",
                        save_pdf=True, save_png=False, close=not args.show_plots)

                if args.show_plots:
                    plt.show()

        if len(all_peaks) == 0:
            continue

        # Diagnostic/global container only. Association below uses the per-window container.
        tdoas_hat_pairs[(i, j)] = dict(
            peak_taus=np.asarray(all_peak_taus, dtype=np.float32),
            peaks=all_peaks,
            hist=first_hist,
            bins=first_bins,
        )

    # -----------------------------
    # Association
    # -----------------------------
    sources = []
    # For projection, each (pair, window) must be a unique key. Otherwise sources
    # from later windows refer back to the same pair key (0,1), and
    # build_source_tf_maps can accidentally use the wrong peak support.
    tdoas_hat_pairs_projected = {}

    for win_idx, tdoas_hat_pairs_win in tdoas_hat_pairs_by_window.items():
        if len(tdoas_hat_pairs_win) == 0:
            continue

        # Register unique pair-window keys for this local association result.
        pair_key_map = {}
        for pair_key, pair_data in tdoas_hat_pairs_win.items():
            pair_key_win = (int(pair_key[0]), int(pair_key[1]), int(win_idx))
            pair_key_map[pair_key] = pair_key_win
            tdoas_hat_pairs_projected[pair_key_win] = pair_data

        sources_win = associate_tdoa_peaks_by_band_cosine_constrained(
            tdoas_hat_pairs_win,
            n_bands=n_bands,
            cosine_thresh=args.cosine_thresh,
            min_tdoas_per_source=args.min_tdoas_per_source,
            max_sources=None,
        )

        for src in sources_win:
            src["history_window_idx"] = int(win_idx)
            if win_idx < len(history_windows):
                src["history_frame_start"] = int(history_windows[win_idx][0])
                src["history_frame_end"] = int(history_windows[win_idx][1])

            # Rewrite member pair keys to unique (i, j, window) keys so the TF
            # projection can retrieve the correct local-window peak support.
            for member in src.get("members", []):
                old_pair = member.get("pair")
                if old_pair in pair_key_map:
                    member["pair"] = pair_key_map[old_pair]

            sources.append(src)

    if make_plots and args.plot_projected_clusters:
        # Use fixed color limits based on the physically possible lag range.
        # This keeps colors consistent across different local history windows.
        color_tdoa_max = int(np.max(pair_max_tdoa))

        # cid2color, source_taus, tdoa_norm, tdoa_cmap = build_tdoa_color_map(
        #     sources,
        #     max_tdoa=color_tdoa_max,
        #     cmap_name="rainbow",
        # )
        cid2color = build_cluster_color_map(sources)
        source_maps = build_source_tf_maps(
            sources,
            tdoas_hat_pairs_projected,
            n_bands,
            signalsSTFT.shape[-1],
        )

        hop_vis = nperseg_vis - noverlap_vis
        t_start = 0.0
        t_end = signals.shape[1] / fs

        _, times_vis_tmp, _ = stft(
            signals[0],
            fs=fs,
            nperseg=nperseg_vis,
            noverlap=noverlap_vis,
            nfft=nfft_vis,
            boundary=None,
            padded=False,
        )

        n_frames_vis = len(times_vis_tmp)

        projected_maps = project_source_maps_to_visual_grid(
            source_maps=source_maps,
            Omega_list_alg=Omega_list,
            fs=fs,
            nfft_alg=nfft,
            hop_alg=hop,
            n_frames_alg=signalsSTFT.shape[-1],
            nfft_vis=nfft_vis,
            hop_vis=hop_vis,
            n_frames_vis=n_frames_vis,
        )

        fig, ax, _, _, _ = plot_highres_spectrogram_with_projected_clusters(
            signals=signals,
            fs=fs,
            mic_idx=mic_ref,
            cid2color=cid2color,
            projected_maps=projected_maps,
            t_start=t_start,
            t_end=t_end,
            nperseg=nperseg_vis,
            noverlap=noverlap_vis,
            nfft=nfft_vis,
            alpha=0.45,
            cmap="gray_r",
            title="Recorder 0 spectrogram with projected source regions",
        )
        # add_tdoa_colorbar(
        #     fig,
        #     ax,
        #     norm=tdoa_norm,
        #     cmap=tdoa_cmap,
        #     label="Source TDOA (samples)"
        # )

        savefig(fig, f"{fig_dir}/spectrogram_highres_projected_clusters",
                save_pdf=True, save_png=False, close=not args.show_plots)

        if args.show_plots:
            plt.show()

    # -----------------------------
    # Optional: 3-pair feature histogram visualization
    # -----------------------------
    if make_plots and args.plot_pair_bands:
        for win_idx, (w0, w1) in enumerate(history_windows):
            fig = plot_tdoa_peak_band_histograms_pairs_windowed(
                tdoas_hat_pairs_by_window=tdoas_hat_pairs_by_window,
                sources=sources,
                win_idx=win_idx,
                pair_left=(0, 1),
                pair_right=(1, 0),
                n_bands=n_bands,
                base_font=args.base_font,
                tick_step=args.tick_step,
            )
            if fig is None:
                continue
            t0_win = w0 * hop / fs
            t1_win = w1 * hop / fs
            fig.suptitle(f"TDOA peak band histograms - {t0_win:.2f}s to {t1_win:.2f}s")
            savefig(
                fig,
                f"{fig_dir}/tdoa_peak_band_histograms_pairs_window_{win_idx:03d}",
                save_pdf=True,
                save_png=False,
                close=not args.show_plots,
            )
            if args.show_plots:
                plt.show()

    print(f"done in {time.time() - t0:.2f}s")


# =============================================================================


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TDOA pipeline (GCC + MP + feature association)")

    # Simulation
    parser.add_argument("--nMics", type=int, default=2)
    parser.add_argument("--environmentSize", type=float, default=60.0)
    parser.add_argument("--nSources", type=int, default=4)
    parser.add_argument("--noisePower", type=float, default=40.0)
    parser.add_argument("--sourcePower", type=float, default=80.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--moving_sources", type=int, default=0)
    parser.add_argument("--fs", type=int, default=48000)
    parser.add_argument("--sim_duration", type=float, default=3.0)
    parser.add_argument("--min_travel", type=float, default=20.0)

    # Filtering
    parser.add_argument("--denoise", type=bool, default=False)  # Hz
    parser.add_argument("--lowfreq", type=int, default=100)  # Hz
    parser.add_argument("--highfreq", type=int, default=10000)  # Hz

    # Association
    parser.add_argument("--cosine_thresh", type=float, default=0.7)
    parser.add_argument("--min_tdoas_per_source", type=int, default=2)

    # Sub-band / history
    parser.add_argument("--Omega_size", type=int, default=800)  # Hz
    parser.add_argument("--historyTime", type=float, default=3.0)  # seconds
    parser.add_argument("--historyOverlap", type=float, default=0.)  # fraction between local history windows

    # Plotting / output
    parser.add_argument("--clean_figures", type=int, default=1)
    parser.add_argument("--make_plots", type=int, default=1)
    parser.add_argument("--show_plots", type=int, default=1)
    parser.add_argument("--fig_dir", type=str, default="Figures")
    parser.add_argument("--base_font", type=int, default=24)
    parser.add_argument("--tick_step", type=int, default=15)

    parser.add_argument("--save_pair_histograms", type=int, default=1)
    parser.add_argument("--plot_all_hyperbolas", type=int, default=1)
    parser.add_argument("--plot_projected_clusters", type=int, default=1)
    parser.add_argument("--plot_pair_bands", type=int, default=0)
    parser.add_argument("--plot_final_overlay", type=int, default=1)

    args = parser.parse_args()
    main(args)