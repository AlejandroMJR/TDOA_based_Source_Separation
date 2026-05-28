import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft
from TDOA_extraction import (
    build_frequency_bands,
    smooth_tdoa_histogram_gaussian_fast,
    extract_subband_tdoas_windowed_search,
    omega_list_to_hz_ranges,
    build_pair_band_reliability_mask,
    matching_pursuit_tdoa,
    smooth_source_maps,
    build_soft_masks_from_projected_maps,
    separate_sources_with_soft_masks,
    build_maad_roi_valid_mask_from_signals
)
from association import (
    associate_tdoa_peaks_by_band_cosine_constrained,
    attach_timefreq_info_to_peaks
)
from utils import (
    savefig,
    set_plot_style,
    clear_folder,
    plot_reference_spectrogram,
    plot_highres_spectrogram_with_projected_clusters,
    build_cluster_color_map,
    build_source_tf_maps,
    project_source_maps_to_visual_grid,
    plot_tdoa_peak_band_histograms_pairs_windowed,
    plot_valid_mask_on_reference_spectrogram
)
import librosa
from scipy.signal import butter, filtfilt, correlate
import noisereduce as nr
from birdnet_classifier import extract_detections
from birdnetlib.analyzer import Analyzer
import soundfile as sf





# =============================================================================
# Main
# =============================================================================

def main(args):
    t0 = time.time()
    analyzer = Analyzer()
    # -----------------------------
    # High-level flags / settings
    # -----------------------------

    make_plots = bool(args.make_plots)
    fig_dir = args.fig_dir
    if args.clean_figures:
        clear_folder(fig_dir)

    if make_plots:
        set_plot_style(base_font=args.base_font)

    # ---------------------------
    # Load data (Use this as example)
    # ---------------------------

    ### Paris Botanical Garden example
    fs = 48000
    signal1, _ = librosa.load("/Users/alejandro/Documents/PhD/Data/jardin_ecologique/site_1/audiomoth/20260518/248C7D075B1F1E11_20260518_053000.WAV", sr=fs)
    # signal1, _ = librosa.load("/Users/alejandro/Documents/PhD/Data/jardin_ecologique/site_1/sm_mini/Data/SMA04679_20260518_053000.wav", sr=fs)
    signal2, _ = librosa.load("/Users/alejandro/Documents/PhD/Data/jardin_ecologique/site_2/audiomoth/20260518/248C7D075B1F3CE4_20260518_053000.WAV", sr=fs)
    # signal2, _ = librosa.load("/Users/alejandro/Documents/PhD/Data/jardin_ecologique/site_2/sm_mini/Data/SMA13830_20260518_053000.wav", sr=fs)

    signals = np.stack([signal1, signal2], axis=0)
    micDist = 8.38

    ### Raw cross correlation to estimate clock offset between the two recorders, which is needed to get correct TDOA estimates.
    x = signals[0][int(1 * fs):int(9 * fs)]
    y = signals[1][int(1 * fs):int(9 * fs)]
    x = x - np.mean(x)
    y = y - np.mean(y)
    cc = correlate(x, y, mode="full", method="fft")
    lag_ds = np.argmax(cc) - (len(y) - 1)
    lag = lag_ds
    print(f"Estimated lag between the two recorders: {lag} samples -> {lag / fs:.6f} seconds")
    # Apply the estimated lag by keeping only the overlapping region.
    if lag > 0:
        # signal 0 starts later: remove its delayed beginning and remove the unmatched end of signal 1
        signals = np.stack([signals[0][lag:], signals[1][:-lag]], axis=0)
    elif lag < 0:
        lag_abs = -lag
        # signal 1 starts later: remove its delayed beginning and remove the unmatched end of signal 0
        signals = np.stack([signals[0][:-lag_abs], signals[1][lag_abs:]], axis=0)
    else:
        signals = signals.copy()


    start = int(args.startTime * fs)
    if args.analysisTime is None:
        signals = signals[:, start:]
    else:
        dur = int(args.analysisTime * fs)
        signals = signals[:, start:start + dur]

    # Save mic signals
    for m in range(signals.shape[0]):
        sf.write(f"audios/micSignals/mic_{m+1}.wav", signals[m], fs, format="wav")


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
            fmax=args.highfreq if args.highfreq else fs / 2,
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

    pair_max_tdoa = np.ceil((micDist / c) * fs).astype(int)
    # Consider extra margin for clock drift
    pair_max_tdoa = int(pair_max_tdoa * 2)

    # -----------------------------
    # STFT parameters
    # -----------------------------
    frameSize = 2048
    timeOverlap = frameSize // 2
    nfft = frameSize
    hop = frameSize - timeOverlap

    # Total frames in the selected analysis segment.
    n_frames_total = 1 + max(0, (signals.shape[1] - frameSize) // hop)

    # Number of frames used to build each local TDOA histogram.
    # This is intentionally independent from the selected signal duration.
    B_hist = int(np.floor(fs * args.historyTime / hop))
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
        boundary=None,
        padded=False,
    )

    # -----------------------------
    # Matching pursuit parameters (in samples)
    # -----------------------------
    # Qn = 2 * pair_max_tdoa / 40 # Source peak-finder Atom
    # Qw = 2 * pair_max_tdoa / 20 # Source peak-contribution Atom
    # Qn = np.array(Qn, dtype=int)
    # Qw = np.array(Qw, dtype=int)
    Qn = 150
    Qw = Qn * 2

    # -----------------------------
    # Extract local (sub-band) tau observations per history window
    # -----------------------------
    band_ranges_hz = omega_list_to_hz_ranges(Omega_list, fs=fs, nfft=nfft)

    tdoas_hat_pairs = {}
    tdoas_hat_pairs_by_window = {win_idx: {} for win_idx in range(len(history_windows))}

    L_hist = pair_max_tdoa * 2 + 1
    t_min = -pair_max_tdoa
    t_max = pair_max_tdoa
    sigma_tau = 20

    for win_idx, (w0, w1) in enumerate(history_windows):
        # Exact sample span covered by the analysis frames in this history window.
        win_sample_start = int(w0 * hop)
        win_sample_end = int((w1 - 1) * hop + frameSize)
        win_sample_end = min(signals.shape[1], win_sample_end)

        signals_win = signals[:, win_sample_start:win_sample_end]
        if signals_win.shape[1] < frameSize:
            continue

        # Local STFT and local reliability mask. Thresholds are estimated only
        # from this history window, not from the full analysis segment.
        _, _, signalsSTFT_win = stft(
            signals_win,
            nperseg=frameSize,
            noverlap=timeOverlap,
            nfft=nfft,
            axis=1,
            boundary=None,
            padded=False,
        )

        # Previous reliability-mask extraction kept for comparison:
        # valid_mask_win = build_pair_band_reliability_mask(
        #     signalsSTFT_win,
        #     W,
        #     iu,
        #     ju,
        #     pair_mode="min",
        #     energy_threshold_mode="percentile",
        #     energy_percentile=0.0,
        #     coherence_threshold_mode="percentile",
        #     coherence_percentile=0.0,
        #     combine_mode="and",
        # )

        valid_mask_win = build_maad_roi_valid_mask_from_signals(
            signals_win=signals_win,
            fs=fs,
            Omega_list=Omega_list,
            iu=iu,
            ju=ju,
            nfft_alg=nfft,
            hop_alg=hop,
            nperseg_maad=nperseg_vis,
            noverlap_maad=noverlap_vis,
            dB_max=96,
            bin_std=5,
            bin_per=0.5,
            smooth_std=0.5,
            min_roi=10,
            max_roi=None,
            pair_mode="max",
        )

        mask_times = np.arange(valid_mask_win[0].shape[1]) * (hop / fs)
        plot_valid_mask_on_reference_spectrogram(
            signal_ref=signals_win[mic_ref],
            fs=fs,
            valid_mask=valid_mask_win[0],
            band_ranges_hz=omega_list_to_hz_ranges(Omega_list, fs=fs, nfft=nfft),
            mask_times=mask_times,
            nperseg=nperseg_vis,
            noverlap=noverlap_vis,
            nfft=nfft_vis,
            fmax=args.highfreq if args.highfreq else fs / 2,
        )

        obs_tau_win, obs_band_win, obs_frame_win, _ = extract_subband_tdoas_windowed_search(
            signals=signals_win,
            fs=fs,
            band_ranges_hz=band_ranges_hz,
            iu=iu,
            ju=ju,
            pair_max_tdoa=[pair_max_tdoa for _ in range(n_pairs)],
            frameSize=frameSize,
            hop=hop,
            B=None,
            force_last_frame=False,
            valid_mask=valid_mask_win,
            global_max_tdoa=pair_max_tdoa,
        )

        for p in range(n_pairs):
            i, j = int(iu[p]), int(ju[p])
            if len(obs_tau_win[p]) == 0:
                continue

            tau_obs = np.asarray(obs_tau_win[p], dtype=np.float32)
            bands = np.asarray(obs_band_win[p], dtype=np.int16)
            frames_local = np.asarray(obs_frame_win[p], dtype=np.int32)
            frames_global = frames_local + int(w0)

            hist_ij, bins_ij = smooth_tdoa_histogram_gaussian_fast(
                tau_obs=tau_obs,
                L=L_hist,
                t_min=t_min,
                t_max=t_max,
                sigma_tau=sigma_tau,
            )
            hist_ij = hist_ij - np.median(hist_ij)
            # hist_ij = np.clip(hist_ij, a_min=0.0, a_max=None)
            hist_ij = hist_ij / (hist_ij.max() + 1e-12)

            peak_taus, betas, residual = matching_pursuit_tdoa(
                y=hist_ij,
                L=L_hist,
                QN=Qn,
                QW=Qw,
                t_min=t_min,
                t_max=t_max,
            )

            if peak_taus.size == 0:
                continue

            peaks = attach_timefreq_info_to_peaks(
                tau_obs=tau_obs,
                bands=bands,
                frames=frames_global,
                peak_taus=peak_taus,
                tol_tau=Qn // 2,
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

            # Diagnostic/global container only. Association below uses the
            # per-window container.
            global_key = (i, j)
            if global_key not in tdoas_hat_pairs:
                tdoas_hat_pairs[global_key] = dict(
                    peak_taus=[],
                    peaks=[],
                    hist=hist_ij,
                    bins=bins_ij,
                )
            tdoas_hat_pairs[global_key]["peak_taus"].extend([float(x) for x in peak_taus])
            tdoas_hat_pairs[global_key]["peaks"].extend(peaks)

            if make_plots and args.save_pair_histograms:
                fig = plt.figure(figsize=(15, 10))
                plt.subplots_adjust(bottom=0.15, left=0.18)

                plt.plot(bins_ij, hist_ij, label=f"Pair ({i},{j})")

                if peak_taus.size > 0:
                    ax = plt.gca()

                    # Visualize the MP regions around every detected peak.
                    # Qn: narrow peak/support assignment region.
                    # Qw: wider atom/contribution region used by matching pursuit.
                    for kk, tau_hat in enumerate(peak_taus):
                        tau_hat = float(tau_hat)

                        ax.axvspan(
                            tau_hat - Qw / 2.0,
                            tau_hat + Qw / 2.0,
                            alpha=0.12,
                            color="tab:orange",
                            label="Qw region" if kk == 0 else None,
                            )
                        ax.axvspan(
                            tau_hat - Qn / 2.0,
                            tau_hat + Qn / 2.0,
                            alpha=0.22,
                            color="tab:blue",
                            label="Qn region" if kk == 0 else None,
                            )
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

    for pair_key, pair_data in tdoas_hat_pairs.items():
        pair_data["peak_taus"] = np.asarray(pair_data["peak_taus"], dtype=np.float32)
    # -----------------------------
    # Association
    # -----------------------------
    sources = []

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

    # -----------------------------
    # Source separation via projected soft TF masks
    # -----------------------------
    hop_vis = nperseg_vis - noverlap_vis
    t_start = 0.0
    t_end = signals.shape[1] / fs

    source_maps = build_source_tf_maps(
        sources,
        tdoas_hat_pairs_projected,
        n_bands,
        signalsSTFT.shape[-1],
    )

    n_frames_vis = 1 + max(0, (signals.shape[1] - nperseg_vis) // hop_vis)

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

    # print("Building projected soft masks and reconstructing sources...")

    projected_maps_smooth = smooth_source_maps(
        projected_maps,
        freq_sigma=3.0,
        time_sigma=3.0,
        core_gain=0.8,
        context_gain=0.2,
        background_floor=0.0,
    )

    # Get one TDOA per source for delay alignment.
    source_tdoas = []

    for src in sources:
        tau_candidates = []

        for member in src.get("members", []):
            pair = member.get("pair", None)
            tau = member.get("tau", None)

            if pair is None or tau is None:
                continue

            # pair may be (i,j) or (i,j,window)
            i = int(pair[0])
            j = int(pair[1])

            # Use the canonical orientation (0,1)
            if i == 0 and j == 1:
                tau_candidates.append(float(tau))
            elif i == 1 and j == 0:
                tau_candidates.append(float(-tau))

        if len(tau_candidates) == 0:
            source_tdoas.append(0.0)
        else:
            source_tdoas.append(float(np.median(tau_candidates)))

    mask_power = 0.5
    if float(mask_power) == 0.0:
        soft_masks = projected_maps_smooth
    else:
        if len(sources) == 1:
            soft_masks = projected_maps_smooth
        else:
            soft_masks = build_soft_masks_from_projected_maps(
                projected_maps_smooth,
                power=float(mask_power),
                unsupported_mode="zero",
            )


    # -------------------------------------------------------------------------
    # Local source reconstruction
    # -------------------------------------------------------------------------
    # Do NOT reconstruct using the full analysisTime signal. Each source was
    # detected inside one local history window, so reconstruct using only that
    # local signal segment and only the corresponding local mask frames.
    separated_signals = []
    Zxx_ref = None
    boundary_crop = int(0.1 * fs)

    # Keep output order identical to `sources`.
    separated_by_source_idx = [None for _ in sources]

    # Group sources by local history window so sources in the same window still
    # compete with each other during soft-mask normalization/reconstruction.
    sources_by_window = {}
    for sid, src in enumerate(sources):
        win_idx = int(src.get("history_window_idx", -1))
        sources_by_window.setdefault(win_idx, []).append(sid)

    for win_idx, source_indices in sources_by_window.items():
        if win_idx < 0:
            continue

        # All sources in this group share the same local history window.
        src0 = sources[source_indices[0]]
        w0 = int(src0.get("history_frame_start", 0))
        w1 = int(src0.get("history_frame_end", signalsSTFT.shape[-1]))

        sample0 = max(0, int(w0 * hop))
        sample1 = min(signals.shape[1], int((w1 - 1) * hop + frameSize))
        if sample1 <= sample0:
            continue

        signal_local = signals[:, sample0:sample1]
        if signal_local.shape[1] < nperseg_vis:
            continue

        # Build reconstruction masks directly on the local reconstruction grid.
        # This is the conceptual fix: do not crop full-analysis masks. The local
        # masks are generated from the local slice of the algorithmic source maps,
        # then projected to the exact STFT grid used by signal_local.
        local_n_frames_alg = max(1, int(w1 - w0))
        local_n_frames_vis = 1 + max(
            0,
            (signal_local.shape[1] - nperseg_vis) // hop_vis,
        )

        if local_n_frames_vis <= 0:
            continue

        local_source_maps = []
        local_tdoas = []
        for sid in source_indices:
            local_source_maps.append(np.asarray(source_maps[sid])[:, w0:w1].copy())
            local_tdoas.append(source_tdoas[sid])

        local_projected_maps = project_source_maps_to_visual_grid(
            source_maps=local_source_maps,
            Omega_list_alg=Omega_list,
            fs=fs,
            nfft_alg=nfft,
            hop_alg=hop,
            n_frames_alg=local_n_frames_alg,
            nfft_vis=nfft_vis,
            hop_vis=hop_vis,
            n_frames_vis=local_n_frames_vis,
        )

        local_projected_maps_smooth = smooth_source_maps(
            local_projected_maps,
            freq_sigma=3.0,
            time_sigma=3.0,
            core_gain=0.8,
            context_gain=0.2,
            background_floor=0.0,
        )

        if float(mask_power) == 0.0 or len(local_projected_maps_smooth) == 1:
            local_masks = local_projected_maps_smooth
        else:
            local_masks = build_soft_masks_from_projected_maps(
                local_projected_maps_smooth,
                power=float(mask_power),
                unsupported_mode="zero",
            )

        # Reconstruct only this local segment. The masks passed here are local,
        # not full-analysis masks with zeros outside the window.
        separated_local, Zxx_ref_local = separate_sources_with_soft_masks(
            signal=signal_local,
            tdoas=local_tdoas,
            fs=fs,
            soft_masks=local_masks,
            nperseg=nperseg_vis,
            noverlap=noverlap_vis,
            nfft=nfft_vis,
        )
        if Zxx_ref is None:
            Zxx_ref = Zxx_ref_local

        for sid, x in zip(source_indices, separated_local):
            # Remove a small unreliable boundary inside the reconstructed local window.
            if boundary_crop > 0 and len(x) > 2 * boundary_crop:
                x = x[boundary_crop:-boundary_crop]
            separated_by_source_idx[sid] = x

    separated_signals = [x for x in separated_by_source_idx if x is not None]
    # print(f"Reconstructed {len(separated_signals)} local source segments with soft masks")

    if make_plots and args.plot_projected_clusters:
        # for sid, x_sep in enumerate(separated_signals):
        #     fig_sep, ax_sep = plot_reference_spectrogram(
        #         signals=np.asarray([x_sep]),
        #         fs=fs,
        #         mic_idx=0,
        #         t_start=0.0,
        #         t_end=len(x_sep) / fs,
        #         nperseg=nperseg_vis,
        #         noverlap=noverlap_vis,
        #         nfft=nfft_vis,
        #         fmax=args.highfreq if args.highfreq else fs / 2,
        #         title=f"Separated source {sid} spectrogram",
        #     )
        #     savefig(
        #         fig_sep,
        #         f"{fig_dir}/separated_source_{sid:02d}_spectrogram",
        #         save_pdf=True,
        #         save_png=False,
        #         close=not args.show_plots,
        #     )
        #     if args.show_plots:
        #         plt.show()
        # color_tdoa_max = int(np.max(pair_max_tdoa))
        # cid2color, source_taus, tdoa_norm, tdoa_cmap = build_tdoa_color_map(
        #     sources,
        #     max_tdoa=color_tdoa_max,
        #     cmap_name="rainbow",
        # )
        cid2color = build_cluster_color_map(sources)
        fig, ax, _, _, _ = plot_highres_spectrogram_with_projected_clusters(
            signals=signals,
            fs=fs,
            mic_idx=mic_ref,
            cid2color=cid2color,
            projected_maps=projected_maps_smooth,
            t_start=t_start,
            t_end=t_end,
            nperseg=nperseg_vis,
            noverlap=noverlap_vis,
            nfft=nfft_vis,
            alpha=0.3,
            cmap="gray_r",
            title=f"Recorder {mic_ref} spectrogram with projected source regions",
            fmax=args.highfreq if args.highfreq else fs / 2,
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

    # BirdNET diagnostics. This is relatively expensive, so keep it controllable.
    if analyzer is None:
        analyzer = Analyzer()

    sep_detections = extract_detections(analyzer, separated_signals, fs)
    original_detections = extract_detections(analyzer, signals, fs)


    # for sid, x in enumerate(separated_signals):
    #     sf.write(f"audios/sep/source_{sid}_softmask.wav", x, fs)

    print(f"done in {time.time() - t0:.2f}s")
    print("done")


# =============================================================================


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TDOA pipeline (GCC + MP + feature association)")

    # Simulation
    parser.add_argument("--nSources", type=int, default=None)

    # Filtering
    parser.add_argument("--denoise", type=bool, default=False)
    parser.add_argument("--lowfreq", type=int, default=200)  # Hz
    parser.add_argument("--highfreq", type=int, default=12000)  # Hz

    # Association
    parser.add_argument("--cosine_thresh", type=float, default=0.8)
    parser.add_argument("--min_tdoas_per_source", type=int, default=2)

    # Sub-band / history
    parser.add_argument("--Omega_size", type=int, default=800)         # Hz
    parser.add_argument("--historyTime", type=float, default=3.2)      # seconds
    parser.add_argument("--historyOverlap", type=float, default=0.)   # fraction between local history windows
    parser.add_argument("--analysisTime", type=float, default=15)     # seconds; use None to analyze until EOF
    parser.add_argument("--startTime", type=float, default=4)         # seconds

    # Plotting / output
    parser.add_argument("--clean_figures", type=int, default=1)
    parser.add_argument("--make_plots", type=int, default=1)
    parser.add_argument("--show_plots", type=int, default=1)
    parser.add_argument("--fig_dir", type=str, default="Figures")
    parser.add_argument("--base_font", type=int, default=24)
    parser.add_argument("--tick_step", type=int, default=15)

    parser.add_argument("--save_pair_histograms", type=int, default=1)
    parser.add_argument("--plot_all_hyperbolas", type=int, default=0)
    parser.add_argument("--plot_projected_clusters", type=int, default=1)
    parser.add_argument("--plot_pair_bands", type=int, default=0)

    args = parser.parse_args()
    main(args)