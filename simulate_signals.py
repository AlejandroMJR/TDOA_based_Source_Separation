import numpy as np
import os
import librosa
import soundfile as sf
from utils import clear_folder
import math
from ForestIR.code.ForestReverb import generateSampleForestIR, generateMicSignals
"""
ForestIR taken from Kaneko, S., & Gamper, H. (2021, October). A fast forest reverberator using single scattering cylinders. In 2021 IEEE 23rd International Workshop on Multimedia Signal Processing (MMSP) (pp. 1-5). IEEE.
"""

def _simulate(
    nMics=4,
    nSources=5,
    environmentSize=30,
    noisePower=50,
    sourcePower=80,
    saveSignals=True,
    fs=48000,
    max_duration=3,
    sources_folder="audios/cleanSources",
):
    """
    Simulates audio signals captured by sparse microphones from multiple sources
    in a (ForestIR) environment.

    Args:
        nMics (int): Number of microphones (sparse sensors).
        nSources (int): Number of active sources.
        environmentSize (float): Square environment side length (meters).
        noisePower (float): Noise power in dB SPL.
        sourcePower (float): Source power in dB SPL.
        saveSignals (bool): Whether to save mic signals and pooled sources to disk.
        fs (int): Sampling rate.
        max_duration (float): Truncate/pad sources to this duration in seconds.
        sources_folder (str): Folder containing source*.wav.

    Returns:
        fs (int): Sampling frequency.
        micPos (np.ndarray): Microphone positions [nMics, 2].
        signals (np.ndarray): Simulated microphone signals w/ noise [nMics, nSamples].
        srcPos (np.ndarray): Source positions [nSources, 2].
    """

    # Positions
    micPos, srcPos = simulation_setup_sparse_mics(nMics, nSources, environmentSize)

    # Load and standardize sources
    max_samples = int(max_duration * fs)
    allSources = load_sources_from_folder(
        sources_folder=sources_folder,
        fs=fs,
        max_samples=max_samples,
        pad_to_max=True,
        prefix="source",
        ext=".wav"
    )

    if nSources > len(allSources):
        raise ValueError(
            f"Requested nSources ({nSources}) exceeds available source files ({len(allSources)})."
        )

    if saveSignals:
        clear_folder("audios/micSignals")
        clear_folder("audios/pooledSources")

    # Randomly sample nSources
    selected_idx = np.random.choice(len(allSources), nSources, replace=False)
    sources = allSources[selected_idx].copy()

    # Normalize each source (peak) Same SPL before scaling to target SPL
    for i in range(nSources):
        s = sources[i]
        s = s / (np.max(np.abs(s)) + 1e-12)
        sources[i] = s
        if saveSignals:
            sf.write(f"audios/pooledSources/source_{i+1}.wav", s, fs, format="wav")

    # Scale to target SPL
    pRef = 20e-6  # Pa
    pTarget = pRef * 10 ** (sourcePower / 20)

    # Robust RMS estimate (avoid empty mask)
    pRmsNorm = []
    for i in range(nSources):
        s = sources[i]
        # mask = np.abs(s) > 0.1
        thr = np.percentile(np.abs(s), 75)
        mask = np.abs(s) > thr
        if np.any(mask):
            rms = np.sqrt(np.mean(s[mask] ** 2))
        else:
            rms = np.sqrt(np.mean(s ** 2)) + 1e-12
        pRmsNorm.append(rms)
    pRmsNorm = np.array(pRmsNorm)

    scale = (pTarget / (pRmsNorm + 1e-12))[:, None]
    sources = scale * sources

    # ForestIR geometry
    fsize = 100.0
    fcenter = np.array([fsize / 2, fsize / 2, 1.5])
    treeDensity = 0.3
    nTrees = math.ceil(treeDensity * fsize * fsize)

    srcPos3D = np.column_stack((srcPos, np.full(srcPos.shape[0], 2.0)))
    micPos3D = np.column_stack((micPos, np.full(micPos.shape[0], 2.0)))

    # Generate mic signals per source and sum
    outputs = []
    for s in range(nSources):
        ir = generateSampleForestIR(
            fs,
            nTrees,
            srcPos3D[s] + fcenter,
            micPos3D + fcenter,
            forestRange_x=[0.0, fsize],
            forestRange_y=[0.0, fsize],
        )
        output = generateMicSignals(ir, sources[s])  # shape: [nSamples, nMics]
        outputs.append(output)

    # Sum outputs
    signals = np.zeros_like(outputs[0])
    for out in outputs:
        signals += out

    # Ensure shape is [nMics, nSamples]
    signals = signals.T

    # Keep to duration
    signals = signals[:, :max_samples]  # [nMics, nSamples]

    # Add uncorrelated Gaussian noise (SPL)
    pNoise = pRef * 10 ** (noisePower / 20)
    noise = np.random.normal(0, pNoise, signals.shape)
    # Compute SNR at each microphone
    snrs = []
    for i in range(nMics):
        sig = signals[i]
        noi = noise[i]
        thr = np.percentile(np.abs(sig), 75)
        mask = np.abs(sig) > thr
        if np.sum(mask) > 0:
            signalPower = np.mean(sig[mask] ** 2)
            noisePowerActual = np.mean(noi[mask] ** 2)
        else:
            signalPower = np.mean(sig ** 2)
            noisePowerActual = np.mean(noi ** 2)
        snr = 10 * np.log10(signalPower / (noisePowerActual + 1e-12))
        snrs.append(snr)
    print(f"Average SNR at microphones: {np.mean(snrs):.2f} dB")
    signals = signals + noise

    # Normalize each mic channel and optionally save
    peak = np.max(np.abs(signals)) + 1e-12
    signals = signals / peak
    for m in range(nMics):
        # signals[m] = signals[m] / (np.max(np.abs(signals[m])) + 1e-12)
        if saveSignals:
            sf.write(f"audios/micSignals/mic_{m+1}.wav", signals[m], fs, format="wav")

    return fs, micPos.astype(np.float32), signals.astype(np.float32), srcPos.astype(np.float32)


def load_sources_from_folder(
    sources_folder,
    fs,
    max_samples,
    pad_to_max=True,
    prefix="source",
    ext=".wav",
):
    sources = []
    for file in sorted(os.listdir(sources_folder)):
        if file.startswith(prefix) and file.endswith(ext):
            filepath = os.path.join(sources_folder, file)
            signal, _ = librosa.load(filepath, sr=fs)

            signal = signal[:max_samples]
            if pad_to_max and len(signal) < max_samples:
                signal = np.pad(signal, (0, max_samples - len(signal)))

            # force mono
            if signal.ndim == 2:
                signal = signal[:, 0]

            sources.append(signal)

    if len(sources) == 0:
        raise FileNotFoundError(f"No {prefix}*{ext} files found in {sources_folder}")

    return np.stack(sources)  # [nFiles, max_samples]


def simulation_setup_sparse_mics(nMics, nSources, environmentSize):
    """
    Generates microphone and source positions in 2D.
    """
    micPos = mic_positions_grid_fill(nMics, environmentSize)
    srcPos = np.random.rand(nSources, 2) * float(environmentSize)

    ### For testing, use fixed positions
    # srcPos = np.array([[27.88848278,  9.49126664],
    #        [ 9.71756435,  7.13680836],
    #        [17.03175087, 17.86634109],
    #        [28.93543559, 19.59531291]])
    # micPos = np.array([[0.5,0.5],[environmentSize-0.5, 0.5], [environmentSize//2, environmentSize-0.5]])
    # srcPos = np.array([[28, 15]])
    # micPos = np.array([[0,environmentSize/2],[environmentSize, environmentSize/2]])
    return micPos, srcPos


def mic_positions_grid_fill(nMics, environmentSize):
    """
    Places nMics on a near-square grid spanning [0, env]x[0, env],
    selecting points evenly across the grid.
    """
    env = float(environmentSize)
    if nMics <= 0:
        return np.zeros((0, 2), dtype=float)
    if nMics > 2:
        cols = int(np.ceil(np.sqrt(nMics)))
        rows = int(np.ceil(nMics / cols))

        xs = np.linspace(0.0, env, cols)
        ys = np.linspace(0.0, env, rows)

        grid = np.array([(x, y) for y in ys for x in xs], dtype=float)

        idx = np.round(np.linspace(0, len(grid) - 1, nMics)).astype(int)
        idx = np.unique(idx)

        if len(idx) < nMics:
            remaining = np.setdiff1d(np.arange(len(grid)), idx, assume_unique=False)
            need = nMics - len(idx)
            extra = remaining[np.round(np.linspace(0, len(remaining) - 1, need)).astype(int)]
            idx = np.concatenate([idx, extra])

        return grid[idx]
    else:
        # For 1 or 2 mics, place them at fixed positions for better coverage
        if nMics == 1:
            return np.array([[env / 2, env / 2]], dtype=float)
        else:  # nMics == 2
            return np.array([[env / 3, env / 2], [2 * env / 3, env / 2]], dtype=float)


# ==================== Moving Source Simulation Utilities ====================

def make_linear_trajectory(start_xy, end_xy, n_samples):
    """
    Create a simple linear 2D trajectory.

    Parameters
    ----------
    start_xy : array-like, shape (2,)
        Initial source position [x, y] in meters.
    end_xy : array-like, shape (2,)
        Final source position [x, y] in meters.
    n_samples : int
        Number of samples in the trajectory.

    Returns
    -------
    traj : (n_samples, 2) ndarray
        Source position at every sample.
    """
    start_xy = np.asarray(start_xy, dtype=np.float32)
    end_xy = np.asarray(end_xy, dtype=np.float32)
    a = np.linspace(0.0, 1.0, int(n_samples), dtype=np.float32)
    return (1.0 - a[:, None]) * start_xy[None, :] + a[:, None] * end_xy[None, :]


def make_random_linear_trajectories(nSources, environmentSize, n_samples, min_travel=5.0):
    """
    Generate one random linear trajectory per source inside the square environment.

    Parameters
    ----------
    nSources : int
    environmentSize : float
    n_samples : int
    min_travel : float
        Minimum distance between start and end positions. This avoids almost-static
        trajectories.

    Returns
    -------
    trajectories : list of (n_samples, 2) ndarrays
    src_start_pos : (nSources, 2) ndarray
    src_end_pos : (nSources, 2) ndarray
    """
    env = float(environmentSize)
    trajectories = []
    src_start_pos = np.zeros((nSources, 2), dtype=np.float32)
    src_end_pos = np.zeros((nSources, 2), dtype=np.float32)

    for s in range(nSources):
        start = np.random.rand(2).astype(np.float32) * env
        end = np.random.rand(2).astype(np.float32) * env

        tries = 0
        while np.linalg.norm(end - start) < min_travel and tries < 100:
            end = np.random.rand(2).astype(np.float32) * env
            tries += 1

        src_start_pos[s] = start
        src_end_pos[s] = end
        trajectories.append(make_linear_trajectory(start, end, n_samples))

    return trajectories, src_start_pos, src_end_pos


def _fractional_delay_read(x, read_idx):
    """
    Read x at possibly fractional sample indices using linear interpolation.

    Samples outside the signal support are returned as zero.
    """
    x = np.asarray(x, dtype=np.float32)
    read_idx = np.asarray(read_idx, dtype=np.float64)

    n = x.shape[0]
    idx0 = np.floor(read_idx).astype(np.int64)
    frac = read_idx - idx0
    idx1 = idx0 + 1

    valid = (idx0 >= 0) & (idx1 < n)
    y = np.zeros_like(read_idx, dtype=np.float32)

    if np.any(valid):
        y[valid] = (
            (1.0 - frac[valid]).astype(np.float32) * x[idx0[valid]]
            + frac[valid].astype(np.float32) * x[idx1[valid]]
        )

    return y


def generate_freefield_moving_source_signals(
    sources,
    trajectories,
    micPos,
    fs,
    *,
    c=343.0,
    distance_ref=1.0,
    min_distance=0.25,
):
    """
    Generate microphone signals for moving sources in free field.

    This implements a simple time-varying propagation model:

        delay_m(t) = distance(source(t), mic_m) / c
        attenuation_m(t) = distance_ref / max(distance, min_distance)

    The source signal is read at t - delay_m(t) using linear interpolation.

    Parameters
    ----------
    sources : (nSources, nSamples) ndarray
        Source waveforms.
    trajectories : list of ndarray
        trajectories[s] has shape (nSamples, 2), giving source s position over time.
    micPos : (nMics, 2) ndarray
        Microphone positions in meters.
    fs : int or float
        Sampling rate.
    c : float
        Speed of sound in m/s.
    distance_ref : float
        Reference distance for 1/r attenuation.
    min_distance : float
        Distance floor to avoid extreme gains when a source is very close to a mic.

    Returns
    -------
    signals : (nMics, nSamples) float32 ndarray
    """
    sources = np.asarray(sources, dtype=np.float32)
    micPos = np.asarray(micPos, dtype=np.float32)

    if sources.ndim != 2:
        raise ValueError("sources must have shape (nSources, nSamples)")

    nSources, nSamples = sources.shape
    nMics = micPos.shape[0]

    if len(trajectories) != nSources:
        raise ValueError("len(trajectories) must equal number of sources")

    t_idx = np.arange(nSamples, dtype=np.float64)
    signals = np.zeros((nMics, nSamples), dtype=np.float32)

    for s in range(nSources):
        traj = np.asarray(trajectories[s], dtype=np.float32)
        if traj.shape != (nSamples, 2):
            raise ValueError(
                f"trajectory {s} must have shape {(nSamples, 2)}, got {traj.shape}"
            )

        for m in range(nMics):
            d = np.linalg.norm(traj - micPos[m][None, :], axis=1)
            d_safe = np.maximum(d, min_distance)

            delay_samples = (d_safe / c) * fs
            read_idx = t_idx - delay_samples
            atten = distance_ref / d_safe

            delayed = _fractional_delay_read(sources[s], read_idx)
            signals[m] += (atten * delayed).astype(np.float32)

    return signals


def _simulate_moving_freefield(
    nMics=4,
    nSources=5,
    environmentSize=30,
    noisePower=50,
    sourcePower=80,
    saveSignals=True,
    fs=48000,
    max_duration=3,
    sources_folder="audios/cleanSources",
    min_travel=5.0,
    c=343.0,
):
    """
    Simulate moving sources in a simple free-field environment.

    This is intended for testing TDOA methods with non-stationary source positions.
    It does not include ForestIR reverberation; it only models time-varying delay
    and distance attenuation.

    Returns
    -------
    fs : int
    micPos : (nMics, 2) ndarray
    signals : (nMics, nSamples) ndarray
    src_start_pos : (nSources, 2) ndarray
    src_end_pos : (nSources, 2) ndarray
    trajectories : list of (nSamples, 2) ndarrays
    """
    micPos = mic_positions_grid_fill(nMics, environmentSize).astype(np.float32)

    max_samples = int(max_duration * fs)
    allSources = load_sources_from_folder(
        sources_folder=sources_folder,
        fs=fs,
        max_samples=max_samples,
        pad_to_max=True,
        prefix="source",
        ext=".wav",
    )

    if nSources > len(allSources):
        raise ValueError(
            f"Requested nSources ({nSources}) exceeds available source files ({len(allSources)})."
        )

    if saveSignals:
        clear_folder("audios/micSignals")
        clear_folder("audios/pooledSources")

    selected_idx = np.random.choice(len(allSources), nSources, replace=False)
    sources = allSources[selected_idx].copy().astype(np.float32)

    # Normalize each source peak before SPL scaling.
    for i in range(nSources):
        s = sources[i]
        s = s / (np.max(np.abs(s)) + 1e-12)
        sources[i] = s
        if saveSignals:
            sf.write(f"audios/pooledSources/source_{i+1}.wav", s, fs, format="wav")

    # Scale to target SPL.
    pRef = 20e-6
    pTarget = pRef * 10 ** (sourcePower / 20)

    pRmsNorm = []
    for i in range(nSources):
        s = sources[i]
        # mask = np.abs(s) > 0.1
        thr = np.percentile(np.abs(s), 75)
        mask = np.abs(s) > thr
        if np.any(mask):
            rms = np.sqrt(np.mean(s[mask] ** 2))
        else:
            rms = np.sqrt(np.mean(s ** 2)) + 1e-12
        pRmsNorm.append(rms)

    pRmsNorm = np.asarray(pRmsNorm, dtype=np.float32)
    sources = (pTarget / (pRmsNorm + 1e-12))[:, None] * sources

    trajectories, src_start_pos, src_end_pos = make_random_linear_trajectories(
        nSources=nSources,
        environmentSize=environmentSize,
        n_samples=max_samples,
        min_travel=min_travel,
    )

    signals = generate_freefield_moving_source_signals(
        sources=sources,
        trajectories=trajectories,
        micPos=micPos,
        fs=fs,
        c=c,
    )

    # Add uncorrelated Gaussian noise in pressure units.
    pNoise = pRef * 10 ** (noisePower / 20)
    noise = np.random.normal(0, pNoise, signals.shape).astype(np.float32)

    snrs = []
    for i in range(nMics):
        signalPower = np.mean(signals[i] ** 2)
        noisePowerActual = np.mean(noise[i] ** 2)
        snr = 10 * np.log10(signalPower / (noisePowerActual + 1e-12))
        snrs.append(snr)
    print(f"Average SNR at microphones: {np.mean(snrs):.2f} dB")

    signals = signals + noise

    # Normalize mic channels for saving/playback convenience.
    peak = np.max(np.abs(signals)) + 1e-12
    signals = signals / peak
    for m in range(nMics):
        # signals[m] = signals[m] / (np.max(np.abs(signals[m])) + 1e-12)
        if saveSignals:
            sf.write(f"audios/micSignals/mic_{m+1}.wav", signals[m], fs, format="wav")

    return (
        fs,
        micPos.astype(np.float32),
        signals.astype(np.float32),
        src_start_pos.astype(np.float32),
        src_end_pos.astype(np.float32),
        trajectories,
    )
