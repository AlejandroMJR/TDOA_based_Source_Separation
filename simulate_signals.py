import numpy as np
import os
import librosa
import soundfile as sf
from utils import clear_folder
import math
from ForestIR.code.ForestReverb import generateSampleForestIR, generateMicSignals

"""
ForestIR taken from Kaneko, S., & Gamper, H. (2021, October). 
A fast forest reverberator using single scattering cylinders. 
In 2021 IEEE 23rd International Workshop on Multimedia Signal Processing (MMSP) (pp. 1-5). IEEE.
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
    sources_folder="audios/NameSourcesDenoised",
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
        sources_folder (str): Folder containing source files.

    Returns:
        fs (int): Sampling frequency.
        micPos (np.ndarray): Microphone positions [nMics, 2].
        signals (np.ndarray): Simulated microphone signals w/ noise [nMics, nSamples].
        srcPos (np.ndarray): Source positions [nSources, 2].
        sourceNames (list[str]): Selected source filenames in the same order as srcPos.
    """

    # Positions
    micPos, srcPos = simulation_setup_sparse_mics(nMics, nSources, environmentSize)

    # Select source filenames first, then load only the requested files.
    # This avoids decoding/cropping/shifting every file in the folder for every simulation.
    max_samples = int(max_duration * fs)
    sourceNames = select_source_files(
        sources_folder=sources_folder,
        n_sources=nSources,
        ext=".wav",
    )
    sources = load_selected_sources_from_folder(
        sources_folder=sources_folder,
        source_names=sourceNames,
        fs=fs,
        max_samples=max_samples,
        pad_to_max=True,
    )

    if saveSignals:
        clear_folder("audios/micSignals")
        clear_folder("audios/pooledSources")

    # We aim for same SPL across sources, so normalize each source (peak) before scaling to target SPL
    for i in range(nSources):
        s = sources[i]
        s = s / (np.max(np.abs(s)) + 1e-12)
        sources[i] = s

    if saveSignals:
        for i in range(nSources):
            out_name = sourceNames[i]
            sf.write(
                os.path.join("audios/pooledSources", out_name),
                sources[i],
                fs,
                format="wav",
            )

    # Scale to target SPL
    pRef = 20e-6  # Pa
    pTarget = pRef * 10 ** (sourcePower / 20)

    # Robust RMS estimate (avoid empty mask)
    pRmsNorm = []
    for i in range(nSources):
        s = sources[i]
        mask = np.abs(s) > 0.1
        if np.any(mask):
            rms = np.sqrt(np.mean(s[mask] ** 2))
        else:
            rms = np.sqrt(np.mean(s ** 2)) + 1e-12
        pRmsNorm.append(rms)
    pRmsNorm = np.array(pRmsNorm)

    scale = (pTarget / (pRmsNorm + 1e-12))[:, None]
    sources = scale * sources

    # ForestIR geometry
    fsize = 1000.0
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
        signalPower = np.mean(signals[i] ** 2)
        noisePowerActual = np.mean(noise[i] ** 2)
        snr = 10 * np.log10(signalPower / (noisePowerActual + 1e-12))
        snrs.append(snr)
    avg_snr = np.mean(snrs)
    print(f"Average SNR at microphones: {avg_snr:.2f} dB")

    signals = signals + noise

    # Normalize each mic channel and optionally save
    for m in range(nMics):
        signals[m] = signals[m] / (np.max(np.abs(signals[m])) + 1e-12)
        if saveSignals:
            sf.write(f"audios/micSignals/mic_{m+1}.wav", signals[m], fs, format="wav")

    return (
        fs,
        micPos.astype(np.float32),
        signals.astype(np.float32),
        srcPos.astype(np.float32),
        sourceNames,
    )


def load_sources_from_folder(
    sources_folder,
    fs,
    max_samples,
    pad_to_max=True,
    ext=".wav",
):
    """
    Loads all files ending in `ext` from the folder, keeping their filenames.

    Returns:
        sources_array: np.ndarray of shape [nFiles, max_samples]
        source_names: list[str] with same ordering as sources_array
    """
    sources = []
    source_names = []

    for file in sorted(os.listdir(sources_folder)):
        if file.endswith(ext):
            filepath = os.path.join(sources_folder, file)
            signal, _ = librosa.load(filepath, sr=fs, mono=True)

            # Select max_samples at random position if longer, or pad if shorter
            start = np.random.randint(0, max(1, len(signal) - max_samples)) if len(signal) > max_samples else 0
            signal = signal[start : start + max_samples]
            if pad_to_max and len(signal) < max_samples:
                signal = np.pad(signal, (0, max_samples - len(signal)))
            # Randomly shift the signal in time (not circularly) to add variability
            shift = np.random.randint(-len(signal)//3, len(signal)//3)
            # Non circular shift with zero padding
            if shift > 0:
                signal = np.pad(signal, (shift, 0))[:len(signal)]
            elif shift < 0:
                signal = np.pad(signal, (0, -shift))[-len(signal):]

            sources.append(signal)
            source_names.append(file)

    if len(sources) == 0:
        raise FileNotFoundError(f"No *{ext} files found in {sources_folder}")

    return np.stack(sources), source_names  # [nFiles, max_samples], list[str]


def simulation_setup_sparse_mics(nMics, nSources, environmentSize):
    """
    Generates microphone and source positions in 2D.
    """
    micPos = mic_positions_grid_fill(nMics, environmentSize)
    srcPos = np.random.rand(nSources, 2) * float(environmentSize)

    ### For testing, use fixed positions
    # srcPos = np.array([[27.88848278,  9.49126664],
    #                    [ 9.71756435,  7.13680836],
    #                    [17.03175087, 17.86634109],
    #                    [28.93543559, 19.59531291]])
    # srcPos = srcPos * (environmentSize / 30.0)  # scale to environment size
    # micPos = np.array([[0.5, 0.5], [environmentSize-0.5, 0.5], [environmentSize//2, environmentSize-0.5]])
    # srcPos = np.array([[28, 15]])
    # micPos = np.array([[0, environmentSize/2], [environmentSize, environmentSize/2]])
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
            return np.array([[(env / 2) - 5, env / 2], [(env / 2) + 5, env / 2]], dtype=float)
            # return np.array([[0, 0 ], [env, env]], dtype=float)
def select_source_files(sources_folder, n_sources, ext=".wav"):
    """
    Randomly select source filenames without loading all audio files.
    """
    source_names = sorted(
        file for file in os.listdir(sources_folder)
        if file.endswith(ext)
    )

    if len(source_names) == 0:
        raise FileNotFoundError(f"No *{ext} files found in {sources_folder}")

    if n_sources > len(source_names):
        raise ValueError(
            f"Requested nSources ({n_sources}) exceeds available source files ({len(source_names)})."
        )

    selected_idx = np.random.choice(len(source_names), n_sources, replace=False)
    return [source_names[i] for i in selected_idx]


def load_selected_sources_from_folder(
    sources_folder,
    source_names,
    fs,
    max_samples,
    pad_to_max=True,
):
    """
    Load only the selected source files, keeping the provided order.

    Returns:
        sources_array: np.ndarray of shape [nSelected, max_samples]
    """
    sources = []

    for file in source_names:
        filepath = os.path.join(sources_folder, file)
        signal, _ = librosa.load(filepath, sr=fs, mono=True)

        # Select max_samples at random position if longer, or pad if shorter.
        start = np.random.randint(0, max(1, len(signal) - max_samples)) if len(signal) > max_samples else 0
        signal = signal[start: start + max_samples]

        if pad_to_max and len(signal) < max_samples:
            signal = np.pad(signal, (0, max_samples - len(signal)))

        # Randomly shift the signal in time, with zero padding.
        shift = np.random.randint(-len(signal) // 3, len(signal) // 3)
        if shift > 0:
            signal = np.pad(signal, (shift, 0))[:len(signal)]
        elif shift < 0:
            signal = np.pad(signal, (0, -shift))[-len(signal):]

        sources.append(signal)

    return np.stack(sources)