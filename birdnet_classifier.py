from birdnetlib import RecordingBuffer

def extract_detections(analyzer, y, fs):
    """
    Extract embeddings from the beamformed signals

    Args:
    - y: Array of beamformed signals (shape: [nNodes, nSources, nSamples]).
    - nNodes: Number of nodes.
    - fs: Sampling frequency (Hz).

    Returns:
    - embeddings: List of embeddings extracted from the beamformed signals.
    """
    detections = []
    nSources = len(y)
    for i in range(nSources):
        detections.append(get_detections_from_buffer(analyzer, y[i], fs))

        #sf.write(f"audios/beamformed/{i + 1}array_to{j + 1}source.wav", y[i][j], fs, format='wav')

    return detections

def get_detections_from_buffer(analyzer, data, rate):
    """
    Extract BirNet embeddings from a recording buffer.
    """
    recording = RecordingBuffer(
        analyzer,
        data,
        rate,
        min_conf=0.1,
        # lat=48.8442710,
        # lon=2.3620260
    )
    recording.analyze()
    det = recording.detections
    return det
