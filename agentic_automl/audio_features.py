"""Per-record bounded acoustic descriptors for classification, never audio output."""

VIEWS=("envelope","logmel","mfcc")
DIMENSIONS={"envelope":41,"logmel":145,"mfcc":79}

def descriptor(pcm):
    import numpy as np
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    if len(x) < 440:
        raise ValueError("recording too short")
    x -= x.mean()
    peak = np.max(np.abs(x))
    if peak == 0:
        raise ValueError("constant recording")
    x /= peak
    env = []
    for a in np.array_split(x, 20):
        env.extend((np.sqrt(np.mean(a*a)), np.mean(a[1:]*a[:-1] < 0)))
    # 25 ms Hann, 10 ms hop, 256-point FFT. Ignore final partial frame.
    frames = np.lib.stride_tricks.sliding_window_view(x, 200)[::80]
    power = np.abs(np.fft.rfft(frames*np.hanning(200), n=256))**2
    freq = np.fft.rfftfreq(256, 1/8000)
    mel = 2595*np.log10(1+freq/700)
    edges = np.linspace(0, mel[-1], 26)
    bank = np.maximum(0, np.minimum(
        (mel[:, None]-edges[:-2])/(edges[1:-1]-edges[:-2]),
        (edges[2:]-mel[:, None])/(edges[2:]-edges[1:-1])))
    logmel = np.log(np.maximum(power@bank, 1e-12))
    dct = np.cos(np.pi/24*(np.arange(24)[:, None]+.5)*np.arange(13))
    mfcc = logmel@dct
    def pool(z):
        return np.concatenate([z.mean(axis=0), z.std(axis=0),
                               *[a.mean(axis=0) for a in np.array_split(z, 4)]])
    # Include duration in all views: gain invariance is not duration invariance.
    views = (np.array(env), pool(logmel), pool(mfcc))
    result = tuple(np.r_[np.log(len(x)/8000), v] for v in views)
    if not all(np.isfinite(v).all() for v in result):
        raise ValueError("nonfinite descriptor")
    return result
