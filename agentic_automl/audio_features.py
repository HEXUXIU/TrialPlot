"""Per-record bounded acoustic descriptors for classification, never audio output."""

VIEWS=("envelope","logmel","mfcc")
DIMENSIONS={"envelope":41,"logmel":145,"mfcc":79}


class AcousticFeatures:
    """Fixed mathematical basis per batch, never retained example features."""
    def __init__(self, views=VIEWS):
        import numpy as np
        self.views=tuple(views)
        if not self.views or any(v not in VIEWS for v in self.views) or len(set(self.views))!=len(self.views):
            raise ValueError("choose distinct known recording representations")
        self.spectral=bool(set(self.views)&{"logmel","mfcc"})
        if self.spectral:
            self.hann=np.hanning(200)
            freq=np.fft.rfftfreq(256,1/8000)
            mel=2595*np.log10(1+freq/700)
            edges=np.linspace(0,mel[-1],26)
            self.bank=np.maximum(0,np.minimum(
                (mel[:,None]-edges[:-2])/(edges[1:-1]-edges[:-2]),
                (edges[2:]-mel[:,None])/(edges[2:]-edges[1:-1])))
        if "mfcc" in self.views:
            self.dct=np.cos(np.pi/24*(np.arange(24)[:,None]+.5)*np.arange(13))

    def __call__(self,pcm):
        import numpy as np
        x=np.frombuffer(pcm,dtype="<i2").astype(np.float64)
        if len(x)<440:
            raise ValueError("recording too short")
        x-=x.mean()
        peak=np.max(np.abs(x))
        if peak==0:
            raise ValueError("constant recording")
        x/=peak
        result={}
        if "envelope" in self.views:
            env=[]
            for a in np.array_split(x,20):
                env.extend((np.sqrt(np.mean(a*a)),np.mean(a[1:]*a[:-1]<0)))
            result["envelope"]=np.array(env)
        def pool(z):
            return np.concatenate([z.mean(axis=0),z.std(axis=0),
                                   *[a.mean(axis=0) for a in np.array_split(z,4)]])
        if self.spectral:
            # 25 ms Hann, 10 ms hop, 256-point FFT. Same operations,
            # floating-point order and partial-frame handling as before.
            frames=np.lib.stride_tricks.sliding_window_view(x,200)[::80]
            power=np.abs(np.fft.rfft(frames*self.hann,n=256))**2
            logmel=np.log(np.maximum(power@self.bank,1e-12))
            if "logmel" in self.views:
                result["logmel"]=pool(logmel)
            if "mfcc" in self.views:
                result["mfcc"]=pool(logmel@self.dct)
        # Duration preserved in every view; no change to representation.
        out={v:np.r_[np.log(len(x)/8000),result[v]] for v in self.views}
        if not all(np.isfinite(v).all() for v in out.values()):
            raise ValueError("nonfinite descriptor")
        return out


def descriptor(pcm):
    """Compatibility helper for all three representations."""
    extract=AcousticFeatures()
    r=extract(pcm)
    return tuple(r[v] for v in VIEWS)
