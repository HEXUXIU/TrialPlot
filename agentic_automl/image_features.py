"""Fixed, explicitly selected small-image feature representations."""
import hashlib
import numpy as np

def hog_descriptor(images):
    """324 values: unsigned angle interpolation, hard cell assignment, L2-Hys blocks."""
    if images.ndim!=3 or images.shape[1:] not in ((28,28),(32,32)) or images.dtype!=np.uint8:
        raise ValueError("expected 28x28 or 32x32 uint8 grayscale images")
    x=images.astype(np.float64)/255
    gx=np.zeros_like(x);gy=np.zeros_like(x)
    gx[:,:,1:-1]=x[:,:,2:]-x[:,:,:-2]
    gy[:,1:-1,:]=x[:,2:,:]-x[:,:-2,:]
    magnitude=np.hypot(gx,gy)
    bins=np.mod(np.arctan2(gy,gx),np.pi)*(9/np.pi)
    base=np.floor(bins).astype(np.int64)
    frac=bins-base
    # 4x4 cells of equal width. One histogram per cell per image.
    side=images.shape[1]
    cell_side=side//4
    cy,cx=np.indices((side,side))
    cell=(cy//cell_side)*4+cx//cell_side
    offset=(np.arange(len(x))*16)[:,None,None]*9+cell[None,:,:]*9
    low=np.bincount((offset+base%9).ravel(),weights=(magnitude*(1-frac)).ravel(),
                    minlength=len(x)*16*9)
    high=np.bincount((offset+(base+1)%9).ravel(),weights=(magnitude*frac).ravel(),
                    minlength=len(x)*16*9)
    hist=(low+high).reshape(len(x),4,4,9)
    blocks=np.stack([np.stack([hist[:,i:i+2,j:j+2,:].reshape(len(x),36)
                             for j in range(3)],axis=1) for i in range(3)],axis=1)
    blocks/=np.sqrt(np.sum(blocks**2,axis=-1,keepdims=True)+1e-12)
    np.minimum(blocks,.2,out=blocks)
    blocks/=np.sqrt(np.sum(blocks**2,axis=-1,keepdims=True)+1e-12)
    return blocks.reshape(len(x),324).astype(np.float32)


def luminance(images):
    if images.ndim!=4 or images.shape[1:]!=(32,32,3) or images.dtype!=np.uint8:
        raise ValueError("expected 32x32 uint8 RGB images")
    u=images.astype(np.uint16)
    return ((77*u[...,0]+150*u[...,1]+29*u[...,2]+128)>>8).astype(np.uint8)


def features(images,name):
    if images.dtype!=np.uint8 or images.shape[1:] not in ((28,28),(32,32,3)):
        raise ValueError("expected 28x28 grayscale or 32x32 RGB uint8 images")
    def gradient():
        return hog_descriptor(luminance(images) if images.ndim==4 else images)
    if name=="hog":
        return gradient()
    raw=images.reshape(len(images),-1).astype(np.float32)/np.float32(255)
    if name=="raw":return raw
    if name!="raw_hog":raise ValueError("unknown fixed recipe")
    hog=gradient()
    # Give the two representations equal per-image L2 energy, with
    # well-defined zero vectors. No learned normalization.
    def unit(z):
        return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-6)
    return np.concatenate((unit(raw),unit(hog)),axis=1)


def feature_keys(matrix):
    """Exact float32 representation signatures (not approximate similarity)."""
    return [hashlib.sha256(row.tobytes()).digest() for row in matrix]


def picture_features(buffers,width,height,channels,view):
    if view not in ("shape","pixels-and-shape"):
        raise ValueError("unknown image feature view")
    count=width*height*channels
    if any(not isinstance(b,bytes) or len(b)!=count for b in buffers):
        raise ValueError("image pixels do not match the agreed input view")
    shape=(-1,height,width) if channels==1 else (-1,height,width,channels)
    recipe="hog" if view=="shape" else "raw_hog"
    for i in range(0,len(buffers),128):
        a=np.frombuffer(b"".join(buffers[i:i+128]),dtype=np.uint8).reshape(shape)
        yield features(a,recipe)


def picture_feature_keys(buffers,width,height,channels,view):
    # Retain only a digest per picture during audit, not the complete matrix.
    return [key for block in picture_features(buffers,width,height,channels,view)
            for key in feature_keys(block)]
