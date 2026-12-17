"""Custom synthetic visual corruptions, NOT a reproduction of CIFAR-C.
PIL RGB in/out at native resolution, before resize and normalization.
Severity is ordinal; equal severity across kinds does not imply equal difficulty.
"""
from numbers import Integral
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance

TRAIN_KINDS=('blur','brightness','gaussian_noise')
UNSEEN_KINDS=('fog','frost','contrast','pixelation')
KINDS=('clean',)+TRAIN_KINDS+UNSEEN_KINDS
PARAMETERS={
    'blur': {'parameter':'Gaussian radius / shorter side','levels':[.012,.025,.04,.06,.085]},
    'brightness': {'parameter':'brightness multiplier (darkening)','levels':[.85,.70,.55,.40,.25]},
    'gaussian_noise': {'parameter':'pixel sigma on [0,1]','levels':[.025,.05,.08,.12,.17]},
    'fog': {'parameter':'haze blend strength','levels':[.12,.23,.35,.48,.62]},
    'frost': {'parameter':'procedural frost-like overlay strength','levels':[.12,.22,.33,.46,.58]},
    'contrast': {'parameter':'contrast multiplier','levels':[.85,.70,.55,.40,.25]},
    'pixelation': {'parameter':'downsample side fraction','levels':[.85,.65,.48,.32,.20]},
}

def _rgb(a):
    return Image.fromarray(np.rint(np.clip(a,0,1)*255).astype(np.uint8),'RGB')

def _field(rng, size, cells):
    w,h=size
    a=rng.integers(0,256,size=(max(2,cells*h//max(w,h)),max(2,cells*w//max(w,h))),dtype=np.uint8)
    return np.asarray(Image.fromarray(a,'L').resize(size,Image.Resampling.BICUBIC),dtype=np.float32)/255

def apply_corruption(image, kind, severity, seed):
    if not isinstance(image,Image.Image) or image.mode!='RGB': raise ValueError('Expected PIL RGB image')
    if kind not in KINDS: raise ValueError(f'Unknown corruption: {kind}')
    if isinstance(severity,bool) or not isinstance(severity,Integral) or not 0<=severity<=5: raise ValueError('Severity must be integer 0..5')
    if isinstance(seed,bool) or not isinstance(seed,Integral) or not 0<=seed<2**64: raise ValueError('Seed must be a nonnegative uint64')
    if kind=='clean' and severity!=0: raise ValueError('Clean requires severity 0')
    if severity==0: return image.copy()
    rng=np.random.default_rng(int(seed)); p=PARAMETERS[kind]['levels'][severity-1]
    w,h=image.size
    if kind=='blur': return image.filter(ImageFilter.GaussianBlur(radius=p*min(w,h)))
    if kind=='brightness': return ImageEnhance.Brightness(image).enhance(p)
    if kind=='contrast': return ImageEnhance.Contrast(image).enhance(p)
    if kind=='pixelation':
        return image.resize((max(1,round(w*p)),max(1,round(h*p))),Image.Resampling.BOX).resize((w,h),Image.Resampling.NEAREST)
    a=np.asarray(image,dtype=np.float32)/255
    if kind=='gaussian_noise': return _rgb(a+rng.normal(0,p,a.shape))
    if kind=='fog':
        haze=(p*(.65+.35*_field(rng,image.size,5)))[...,None]
        return _rgb(a*(1-haze)+.95*haze)
    if kind=='frost':
        # Procedural pale-blue crystalline-like texture, no external assets.
        coarse=_field(rng,image.size,12); fine=_field(rng,image.size,38)
        texture=np.clip((.65*coarse+.35*fine-.25)*1.6,0,1)
        alpha=(p*(.25+.75*texture))[...,None]
        tint=np.array([.78,.9,1.],dtype=np.float32)
        return _rgb(a*(1-alpha)+tint*alpha)
    raise AssertionError('Unhandled corruption')
