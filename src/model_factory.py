"""Check model-specific data config; use direct resize protocol from existing DeiT run.
No automatic model substitutions, downloads, or training. Other architectures need a verified config.
"""
import math

def validate_preprocessing(cfg, model):
    from timm.data import resolve_model_data_config
    native=resolve_model_data_config(model)
    size=int(cfg['image_size']); expected=tuple(native['input_size'])
    if expected!=(3,size,size): raise ValueError(f'Input size mismatch: {expected} vs {size}')
    for k in ('mean','std'):
        if len(cfg[k])!=3 or any(not math.isclose(float(a),float(b),abs_tol=1e-7,rel_tol=0) for a,b in zip(cfg[k],native[k])): raise ValueError('Normalization mismatch: '+k)
    if cfg['interpolation']!=native['interpolation'] or cfg['interpolation']!='bicubic': raise ValueError('Interpolation mismatch or unsupported by Signs; adapt training and eval jointly')
    return dict(native_input_size=list(expected),native_mean=list(native['mean']),native_std=list(native['std']),native_interpolation=native['interpolation'],native_crop_pct=native.get('crop_pct'),project_resize='direct_square_no_crop')

def build_verified_model(cfg,device='cpu'):
    import timm
    import torch
    if cfg['num_classes']!=43: raise ValueError('Expected 43 classes')
    m=timm.create_model(cfg['model'],pretrained=False,num_classes=43)
    report=validate_preprocessing(cfg,m)
    m=m.to(device).eval()
    with torch.inference_mode(): out=m(torch.zeros(1,3,cfg['image_size'],cfg['image_size'],device=device))
    if tuple(out.shape)!=(1,43) or not torch.isfinite(out).all().item(): raise ValueError('Invalid classifier output')
    report.update(model=cfg['model'],parameters=sum(p.numel() for p in m.parameters()),output_shape=list(out.shape))
    return m,report
