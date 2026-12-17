"""Explicit local factory adapter for author's compatible MicroViTv2-S2.

Source: novendrastywn/MicroViT, commit b394e42765701115347e9ff55e4831d2a450e222.
Preserves upstream feature/BN/SDTA computation; no deployment reparameterization.
The original public .pth is restricted-loaded once and converted to local safetensors.
"""
import torch
from torch import nn
from timm.models import register_model
from .vendor_microvitv2_v1 import MicroViTv2,Classfier

class MicroViTv2S2(MicroViTv2):
    def __init__(self,num_classes=1000):
        super().__init__(dims=[128,308,448],depths=[2,7,5],type=['c','c','sdta'],
            attn_cr=[0,0,.25],patch_size=16,act_layer=nn.SiLU,final_feature=None,
            distillation=False,num_classes=num_classes)
        self.num_features=448
    def reset_classifier(self,num_classes,global_pool=None):
        if global_pool not in (None,'avg'):raise ValueError('Only native average pooling is supported')
        self.num_classes=num_classes
        self.head=Classfier(448,num_classes,distillation=False)
    def get_classifier(self):return self.head.classifier
    def forward_features(self,x):return self.stages(x)
    def forward_head(self,x,pre_logits=False):
        x=self.avgpool_pre_head(x).flatten(1)
        return x if pre_logits else self.head(x)
    def forward(self,x):return self.forward_head(self.forward_features(x))

@register_model
def research_microvitv2_s2(pretrained=False,**kwargs):
    if pretrained:raise ValueError('Load only verified local safetensors explicitly')
    for key in ['pretrained_cfg','pretrained_cfg_overlay','cache_dir']:kwargs.pop(key,None)
    if set(kwargs)-{'num_classes'}:raise ValueError('Unsupported MicroViTv2 factory options: '+str(sorted(kwargs)))
    return MicroViTv2S2(num_classes=kwargs.get('num_classes',1000))
