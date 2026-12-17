import unittest,torch,timm
from src.architecture_adapters_v1 import MicroViTv2S2
from src.vendor_microvitv2_v1 import MicroViTv2

class ArchitectureAdapterTests(unittest.TestCase):
    def test_native_forward_classifier_and_strict_roundtrip(self):
        torch.set_num_threads(2);torch.manual_seed(7)
        native=MicroViTv2(dims=[128,308,448],depths=[2,7,5],type=['c','c','sdta'],attn_cr=[0,0,.25],patch_size=16,act_layer=torch.nn.SiLU,final_feature=None,distillation=False,num_classes=1000)
        model=timm.create_model('research_microvitv2_s2',pretrained=False,num_classes=1000)
        model.load_state_dict(native.state_dict(),strict=True);native.eval();model.eval();x=torch.rand(2,3,224,224)
        with torch.no_grad():self.assertTrue(torch.equal(native(x),model(x)))
        model.reset_classifier(43);model.train();logits=model(x)
        self.assertEqual(tuple(logits.shape),(2,43));torch.nn.functional.cross_entropy(logits,torch.tensor([0,42])).backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        model.eval();restored=MicroViTv2S2(num_classes=43);restored.load_state_dict(model.state_dict(),strict=True);restored.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(model(x),restored(x)))
            self.assertEqual(tuple(model.forward_head(model.forward_features(x),pre_logits=True).shape),(2,448))
    def test_pretrained_factory_refuses_unverified_automatic_loading(self):
        with self.assertRaises(ValueError):timm.create_model('research_microvitv2_s2',pretrained=True)
