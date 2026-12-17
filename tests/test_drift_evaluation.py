import unittest, copy
import numpy as np
import pandas as pd
from src.drift_evaluation import *

class EvaluationTests(unittest.TestCase):
    def test_confusion(self):
        r=confusion_metrics([1,1,0,0,0],[1,0,1,0,0]); self.assertEqual((r['tp'],r['fp'],r['tn'],r['fn']),(1,1,2,1)); self.assertAlmostEqual(r['fpr'],1/3); self.assertEqual(r['f1'],.5)
        self.assertIsNone(confusion_metrics([0],[0])['recall']); self.assertIsNone(confusion_metrics([0],[0])['precision'])
    def test_delay_and_missed(self):
        d=pd.DataFrame([dict(stream_seed=7,scenario='recurring',batch_id=b,visual_positive=episode_id('recurring',b) is not None,detected=b in [3,5,6,10]) for b in range(1,13)])
        e=episode_metrics(d); self.assertEqual(e.detected.tolist(),[True,True,False,False]); self.assertEqual(e.delay_windows[:2].tolist(),[1,0]); self.assertTrue(e.delay_windows[2:].isna().all()); self.assertEqual(e.repeated_alarms.tolist(),[0,1,0,0])
        r=summarize(d.assign(extraction_seconds=1.,latency_ms=10.,monitoring_seconds=1.01,peak_reserved_vram_mib=100.,process_rss_mib=100.),e,[]).iloc[0]; self.assertEqual(r.episodes_missed,2); self.assertEqual(r.mean_delay_detected_windows,.5)
    def test_sampling_label_blind(self):
        f=pd.DataFrame([dict(image_id=f'{g}_{i}',group_id=str(g),path='a.png',role='adaptation_stream',batch_id=2,label=g%43) for g in range(19) for i in range(30)])
        a=select_window(f,7,2); b=select_window(f.iloc[::-1].assign(label=42),7,2); self.assertEqual(a.image_id.tolist(),b.image_id.tolist()); self.assertEqual(len(a),144); self.assertEqual(a.groupby('group_id').size().tolist(),[8]*18)
        with self.assertRaises(ValueError): select_window(f.assign(role='official_test'),7,2)
    def test_episode_definitions(self):
        self.assertEqual([sum(episode_id(s,b) is not None for b in range(1,13)) for s in SCENARIOS],[0,9,9,8])
    def test_packet_guards(self):
        ident={'id':'toy'}; r=dict(score=.1,threshold=.1,detected=False,n_ref=512,n_query=144,latency_ms=10.,extraction_seconds=1.,monitoring_seconds=1.01); p=dict(identity=ident,result=r); p['packet_sha256']=fingerprint(p); self.assertEqual(checked_packet(p,ident,.1),r)
        with self.assertRaises(ValueError): checked_packet(p,ident,.2)
        bad=copy.deepcopy(p); bad['result']['detected']=True
        with self.assertRaises(ValueError): checked_packet(bad,ident,.1)
    def test_class_mix(self):
        a=pd.DataFrame({'label':[0,0]}); b=pd.DataFrame({'label':[1,1]}); self.assertEqual(class_mix(a,b)['class_tv_reference'],1.); self.assertEqual(class_mix(a,a)['class_tv_reference'],0.)
