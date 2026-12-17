import unittest
from unittest.mock import patch
from src import closed_loop_v1 as cl
class IntegrationTests(unittest.TestCase):
    def test_fixed_bank_is_not_an_event_input(self):
        self.assertEqual(len(cl.BANK),4)
        self.assertEqual(set(cl.gate_metrics.__code__.co_varnames[:cl.gate_metrics.__code__.co_argcount]),{'model','ctx','device'})
    def test_bank_mean_and_separate_clean(self):
        calls=[]
        def evaluate(*a):
            calls.append(a[-2]); v=.9 if len(calls)==1 else .8
            return {'accuracy':v,'macro_f1':v},[],[]
        with patch.object(cl,'checked_eval',evaluate):
            clean,bank,parts=cl.gate_metrics(None,{'root':None,'gate':None,'cfg':None},None)
        self.assertEqual(clean['accuracy'],.9); self.assertAlmostEqual(bank['accuracy'],.8)
        self.assertEqual(len(parts),4); self.assertEqual(calls[1:],cl.BANK)
    def test_strict_environment_guard(self):
        with patch.dict(cl.os.environ,{'CUBLAS_WORKSPACE_CONFIG':''}):
            with self.assertRaises(RuntimeError):cl.strict_determinism()
