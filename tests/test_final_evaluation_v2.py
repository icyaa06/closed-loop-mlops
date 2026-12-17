import unittest
from src.final_evaluation_v2 import require_case,ordered_groups
class FinalCaseTests(unittest.TestCase):
    def test_primary_before_secondary_without_losing_groups(self):
        groups={'a_held':[{'condition':{'corruption':'fog'}}],'z_primary':[{'condition':{'corruption':'clean'}}],'b_primary':[{'condition':{'corruption':'blur'}}]}
        self.assertEqual(ordered_groups(groups),['b_primary','z_primary','a_held'])
    def test_full_mixture_identity_is_required(self):
        clean={'corruption':'clean','severity':0,'mix_high_fraction':None}
        blur={'corruption':'blur','severity':2,'mix_high_fraction':None}
        require_case({'full_cases':[clean,blur]},blur)
        with self.assertRaises(ValueError):require_case({'full_cases':[blur]},dict(blur,mix_high_fraction=.5))
    def test_bool_severity_is_not_accepted(self):
        c={'corruption':'clean','severity':False,'mix_high_fraction':None}
        with self.assertRaises(ValueError):require_case({'full_cases':[c]},c)
