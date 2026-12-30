import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
from score_field_log import intervals

class FieldReport(unittest.TestCase):
    def test_unlabeled_and_transitions(self):
        rows=[dict(t_s=i*.5,state='OK',observer={'label':label},field_present=i!=10,hybrid_present=False)
              for i,label in enumerate(['unknown']+['generator']*5+['drone + generator']*6)]
        a,b=intervals(rows)
        self.assertEqual((a['paired'],a['field']['active']),(1,1))
        self.assertEqual((b['paired'],b['field']['first_active_s']),(2,5.5))
    def test_bpf_matching(self):
        rows=[dict(t_s=i*.5,state='OK',observer={'label':'drone + generator','distance_m':100},
                   hybrid_present=True,field_present=True,bpf_present=None if i==4 else True) for i in range(7)]
        report,=intervals(rows)
        self.assertEqual(report['paired'],2)
        self.assertEqual(report['bpf_unavailable'],1)
        self.assertEqual(report['bpf']['first_active_s'],2.5)
