import unittest
import numpy as np
from targeted_audit_policy import select_recheck_rows

class SharedAuditTests(unittest.TestCase):
    def test_global_cap_not_per_side(self):
        n=440
        a=np.arange(n)<220
        x=select_recheck_rows(a,~a,np.r_[np.full(220,-1),np.ones(220)],200)
        self.assertEqual(len(x),200)
        self.assertEqual(len(set(x)),200)

    def test_prefers_disagreement_on_both_sides(self):
        x=select_recheck_rows([True,True,False,False,False],
                              [False,False,True,True,False],[-3,3,-4,4,999],2)
        self.assertEqual(x.tolist(),[3,0])

    def test_no_candidates_and_zero_budget(self):
        self.assertEqual(select_recheck_rows([False],[False],[1],200).tolist(),[])
        self.assertEqual(select_recheck_rows([False],[True],[1],0).tolist(),[])

    def test_collision_is_rejected(self):
        with self.assertRaises(ValueError):
            select_recheck_rows([True],[True],[0],200)

if __name__=='__main__':
    unittest.main()
