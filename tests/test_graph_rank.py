import unittest

import numpy as np

from graph_rank import DAY, EVENT, FEATURES, Snapshot, metrics


class GraphRankTests(unittest.TestCase):
    def test_future_messages_are_neither_edges_nor_exclusions(self):
        past = [(4, -2*DAY, 10, 3)]
        past += [(4, -DAY-i, 11, 1) for i in range(260, 0, -1)]
        past += [(7, -DAY-100, 11, 1), (7, -DAY-50, 12, 3)]
        past = sorted(past)
        future = [(4,-DAY+1,12,3),(8,-DAY+2,11,1),(8,-DAY+3,13,3)]
        snapshots = [Snapshot(np.array(sorted(rows),dtype=EVENT),10,np.ones(5,dtype=int),-1)
                     for rows in (past,past+future)]
        try:
            actual = [s.candidates(4,11) for s in snapshots]
            np.testing.assert_array_equal(actual[0][0],actual[1][0])
            np.testing.assert_array_equal(actual[0][1],actual[1][1])
            ids,x = actual[1]
            self.assertEqual(set(ids),{12,13,14})
            self.assertGreater(x[ids==12,FEATURES.index("anchor_contact_edge")].item(),0)
            self.assertEqual(x[ids==13,FEATURES.index("anchor_contact_edge")].item(),0)
        finally:
            for s in snapshots:
                s.close()

    def test_empty_eligible_market(self):
        s = Snapshot(np.array([(2,-50,0,1)],dtype=EVENT),0,np.ones(1),0)
        try:
            ids,x = s.candidates(2,0)
            self.assertEqual(len(ids),0)
            self.assertEqual(x.shape,(0,len(FEATURES)))
        finally:
            s.close()

    def test_missed_positives_stay_in_denominators(self):
        x = np.zeros((3,len(FEATURES)),dtype="f4")
        x[:,0] = (1,0,1)
        x[:,1] = (1,2,1)
        data = (x,np.array([False,True,False]),np.array([2,1]),np.array([2,1]))
        base = metrics("repeat_local",data,{},1)
        graph = metrics("graph",data,{},1)
        self.assertEqual(base["recall100"],0)
        self.assertEqual(graph["recall100"],.25)
        self.assertAlmostEqual(graph["ndcg10"],.5/(1+1/np.log2(3)))
        self.assertEqual(graph["ndcg10"],graph["oracle_ndcg10"])
