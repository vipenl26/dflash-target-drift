"""Check sequence alignment and pooled drift monitoring independent of model code."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from prefix_training import block_inputs, pooled_costs


class TrainingContracts(unittest.TestCase):
    def test_logits_predict_each_proposal_after_context_and_previous_proposals(self):
        tokens,positions,ids=block_inputs(dict(prefix_ids=[10,11,12],proposal_ids=[20,21,22]),'cpu')
        self.assertEqual(tokens.tolist(),[[10,11,12,20,21]])
        self.assertEqual(ids.tolist(),[[20,21,22]])
        self.assertEqual(positions.tolist(),[2,3,4])
        for index,position in enumerate(positions.tolist()):
            self.assertEqual(tokens[0,:position+1].tolist(),[10,11,12]+[20,21,22][:index])

    def test_tail_is_pooled_by_positions_instead_of_mean_of_block_tails(self):
        # Two blocks of different lengths; one rare large drift must be retained.
        metrics=pooled_costs([0]*9+[1],.1)
        self.assertAlmostEqual(metrics['mean_kl'],.1)
        self.assertAlmostEqual(metrics['tail_kl'],1)
        self.assertEqual(metrics['positions'],10)

    def test_monitor_rejects_nonfinite_negative_and_empty_costs(self):
        for values in [[],[float('nan')],[-1]]:
            with self.subTest(values=values),self.assertRaises(ValueError):
                pooled_costs(values,.1)


if __name__=='__main__': unittest.main()
