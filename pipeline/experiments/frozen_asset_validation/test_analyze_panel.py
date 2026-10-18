import unittest,hashlib
from analyze_panel import analyze


def fixture():
    return [{'arm':a,'task_id':t,'init_state_index':i,'init_state_sha256':hashlib.sha256(f'{t}/{i}'.encode()).hexdigest(),
             'status':'COMPLETE','success':a=='O'}
            for a in ['O','D3t_rebuild_frozen'] for t in range(10) for i in range(10,15)]


def protocol():
    return {'comparison':{'initial_state_indices':list(range(10,15))},'tasks':[
        {'task_id':t,'state_sha256_10_14':[hashlib.sha256(f'{t}/{i}'.encode()).hexdigest() for i in range(10,15)]}
        for t in range(10)]}


class AnalysisTests(unittest.TestCase):
    def test_fixed_cluster_extreme_and_pair_arithmetic(self):
        summary,pairs,tasks=analyze(fixture(),protocol())
        self.assertEqual(summary['paired_counts']['O_only'],50)
        self.assertEqual(summary['D3t_minus_O'],-1)
        self.assertEqual(summary['paired_task_bootstrap_95_percentile'],[-1,-1])
        self.assertEqual(len(tasks),10)
        self.assertEqual(len(pairs),50)

    def test_incomplete_duplicate_and_mismatched_states_rejected(self):
        for rows in [fixture()[:-1],fixture()+[fixture()[0]]]:
            with self.assertRaises(ValueError):analyze(rows,protocol())
        rows=fixture();rows[0]['init_state_sha256']='wrong'
        with self.assertRaisesRegex(ValueError,'SHA256'):analyze(rows,protocol())

    def test_invalid_labels_and_wrong_frozen_identity_rejected(self):
        for value in [2,.9,'true']:
            rows=fixture();rows[0]['success']=value
            with self.assertRaisesRegex(ValueError,'success must'):analyze(rows,protocol())
        rows=fixture()
        for r in rows:r['init_state_sha256']='a'*64
        with self.assertRaisesRegex(ValueError,'frozen protocol'):analyze(rows,protocol())


if __name__=='__main__':unittest.main()
