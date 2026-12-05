import json,tempfile,unittest
from pathlib import Path
from verify_traces import verify_episode


def fixture():
    episode={'arm':'O','task_id':0,'init_state_index':10,'episode_id':'t00_i10','goal_bodies':{'can':'can_main'},
             'goal_sites':{},'control_steps':11,'policy_frames':1,'success':True}
    key={k:episode[k] for k in ['arm','task_id','init_state_index','episode_id']}
    records=[{**key,'kind':'step','step_index':i,'phase':'warmup' if i<10 else 'policy','action':[0]*7,
              'time_s':(i+1)*.05,'objects':{'can':{'position':[0,0,0],'rotation':[[1,0,0],[0,1,0],[0,0,1]]}},
              'regions':{},'done':i==10} for i in range(11)]
    return episode,records


class TraceAdmissionTests(unittest.TestCase):
    def run_fixture(self,episode,records):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'trace.jsonl';p.write_text('\n'.join(json.dumps(r) for r in records))
            return verify_episode(p,episode)

    def test_terminal_label_and_unique_control_steps(self):
        episode,records=fixture()
        self.assertEqual(self.run_fixture(episode,records)['steps'],11)
        records[-1]['step_index']=9
        with self.assertRaisesRegex(ValueError,'duplicate/missing'):self.run_fixture(episode,records)

    def test_false_label_and_geometry_gap_rejected(self):
        episode,records=fixture();episode['success']=False
        with self.assertRaisesRegex(ValueError,'success differs'):self.run_fixture(episode,records)
        episode,records=fixture();records[-1]['objects']={}
        with self.assertRaisesRegex(ValueError,'incomplete goal geometry'):self.run_fixture(episode,records)


if __name__=='__main__':unittest.main()
