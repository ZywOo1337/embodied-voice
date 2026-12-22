import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))
from embodied_voice.models import Candidate
from embodied_voice.scenarios import builtin_cases
from compare_migu_adapted import choose_one, retained, run_one, run_system, sample_response
from embodied_voice.experiment import run_episode
from embodied_voice.scenarios import load_cases


class MiguAdaptationTests(unittest.TestCase):
    def test_retains_minimum_descending_set_and_renormalizes(self):
        case=builtin_cases()[0]
        a,b=case.public.candidates
        chosen,mass=retained([replace(a,weight=.95),replace(b,weight=.05)])
        self.assertEqual([x.intent.id for x in chosen],[a.intent.id])
        self.assertAlmostEqual(mass,.95)
        self.assertAlmostEqual(chosen[0].weight,1.)

    def test_binary_ideal_and_noisy_ranking(self):
        case=builtin_cases()[0]
        ideal=choose_one(case.public,'ideal_identity',6)
        noisy=choose_one(case.public,'noisy_identity',6)
        self.assertEqual(ideal[2].id,'direction')
        self.assertEqual(noisy[2].id,'number')
        self.assertTrue(all(len(item['labels'])==2 for item in ideal[-1]))

    def test_public_decision_is_invariant_to_environment_truth_and_actual_channels(self):
        case=builtin_cases()[0]
        old=choose_one(case.public,'noisy_identity',6)
        case.metadata['actual_channels']={'unused':{'matrix':{'x':{'x':1}}}}
        case.private=replace(case.private,intent_id='right')
        new=choose_one(case.public,'noisy_identity',6)
        self.assertEqual(old[2].id,new[2].id)
        self.assertAlmostEqual(old[4],new[4])

    def test_executes_single_certain_truth_and_scores_final_scene(self):
        case=next(c for c in builtin_cases() if c.id=='board_clear')
        result=run_one(case,'ideal_identity',6,0)
        self.assertEqual(result['outcome'],'success')
        self.assertTrue(result['executed'])
        self.assertEqual(result['loss'],0.)

    def test_unreliable_scene_never_executes(self):
        case=next(c for c in builtin_cases() if c.id=='board_stale')
        for config in ('ideal_identity','noisy_identity','ideal_task','noisy_task'):
            self.assertEqual(run_one(case,config,6,0)['outcome'],'needs_observation')

    def test_project_adapter_matches_existing_episode_when_sampler_shared(self):
        cases=load_cases(ROOT/'data'/'research_v2.synthetic'/'cases.frozen_test.synthetic.jsonl')
        def common_sampler(case,q,channel,seed,occurrence):
            return sample_response(case,q,channel,seed,occurrence)
        with patch('embodied_voice.experiment._sample_observation',new=common_sampler):
            for case in cases:
                for rounds,config in [(1,'consequence_one_round'),(3,'consequence_three_rounds')]:
                    for seed in [0,1,2]:
                        actual=run_system(case,config,6,seed)
                        expected=run_episode(case,policy='consequence',seed=seed,budget_seconds=6,max_turns=rounds)
                        self.assertEqual(actual['outcome'],expected['outcome'])
                        self.assertEqual(actual['questions'],expected['questions_asked'])
                        self.assertEqual([(e['kind'],e.get('question_id'),e.get('observed_response')) for e in actual['trace']],
                                         [(e['kind'],e.get('question_id'),e.get('observed_response')) for e in expected['trace']])


if __name__=='__main__':unittest.main()
