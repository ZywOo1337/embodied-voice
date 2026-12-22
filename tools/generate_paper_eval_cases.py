"""Build the preregistered same-template synthetic paper-comparison cases.

This generator only materializes private ground truth for the environment;
it never evaluates any policy or adapts the seed based on outcomes.
"""
from pathlib import Path
import hashlib
import json
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from embodied_voice.research_data import _family_contexts, GENERATOR_VERSION
from embodied_voice.scenarios import Case, PrivateTruth, PublicInput, case_to_dict, symmetric_channel

OUT = ROOT / 'data' / 'paper_comparison_20261027'
PRE_REG = ROOT / 'docs' / '论文对照新合成场景评测预案.md'
SEED = 731951
DOMAINS = ('board', 'sorting')
REGIMES = {
    'clean': ((0., 0., 0.), (0., 0., 0.)),
    'moderate': ((0.05, 0.20, 0.35), (0.05, 0.20, 0.35)),
    'severe': ((0.15, 0.35, 0.45), (0.15, 0.35, 0.45)),
    'mismatch': ((0.05, 0.20, 0.35), (0.15, 0.35, 0.45)),
}

def main():
    paths = [OUT / f'cases.{r}.jsonl' for r in REGIMES] + [OUT/'manifest.json']
    if any(path.exists() for path in paths):
        raise FileExistsError('A case or manifest exists; choose a new frozen output directory')
    if not PRE_REG.is_file(): raise FileNotFoundError('Missing preregistered protocol')
    contexts = []
    for domain_index, domain in enumerate(DOMAINS):
        for family_index in range(6):
            family = f'paper_eval_20261027_{domain}_family_{family_index:02d}'
            rng = random.Random(SEED + domain_index*100003 + family_index*101)
            contexts.extend(_family_contexts(domain, family, 'test', rng))
    OUT.mkdir(parents=True, exist_ok=True)
    counts={}; hashes={}; family_ids=set()
    for regime,(estimates,actuals) in REGIMES.items():
        cases=[]
        for ctx in contexts:
            estimated_channels={}; actual_channels={}
            for index, question in enumerate(ctx.questions):
                labels=sorted(set(question.answers.values()))
                estimated_channels[question.id]=symmetric_channel(labels, estimates[index%3] if len(labels)>1 else 0., provenance='synthetic_predeclared_estimated_'+regime)
                actual_channels[question.id]=symmetric_channel(labels, actuals[index%3] if len(labels)>1 else 0., provenance='synthetic_environment_actual_'+regime)
            public=PublicInput(ctx.scene.copy(), list(ctx.candidates), list(ctx.questions), estimated_channels,
                '合成候选契约，没有真实音频转写。', 'synthetic_semantic_hypotheses_not_asr',
                {q.id:2.0+0.5*i for i,q in enumerate(ctx.questions)}, {})
            for candidate, count in zip(ctx.candidates, ctx.target_counts):
                key = f'{ctx.id}_{candidate.intent.id}'
                metadata={'synthetic':True,'source':GENERATOR_VERSION,'split':'new_same_template_test',
                    'group_id':ctx.family_id,'scene_family_id':ctx.family_id,'template_family_id':ctx.family_id,
                    'domain':ctx.domain,'pattern':ctx.pattern,'declared_prior_count':count,
                    'regime':regime,'paired_case_id':key,'actual_channels':{q:c.to_dict() for q,c in actual_channels.items()},
                    'independent_real_observation':False,'robot_connected':False}
                cases.append(Case(f'{regime}_{key}',public,PrivateTruth(candidate.intent.id),metadata))
                family_ids.add(ctx.family_id)
        text=''.join(json.dumps(case_to_dict(c),ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n' for c in cases)
        path=OUT/f'cases.{regime}.jsonl'
        with path.open('x',encoding='utf8',newline='\n') as f:f.write(text)
        counts[regime]=len(cases); hashes[path.name]=hashlib.sha256(text.encode('utf8')).hexdigest()
    generator=Path(__file__).read_bytes()
    source=(ROOT/'src'/'embodied_voice'/'research_data.py').read_bytes()
    manifest={'scope':'new procedural families with reused templates; no independent real people, speech, or physical robots',
        'seed':SEED,'families_per_domain':6,'family_ids':sorted(family_ids),'context_count':len(contexts),
        'case_count_by_regime':counts,'case_sha256':hashes,'protocol_sha256':hashlib.sha256(PRE_REG.read_bytes()).hexdigest(),
        'generator_sha256':hashlib.sha256(generator).hexdigest(),'family_generator_sha256':hashlib.sha256(source).hexdigest(),
        'channel_boundary':'public.channels are planning/update estimates; metadata.actual_channels are for environmental sampling only',
        'evaluation_policy':'generation fixed before results; not an external or unseen-template benchmark'}
    with (OUT/'manifest.json').open('x',encoding='utf8',newline='\n') as f:json.dump(manifest,f,ensure_ascii=False,sort_keys=True,indent=2);f.write('\n')
    print(json.dumps({'case_count_by_regime':counts,'family_count':len(family_ids),'context_count':len(contexts),'sha256':hashes},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
