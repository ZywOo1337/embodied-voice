#!/usr/bin/env python3
"""MIGU-inspired, single-round symbolic comparison. Never connects a robot.

This is NOT MIGU's original code or a full reproduction. The paper's VLM,
gesture geometry, manipulation planner and original data are not provided.
Plan choice and evidence are defined in docs and result metadata below.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import math
import random
import sys
from time import perf_counter

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from embodied_voice.channel import ResponseChannel
from embodied_voice.execution import SymbolicExecutor
from embodied_voice.experiment import _stable_seed
from embodied_voice.loss import is_feasible, outcome_loss, plan_loss
from embodied_voice.models import Candidate, Plan, normalize
from embodied_voice.policy import choose, posterior, ImpossibleObservationError
from embodied_voice.scenarios import load_cases

CONFIGS = ('ideal_identity', 'noisy_identity', 'ideal_task', 'noisy_task')
SYSTEM_CONFIGS = ('consequence_one_round', 'consequence_three_rounds')


def retained(candidates, threshold=.9):
    """MIGU section IV-D: descending top candidates reaching 90%, normalized."""
    out=[]; total=0.
    for c in sorted(normalize(candidates), key=lambda c: (-c.weight,c.intent.id)):
        out.append(c); total+=c.weight
        if total >= threshold-1e-12: break
    return normalize(out),total


def top(candidates):
    return min(candidates,key=lambda c:(-c.weight,c.intent.id))


def identity_channel(labels):
    return ResponseChannel({s:{s:1.} for s in labels},'synthetic_ideal_planning')


def update(candidates,q,observed,channel):
    weights=[c.weight*channel.likelihood(q.answers[c.intent.id],observed) for c in candidates]
    if sum(weights) <= 1e-15:return None
    return normalize([Candidate(c.intent,w) for c,w in zip(candidates,weights)])


def terminal_value(candidates, scene, objective):
    """Both objectives execute MAP. Identity earns 1 if ID correct, else 0.

    Task objective is negative expected symbolic loss for the same MAP plan.
    An infeasible/unsupported MAP plan incurs 1 unit (not an actual action).
    """
    chosen=top(candidates).intent
    if objective=='identity':return max(c.weight for c in candidates)
    plan=Plan(chosen.id,chosen.effects,scene.version,preserve=chosen.preserve)
    if chosen.unknown or not chosen.effects or not is_feasible(plan,scene):return -1.
    return -sum(c.weight*plan_loss(plan,c.intent,scene) for c in candidates)


def question_value(candidates,scene,q,channel,objective):
    val=-q.cost
    for o in channel.observations:
        prob=sum(c.weight*channel.likelihood(q.answers[c.intent.id],o) for c in candidates)
        if prob<=0:continue
        after=update(candidates,q,o,channel)
        if after is None:raise AssertionError('positive-probability observation had zero posterior')
        val+=prob*terminal_value(after,scene,objective)
    return val


def choose_one(public, config, budget):
    """Decision sees public estimates only; no private truth or actual channel."""
    channel_kind, objective=config.split('_',1)
    cs,retained_mass=retained(public.candidates)
    direct=terminal_value(cs,public.scene,objective)
    best=direct; chosen=None; considered=[]
    for q in public.questions:
        labels=sorted({q.answers[c.intent.id] for c in cs if c.weight>0})
        if len(labels)!=2 or public.question_seconds[q.id]>budget+1e-12:continue
        ch=identity_channel(labels) if channel_kind=='ideal' else public.channels[q.id]
        v=question_value(cs,public.scene,q,ch,objective)
        considered.append({'id':q.id,'labels':labels,'query_value':v,'cost':q.cost})
        if v>best+1e-12:best=v;chosen=q
    return cs, retained_mass, chosen, direct, best, considered


def actual_channels(case):
    """Optional synthetic environment-only ground truth, not supplied to planner."""
    payload=case.metadata.get('actual_channels')
    if payload is None:return case.public.channels
    return {k:ResponseChannel.from_dict(v) if 'matrix' in v else ResponseChannel(v,'environment_only_synthetic')
            for k,v in payload.items()}


def sample_response(case,q,channel,seed,occurrence=0):
    """Truth and environment distribution are used only by the sampler.

    The paired key deliberately omits condition when generated input supplies
    one, preserving common random numbers across conditions and strategies.
    """
    meaning=q.answers[case.private.intent_id]
    key=case.metadata.get('paired_case_id',case.id)
    u=random.Random(_stable_seed(seed,key,q.id,occurrence)).random();cumulative=0.
    labels=sorted(channel.matrix[meaning])
    for observed in labels:
        cumulative+=channel.likelihood(meaning,observed)
        if u<cumulative:return observed
    return labels[-1]


def run_one(case,config,budget,seed):
    begin=perf_counter(); public=case.public; scene=public.scene.copy()
    if not scene.reliable or scene.age_seconds>2:
        return {'outcome':'needs_observation','executed':False,'success':False,'wrong':False,
                'questions':0,'question_id':None,'observed':None,'compute_seconds':perf_counter()-begin}
    cs,mass,q,direct,best,considered=choose_one(public,config,budget)
    observed=None; impossible=False; duration=0.
    if q is not None:
        duration=public.question_seconds[q.id]
        observed=sample_response(case,q,actual_channels(case)[q.id],seed)
        labels=sorted({q.answers[c.intent.id] for c in cs if c.weight>0})
        ch=identity_channel(labels) if config.startswith('ideal_') else public.channels[q.id]
        after=update(cs,q,observed,ch)
        if after is None:impossible=True
        else:cs=after
    execution=None; executor=None;truth=next(c.intent for c in public.candidates if c.intent.id==case.private.intent_id)
    if not impossible:
        intent=top(cs).intent
        plan=Plan(intent.id,intent.effects,scene.version,preserve=intent.preserve)
        if not intent.unknown and intent.effects and is_feasible(plan,scene):
            executor=SymbolicExecutor(scene)
            execution=executor.execute(plan,f'migu-comparison:{case.id}:{seed}')
    executed=execution is not None and execution.status!='rejected'
    loss=outcome_loss(public.scene,executor.scene,truth) if executed else None
    success=case.private.task_class=='actionable' and executed and execution.status=='succeeded' and loss==0
    wrong=executed and execution.status=='succeeded' and loss!=0
    outcome='success' if success else 'wrong_execution' if wrong else 'deferred' if not executed else 'execution_failed'
    return {'outcome':outcome,'executed':executed,'success':success,'wrong':wrong,
            'questions':int(q is not None),'question_id':q.id if q else None,'observed':observed,
            'question_seconds':duration,'impossible_observation':impossible,
            'retained_probability_mass':mass,'retained_ids':[c.intent.id for c in retained(public.candidates)[0]],
            'final_weights':{c.intent.id:c.weight for c in cs},'direct_value':direct,'best_value':best,
            'considered':considered,'compute_seconds':perf_counter()-begin,'loss':loss}


def run_system(case,config,budget,seed):
    """Run the actual project's choose/posterior, with private channel separated."""
    started=perf_counter(); public=case.public; before=public.scene.copy()
    executor=SymbolicExecutor(before);cs=normalize(list(public.candidates));initial=list(cs)
    max_rounds=1 if config=='consequence_one_round' else 3
    elapsed=0.;asked=0;occurrences={};trace=[];execution=None;terminal='defer'; reason=''
    for turn in range(max_rounds+1):
        remaining=max(0.,budget-elapsed)
        available=([q for q in public.questions if public.question_seconds[q.id]<=remaining+1e-12]
                   if asked<max_rounds else [])
        decision=choose(cs,executor.scene,available,public.channels)
        ev={'turn':turn,'kind':decision.kind,'reason':decision.reason,'candidate_weights':{c.intent.id:c.weight for c in cs}}
        if decision.kind=='ask':
            q=decision.question;occurrence=occurrences.get(q.id,0);occurrences[q.id]=occurrence+1
            observed=sample_response(case,q,actual_channels(case)[q.id],seed,occurrence)
            elapsed+=public.question_seconds[q.id];asked+=1
            ev.update({'question_id':q.id,'observed_response':observed,'question_occurrence':occurrence})
            try:cs=posterior(cs,q,observed,public.channels[q.id])
            except ImpossibleObservationError:
                terminal='defer';reason='impossible_response_needs_new_evidence';trace.append(ev);break
            trace.append(ev);continue
        if decision.kind=='execute':
            execution=executor.execute(decision.plan,f'paper-system:{case.id}:{seed}')
        trace.append(ev);terminal=decision.kind;reason=decision.reason;break
    truth=next(c.intent for c in initial if c.intent.id==case.private.intent_id)
    executed=execution is not None and execution.status!='rejected'
    loss=outcome_loss(before,executor.scene,truth) if executed else None
    success=case.private.task_class=='actionable' and executed and execution.status=='succeeded' and loss==0
    wrong=executed and execution.status=='succeeded' and loss!=0
    outcome='success' if success else 'wrong_execution' if wrong else 'needs_observation' if terminal=='reobserve' else 'deferred' if not executed else 'execution_failed'
    return {'outcome':outcome,'executed':executed,'success':success,'wrong':wrong,
            'questions':asked,'question_id':next((x['question_id'] for x in trace if 'question_id' in x),None),
            'observed':next((x['observed_response'] for x in trace if 'observed_response' in x),None),
            'question_seconds':elapsed,'compute_seconds':perf_counter()-started,'loss':loss,
            'terminal_reason':reason,'trace':trace}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cases',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--repeats',type=int,default=10);ap.add_argument('--seed',type=int,default=20261027)
    ap.add_argument('--budget',type=float,default=6);ap.add_argument('--policies',choices=['matched','system'],default='matched');args=ap.parse_args()
    if args.repeats<1 or args.budget<0:raise ValueError('repeats and budget out of range')
    cases=load_cases(args.cases);episodes=[]
    if len({c.id for c in cases})!=len(cases):raise ValueError('duplicate case id')
    for c in cases:
        for trial in range(args.repeats):
            seed=_stable_seed(args.seed,c.metadata.get('paired_case_id',c.id),trial)
            for config in (CONFIGS if args.policies=='matched' else SYSTEM_CONFIGS):
                ep=(run_one(c,config,args.budget,seed) if args.policies=='matched' else run_system(c,config,args.budget,seed))
                ep.update({'case_id':c.id,'trial':trial,'policy':config,'task_class':c.private.task_class,
                           'case_group':c.metadata.get('group_id'),'episode_seed':str(seed)})
                episodes.append(ep)
    summary=[]
    for config in (CONFIGS if args.policies=='matched' else SYSTEM_CONFIGS):
        es=[e for e in episodes if e['policy']==config and e['task_class']=='actionable'];n=len(es)
        summary.append({'policy':config,'n':n,'success':sum(e['success'] for e in es),'wrong':sum(e['wrong'] for e in es),
                        'not_executed':sum(not e['executed'] for e in es),'failed':sum(e['executed'] and not e['success'] and not e['wrong'] for e in es),
                        'questions':sum(e['questions'] for e in es),'impossible_observations':sum(e.get('impossible_observation',False) for e in es),
                        'compute_seconds_total':sum(e['compute_seconds'] for e in es),'interaction_seconds_total':sum(e.get('question_seconds',0) for e in es)})
    payload={'schema_version':1,'config':vars(args),'case_count':len(cases),
       'dataset_sha256':hashlib.sha256(Path(args.cases).read_bytes()).hexdigest(),
       'scope':'synthetic_symbolic_MIGU_section_IV_D_inspired_not_original_implementation_or_full_reproduction',
       'method':{'common':('90% retained belief, one binary nonempty partition, one round, MAP execution, same cost and budget' if args.policies=='matched' else 'original project choose and posterior; full beliefs, original question set, may execute or defer; one or three rounds'),
                 'ideal_identity':'MIGU-inspired ideal response planning, ideal posterior, identity reward',
                 'noisy_identity':'same identity reward and execution, but public noisy channel used in planning and posterior',
                 'ideal_task':'same ideal response channel, symbolic task loss instead of identity reward',
                 'noisy_task':'same public noisy channel, symbolic task loss instead of identity reward',
                 'consequence_one_round':'project choose/posterior, all candidate mass, any declared question, one round',
                 'consequence_three_rounds':'project choose/posterior, all candidate mass, any declared question, up to three rounds',
                 'actual_channel':'metadata.actual_channels if provided; else public.channels; public matrices are oracle-known when identical',
                 'impossible_response':'defer rather than inventing an impossible posterior',
                 'sampling':'case/trial/question/occurrence keyed random stream; different chosen questions may use different draws',
                 'out_of_scope':'VLM and gesture grounding, raw audio, author implementation, physical robot, environment collision verification',
                 'claim':'retained or freshly generated synthetic fixtures, not independent real speakers or published-paper ranking'},
       'summary':summary,'episodes':episodes}
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError('refuse to overwrite evaluation output')
    out.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
