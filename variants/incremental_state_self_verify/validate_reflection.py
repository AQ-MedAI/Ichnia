"""Exercise the real bounded orchestration with deterministic model/tool doubles; no network/CUDA."""
import ast
import asyncio
import copy
from dataclasses import dataclass
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
import sys

ROOT=Path(__file__).resolve().parents[2]

def classes(ast_only=False):
    if not ast_only:
        sys.path.insert(0,str(ROOT/'harness'))
        from recipe.web_search.agent.orchestrator import WebSearchTaskOrchestrator,SelfVerificationVerdict
        from recipe.web_search.agent.prompts import FORMAT_ERROR_MESSAGE
        return WebSearchTaskOrchestrator,SelfVerificationVerdict,FORMAT_ERROR_MESSAGE
    source=ast.parse((ROOT/'harness/recipe/web_search/agent/orchestrator.py').read_text())
    names={'_maybe_apply_self_verification','_run_self_verification_reanswer_attempt',
           '_run_self_verification_auxiliary_attempt','_build_self_verification_reanswer_task',
           '_self_verification_settings','_build_self_verification_task'}
    original=next(n for n in source.body if isinstance(n,ast.ClassDef) and n.name=='WebSearchTaskOrchestrator')
    selected=[copy.deepcopy(n) for n in original.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in names]
    cl=ast.ClassDef(name='WebSearchTaskOrchestrator',bases=[],keywords=[],body=selected,decorator_list=[])
    tree=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),cl],type_ignores=[])
    ns={'json':json,'FORMAT_ERROR_MESSAGE':'FORMAT_ERROR','_SELF_VERIFICATION_TRACE_DIR':'self_verification'}
    exec(compile(ast.fix_missing_locations(tree),'<actual-source-methods>','exec'),ns)
    return ns['WebSearchTaskOrchestrator'],SimpleNamespace,'FORMAT_ERROR'

def validate_variant_configs():
    probe = """
import json
from pathlib import Path
import yaml
import protocol
from recipe.web_search.config import WebSearchEvalConfig
variant = protocol.VARIANTS[0]
template = yaml.safe_load((Path(protocol.SUITE_PATH).parent / 'template.yaml').read_text())
value = protocol.config(template, variant=variant, endpoint='http://127.0.0.1:9990',
                        summary_endpoint='http://127.0.0.1:9990', effort=100,
                        dataset_path='/tmp/fixture.jsonl', tokenizer_path='/tmp/weights')
parsed = WebSearchEvalConfig.model_validate(value, strict=True)
env = protocol.environment({}, trial=1, variant=variant,
                           pack_endpoint='http://127.0.0.1:9991', pack_token='/tmp/fixture.token')
assert parsed.agent.retry.max_task_retries == 0
assert parsed.agent.retry.attempt_budget_sweep_enabled is False
assert parsed.agent.max_turns == (650 if variant == 'no_context' else 300)
assert parsed.agent.self_verification.enabled == (variant == 'incremental_state_self_verify')
if variant == 'no_context':
    assert env.get('DEEPSEARCH_RESEARCH_STATE') is None
    assert env['DEEPSEARCH_ANSWER_AT_TOKENS'] == '196608'
else:
    assert env['DEEPSEARCH_RESEARCH_STATE'] == 'autonomous'
    assert env['DEEPSEARCH_STATE_DELTA'] == '1'
if parsed.agent.self_verification.enabled:
    assert parsed.agent.self_verification.max_reanswer_attempts == 3
print(json.dumps({'variant': variant, 'passed': True}))
"""
    for variant in ('no_context', 'incremental_state', 'incremental_state_self_verify'):
        environment = dict(os.environ, ICHNIA_VARIANT_DIR=str(ROOT / 'variants' / variant),
                           PYTHONPATH=str(ROOT / 'deployment') + os.pathsep + str(ROOT / 'harness'),
                           PYTHONDONTWRITEBYTECODE='1')
        environment.pop('ICHNIA_SUITE', None)
        result = subprocess.run([sys.executable, '-c', probe], env=environment,
                                capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise AssertionError(variant + ' config failed: ' + result.stderr)
        assert json.loads(result.stdout)['passed']


async def validate(ast_only=False):
    C,V,FORMAT=classes(ast_only)
    cases=[]
    async def scenario(label,verdicts,answers,expected,nv,na,initial='A0'):
        o=C.__new__(C);o.self_verification_enabled=True;o.self_verification_max_reanswer_attempts=3
        o.self_verification_max_turns=300;o.self_verification_verdict_resample_max_attempts=3
        observed=[];checks=[]
        async def verify(**kw):
            checks.append(kw);v=verdicts[len(checks)-1]
            parsed=None if v=='unparseable' else {'verdict':v,'rationale':'CHECK_CONDITION_'+str(len(checks))}
            return dict(verdict=V(verdict=v,parsed=parsed,raw_content=json.dumps(parsed),parse_error=None if parsed else 'unparseable'),record={'verdict':v},trace_ref={'task_id':'sv-'+str(len(checks))})
        async def auxiliary(**kw):
            observed.append(kw)
            return SimpleNamespace(output=answers[len(observed)-1],reason='assistant_final_answer',num_turns=2)
        async def choose(**kw):
            pool=[c for c in kw['candidates'] if c['usable']]
            selected=pool[-1]
            return dict(answer=selected['answer'],source=selected['source'],record=dict(decision_type='fixture_latest'))
        o._run_forced_candidate_selection=choose
        o._run_self_verification_round=verify;o._run_self_verification_auxiliary_attempt=auxiliary
        o._auxiliary_task_id=lambda task_id,suffix:task_id+'__'+suffix
        o._retry_output_status=lambda output:'ok' if output and output!=FORMAT else 'empty'
        o._auxiliary_trace_ref=lambda **kw:kw
        o._copy_result_with_self_verification=lambda result,**kw:SimpleNamespace(output=kw['output'],metadata=kw['self_verification_metadata'])
        traces=[];o._write_self_verification_metadata_to_trace=lambda **kw:traces.append(kw)
        r=await o._maybe_apply_self_verification(result=SimpleNamespace(output=initial,metadata={}),canonical_task_id='question_attempt-1',original_task='QUESTION_ONLY')
        assert r.output==expected,(label,r.output,expected)
        assert len(checks)==nv and len(observed)==na,(label,len(checks),len(observed))
        assert na<=3 and nv<=3
        for i,a in enumerate(observed):
            assert a['task_id'].endswith('sv-reanswer-'+str(i+1))
            assert 'QUESTION_ONLY' in a['task'] and 'Previous candidate (untrusted)' in a['task']
            assert 'Self-verification feedback (untrusted)' in a['task']
            assert a['current_task_for_summary']=='QUESTION_ONLY'
            assert 'ground_truth' not in a['task']
        if nv:
            assert r.metadata['answer_attempts_used']==1+na
            assert r.metadata['answer_attempts_cap']==4 and not r.metadata['selection_uses_ground_truth']
            assert traces and len(r.metadata['auxiliary_trace_refs'])==nv+na
        cases.append(label)
    await scenario('first_answer_passes',['correct'],[],'A0',1,0)
    await scenario('reject_then_accept',['incorrect','correct'],['A1'],'A1',2,1)
    await scenario('all_rejected_exactly_four_candidates',['incorrect']*3,['A1','A2','A3'],'A3',3,3)
    await scenario('third_check_passes',['incorrect','incorrect','correct'],['A1','A2'],'A2',3,2)
    await scenario('unparseable_does_not_pass_or_overrun',['unparseable']*3,['A1','A2','A3'],'A3',3,3)
    await scenario('empty_reanswers_consume_budget_keep_latest',['incorrect']*3,['A1','',''],'A1',3,3)
    await scenario('format_error_reanswer_keeps_initial',['incorrect']*3,[FORMAT]*3,'A0',3,3)
    await scenario('empty_initial_has_no_reflection',[],[],'',0,0,initial='')
    await scenario('format_error_initial_has_no_reflection',[],[],FORMAT,0,0,initial=FORMAT)
    # Run the real auxiliary function: reset isolation, exactly one raw attempt,
    # begin/end balancing, and restore the outer state on success and exceptions.
    for fail in [False,True]:
        o=C.__new__(C);events=[];o._current_task='outer';state={'used_queries':{'old':1}}
        o._snapshot_attempt_mutable_state=lambda:copy.deepcopy(state)
        def reset():state.clear();state['fresh']=True;events.append('reset')
        def restore(saved):state.clear();state.update(saved);events.append('restore')
        o._reset_attempt_state=reset;o._restore_attempt_mutable_state=restore
        class Tools:
            async def begin_task(self,**kw):events.append('begin')
            async def end_task(self,**kw):events.append('end')
        o.tool_manager=Tools()
        async def raw(*args,**kw):
            assert state=={'fresh':True};assert o._current_task=='question'
            events.append('raw')
            if fail:raise RuntimeError('model failure')
            return SimpleNamespace(output='answer')
        o._run_single_attempt=raw
        try:
            await o._run_self_verification_auxiliary_attempt(task='task',task_id='aux',current_task_for_summary='question',extra_trace_metadata={},runtime_config_overrides=None)
        except RuntimeError:
            assert fail
        else:assert not fail
        assert events==['reset','begin','raw','end','restore'] and state=={'used_queries':{'old':1}} and o._current_task=='outer'
        cases.append('auxiliary_state_restored_'+('error' if fail else 'success'))
    if not ast_only:
        from recipe.web_search.config import AgentRetryConfig,SelfVerificationConfig
        for value in [4,-1]:
            try:SelfVerificationConfig(max_reanswer_attempts=value)
            except ValueError:pass
            else:raise AssertionError('invalid reflection budget accepted')
        assert AgentRetryConfig(max_task_retries=1).max_task_retries == 1
        assert AgentRetryConfig(attempt_budget_sweep_enabled=True).attempt_budget_sweep_enabled
        assert SelfVerificationConfig().enabled is False
        assert SelfVerificationConfig().max_reanswer_attempts == 3
        validate_variant_configs()
        for text,v in [('garbage','unparseable'),('{"verdict":"incorrect","rationale":"date mismatch"}','incorrect'),('{"verdict":"correct","rationale":"all conditions met"}','correct')]:
            assert C._parse_self_verification_verdict(text).verdict==v
        cases+=['schema_bound_0_to_3','shared_defaults_configurable','three_variant_budget_contracts','real_verdict_parser']
    if not ast_only:
        import validate_forced_selection
        forced = await validate_forced_selection.validate()
        assert forced['passed']
        cases.extend('forced-choice/' + label for label in forced['cases'])
    return dict(passed=True,cases=cases,count=len(cases),mode='ast-source' if ast_only else 'actual-runtime-import',external_requests=0,cuda=False)

if __name__=='__main__':
    print(json.dumps(asyncio.run(validate('--ast-only' in sys.argv)),ensure_ascii=False))
