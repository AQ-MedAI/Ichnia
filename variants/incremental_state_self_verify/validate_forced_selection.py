"""Regression checks for forced pool choice, count limits and checkpoint replay; no API/GPU."""
import ast,asyncio,copy,importlib.util,json,os,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2]

def load_helper():
 p=ROOT/'harness/recipe/web_search/agent/candidate_selection.py'
 sp=importlib.util.spec_from_file_location('forced_selection_under_test',p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m

class FakeClient:
 def __init__(self,answers):self.answers=list(answers);self.calls=[]
 async def acomplete_raw(self,messages,**kw):
  assert kw==dict(tools=None,tool_choice='none',max_tokens_override=8192)
  self.calls.append(copy.deepcopy(messages));value=self.answers.pop(0)
  if isinstance(value,Exception):raise value
  if isinstance(value,str):value=SimpleNamespace(content=value,reasoning_content='brief test reasoning',tool_calls=None)
  return SimpleNamespace(message=value,finish_reason=getattr(value,'finish_reason','stop'))

class MemoryJournal:
 def __init__(self,storage,task,question,pool):
  self.storage=storage;self.identity=(task,question,json.dumps(pool,sort_keys=True))
 def load(self):
  if not self.storage:return None
  assert self.storage['identity']==self.identity,'journal identity mismatch'
  return copy.deepcopy(self.storage['state'])
 def save(self,state):self.storage.update(identity=self.identity,state=copy.deepcopy(state))

def orchestration_class(ast_only):
 if not ast_only:
  sys.path.insert(0,str(ROOT/'harness'))
  from recipe.web_search.agent.orchestrator import WebSearchTaskOrchestrator
  return WebSearchTaskOrchestrator
 source=ast.parse((ROOT/'harness/recipe/web_search/agent/orchestrator.py').read_text())
 cls=next(n for n in source.body if isinstance(n,ast.ClassDef) and n.name=='WebSearchTaskOrchestrator')
 methods=[copy.deepcopy(n) for n in cls.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in {'_maybe_apply_self_verification','_self_verification_settings'}]
 node=ast.ClassDef(name=cls.name,bases=[],keywords=[],body=methods,decorator_list=[])
 tree=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])
 ns={'FORMAT_ERROR_MESSAGE':'No \\boxed{} content found in the final answer.'}
 exec(compile(ast.fix_missing_locations(tree),'<actual-orchestration>','exec'),ns);return ns[cls.name]

async def validate(ast_only=False):
 h=load_helper();cases=[]
 pool=[dict(candidate_id='C0',source='initial_answer',answer='original exact answer'),dict(candidate_id='C1',source='reanswer_1',answer='  revised exact answer  ')]
 def factory(storage):return lambda task,question,rows:MemoryJournal(storage,task,question,rows)
 async def choose(client,rows=pool,storage=None):
  return await h.choose_candidate(client,original_task='Find the named entity.',canonical_task_id='question_attempt-1',candidates=rows,verification_records=[{'verdict':'incorrect','rationale':'condition mismatch'}],journal_factory=factory(storage if storage is not None else {}))
 out=await choose(FakeClient(['{"candidate_id":"C0","rationale":"older answer is stronger"}']));assert out['answer']==pool[0]['answer'] and out['record']['decision_type']=='model_choice';cases.append('model_can_select_earlier_answer')
 out=await choose(FakeClient(['C1']));assert out['answer']==pool[1]['answer'];cases.append('literal_saved_answer_preserved')
 for text in ['C9','{"candidate_id":0}','{"candidate_id":"C0","answer":"NEW"}','C0 or C1','{"candidate_id":"C0","rationale":null}']:
  try:h.parse_choice(text,{'C0','C1'})
  except ValueError:pass
  else:raise AssertionError(('invalid choice accepted',text))
 cases.append('reject_out_of_pool_new_answer_ambiguous_ids')
 for text in ['C0','\\boxed{C0}','```json\n{"candidate_id":"C0"}\n```']:
  assert h.parse_choice(text,{'C0'})[0]=='C0'
 cases.append('supported_choice_formats')
 client=FakeClient(['C9','{"candidate_id":"C0","answer":"NEW"}','C1']);out=await choose(client);assert len(client.calls)==3 and out['candidate_id']=='C1';cases.append('bounded_format_repair')
 client=FakeClient(['bad','C8','none']);out=await choose(client);assert len(client.calls)==3 and out['answer']==pool[-1]['answer'] and out['record']['decision_type']=='last_valid_candidate_after_invalid_model_choices';cases.append('explicit_fallback_uses_saved_candidate')
 bad=SimpleNamespace(content='C0',tool_calls=[{'name':'web_search'}],reasoning_content=None)
 out=await choose(FakeClient([bad,'C1']));assert not out['record']['attempts'][0]['valid'];cases.append('tools_never_execute_and_tool_calls_rejected')
 bad=SimpleNamespace(content='C0',tool_calls=None,reasoning_content=None,finish_reason='length')
 out=await choose(FakeClient([bad,'C1']));assert not out['record']['attempts'][0]['valid'];cases.append('truncated_selection_rejected')
 invalid_pool=pool+[dict(candidate_id='C2',source='reanswer_2',answer=h.FORMAT_ERROR),dict(candidate_id='C3',source='reanswer_3',answer=' ')]
 client=FakeClient(['C2','C0']);out=await choose(client,invalid_pool);assert out['candidate_id']=='C0' and out['record']['candidate_ids']==['C0','C1'];cases.append('empty_and_format_failure_excluded')
 try:await choose(FakeClient([]),invalid_pool[-2:])
 except ValueError:pass
 else:raise AssertionError('empty pool accepted')
 cases.append('no_invented_answer_for_empty_pool')
 state={};first=await choose(FakeClient(['C0']),storage=state);client=FakeClient([]);again=await choose(client,storage=state);assert again['answer']==first['answer'] and again['record']['reused_completed_decision'] and not client.calls;cases.append('completed_decision_replayed_without_model_call')
 state={}
 try:await choose(FakeClient(['bad',RuntimeError('transport failure')]),storage=state)
 except RuntimeError:pass
 else:raise AssertionError('transport failure hidden')
 assert len(state['state']['attempts'])==1
 client=FakeClient(['C1']);out=await choose(client,storage=state);assert len(client.calls)==1 and len(out['record']['attempts'])==2;cases.append('interrupted_selection_keeps_attempt_cursor')
 state={};await choose(FakeClient(['C0']),storage=state)
 changed=copy.deepcopy(pool);changed[0]['answer']='changed question candidate'
 try:await choose(FakeClient([]),changed,storage=state)
 except AssertionError:pass
 else:raise AssertionError('changed pool reused')
 cases.append('pool_change_rejected_on_resume')
 state={};await choose(FakeClient(['C0']),storage=state);state['state']['selected_answer_sha256']='wrong'
 try:await choose(FakeClient([]),storage=state)
 except ValueError:pass
 else:raise AssertionError('corrupt chosen answer accepted')
 cases.append('chosen_answer_hash_validated')
 C=orchestration_class(ast_only)
 async def scenario(label,verdicts,answers,selector_response,expected,checks,reruns,selection_calls,budget=3,initial='A0'):
  o=C.__new__(C);o.self_verification_enabled=True;o.self_verification_max_reanswer_attempts=budget;o.self_verification_max_turns=300;o.self_verification_verdict_resample_max_attempts=3
  observed=[];generated=[];client=FakeClient(selector_response);o.model_client=client
  async def verify(**kw):
   observed.append(kw);v=verdicts[len(observed)-1]
   return dict(verdict=SimpleNamespace(verdict=v,parsed={'verdict':v}),record={'verdict':v},trace_ref={'role':'verifier'})
  async def reanswer(**kw):
   generated.append(kw);return dict(result=SimpleNamespace(output=answers[len(generated)-1]),record={'attempt':len(generated)},trace_ref={'role':'reanswer'})
  o._run_self_verification_round=verify;o._run_self_verification_reanswer_attempt=reanswer
  if ast_only:
   async def select(**kw):return await h.choose_candidate(client,**kw,journal_factory=factory({}))
   o._run_forced_candidate_selection=select
  o._copy_result_with_self_verification=lambda result,**kw:SimpleNamespace(output=kw['output'],metadata=kw['self_verification_metadata'])
  traced=[];o._write_self_verification_metadata_to_trace=lambda **kw:traced.append(kw)
  out=await o._maybe_apply_self_verification(result=SimpleNamespace(output=initial,metadata={}),canonical_task_id='q_attempt-1',original_task='Question only; no answer key.')
  assert out.output==expected,(label,out.output,expected)
  assert len(observed)==checks and len(generated)==reruns and len(client.calls)==selection_calls
  assert reruns<=3 and checks<=3
  if checks:
   assert out.metadata['answer_attempts_used']==1+reruns and len(out.metadata['answer_candidates'])==1+reruns
   assert traced and out.metadata['selection_uses_ground_truth'] is False
   if selection_calls:
    assert out.metadata['verification_passed'] is False and out.metadata['final_verdict']!='correct'
    assert out.metadata['forced_final_selection']['tools_disabled'] and 'forced_selection_' in out.metadata['final_answer_source']
  cases.append(label)
 old=os.environ.pop('DEEPSEARCH_CHECKPOINT_ROOT',None)
 try:
  await scenario('last_failed_check_selects_old_answer',['incorrect']*3,['A1','A2','A3'],['C0'],'A0',3,3,1)
  await scenario('first_check_passes_no_selector',['correct'],[],[],'A0',1,0,0)
  await scenario('third_check_passes_no_selector',['incorrect','incorrect','correct'],['A1','A2'],[],'A2',3,2,0)
  await scenario('final_reanswer_invalid_still_selects',['incorrect']*3,['A1','','No \\boxed{} content found in the final answer.'],['C0'],'A0',3,3,1)
  await scenario('unparseable_last_check_selects',['unparseable']*3,['A1','A2','A3'],['C1'],'A1',3,3,1)
  await scenario('zero_budget_no_additional_calls',[],[],[],'A0',0,0,0,budget=0)
  await scenario('initial_format_failure_not_a_candidate',[],[],[],'No \\boxed{} content found in the final answer.',0,0,0,initial='No \\boxed{} content found in the final answer.')
 finally:
  if old is not None:os.environ['DEEPSEARCH_CHECKPOINT_ROOT']=old
 if not ast_only:
  from agentic.tools.web_search import pack_io
  original_backend=pack_io.backend;previous=os.environ.get('DEEPSEARCH_CHECKPOINT_ROOT')
  pack_io.backend=lambda root:None
  try:
   with tempfile.TemporaryDirectory() as tmp:
    os.environ['DEEPSEARCH_CHECKPOINT_ROOT']=tmp
    journal=h.SelectionJournal('fixture','question',pool);journal.save({'done':False,'attempts':[]});inode=journal.path.stat().st_ino
    journal.save({'done':False,'attempts':[{'valid':False}]});assert journal.path.stat().st_ino==inode and len(journal.load()['attempts'])==1
    cases.append('local_journal_preserves_inode_and_roundtrip')
    try:h.SelectionJournal('fixture','different question',pool).load()
    except ValueError:pass
    else:raise AssertionError('changed journal identity accepted')
    cases.append('real_journal_identity_rejected')
    class BadACK:
     def put(self,*a,**kw):return dict(shared_verified=True,record_sha256='wrong')
    journal.storage=BadACK()
    try:journal.save({'done':True})
    except OSError:pass
    else:raise AssertionError('bad pack ACK accepted')
    cases.append('pack_ack_hash_required')
   os.environ['DEEPSEARCH_CHECKPOINT_ROOT']='/mnt/ichnia-forced-choice-test-no-write'
   try:h.SelectionJournal('fixture','question',pool)
   except ValueError:pass
   else:raise AssertionError('unconfigured shared file backend accepted')
   cases.append('shared_checkpoint_requires_pack_backend')
  finally:
   pack_io.backend=original_backend
   if previous is None:os.environ.pop('DEEPSEARCH_CHECKPOINT_ROOT',None)
   else:os.environ['DEEPSEARCH_CHECKPOINT_ROOT']=previous
 assert 'recipe/web_search/agent/candidate_selection.py' in (ROOT/'harness/recipe/common/runtime_identity.py').read_text()
 cases.append('selector_in_execution_fingerprint')
 return dict(passed=True,count=len(cases),cases=cases,external_api_requests=0,gpu_used=False,mode='ast-source' if ast_only else 'actual-runtime-import')
if __name__=='__main__':print(json.dumps(asyncio.run(validate('--ast-only' in sys.argv)),ensure_ascii=False))
