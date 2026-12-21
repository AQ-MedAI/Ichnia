# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Versioned, fail-closed round checkpoints. No executable/pickle payloads."""
import dataclasses
import enum
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import time
import uuid
from pydantic import BaseModel

RAW_CACHES = []
LOOP_KEYS = ('step_result', 'effective_turn_count', 'total_attempts', 'max_turns',
             'max_attempts', 'total_reward', 'run_info', 'done', 'reason', 'final_branch_result')
RUNTIME_EXCLUDE = {'config', 'token_estimator', '_context_budget', '_visible_context'}

def pack(value):
    if isinstance(value, enum.Enum):
        return {'type': 'enum', 'class': type_name(value), 'value': value.value}
    if value is None or type(value) in (str, int, float, bool):
        return value
    if isinstance(value, BaseModel):
        return {'type': 'model', 'class': type_name(value), 'value': value.model_dump(mode='json')}
    if dataclasses.is_dataclass(value):
        return {'type': 'dataclass', 'class': type_name(value),
                'value': {f.name: pack(getattr(value, f.name)) for f in dataclasses.fields(value)}}
    if isinstance(value, dict):
        return {'type': 'dict', 'value': [[pack(k), pack(v)] for k, v in value.items()]}
    if isinstance(value, (list, tuple, set)):
        return {'type': type(value).__name__, 'value': [pack(v) for v in value]}
    raise TypeError('Unsupported checkpoint state: '+str(type(value)))

def type_name(value):
    return type(value).__module__+':'+type(value).__name__

def unpack(value):
    if not isinstance(value, dict):
        return value
    kind=value['type']; data=value['value']
    if kind == 'dict':return {unpack(k): unpack(v) for k,v in data}
    if kind in ('list','tuple','set'):
        return {'list':list,'tuple':tuple,'set':set}[kind](unpack(v) for v in data)
    module,name=value['class'].split(':')
    if not (module.startswith('agentic.') or module == 'recipe.web_search.agent.orchestrator'):
        raise ValueError('Unapproved checkpoint type')
    cls=getattr(importlib.import_module(module),name)
    if kind=='enum' and issubclass(cls,enum.Enum):return cls(data)
    if kind=='model' and issubclass(cls,BaseModel):return cls.model_validate(data)
    if kind=='dataclass' and dataclasses.is_dataclass(cls):return cls(**{k:unpack(v) for k,v in data.items()})
    raise ValueError('Invalid checkpoint type')

def atomic(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    with tmp.open('xb') as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    if hashlib.sha256(tmp.read_bytes()).digest()!=hashlib.sha256(data).digest():
        raise IOError('Checkpoint readback mismatch')
    os.replace(tmp,path)

class LoopCheckpoint:
    def __init__(self, task_id, task):
        root=os.environ.get('DEEPSEARCH_CHECKPOINT_ROOT')
        self.root=Path(root)/hashlib.sha256(task_id.encode()).hexdigest() if root else None
        self.identity={'schema':1,'release':os.environ.get('DEEPSEARCH_CHECKPOINT_IDENTITY'),
                       'task_id':task_id,'task':hashlib.sha256(task.encode()).hexdigest()}

    def load(self, runtime, orchestrator):
        if self.root is None or not (self.root/'latest.json').exists():return None
        pointer=json.loads((self.root/'latest.json').read_text())
        filename=pointer['file']
        if Path(filename).name!=filename:raise ValueError('Invalid checkpoint filename')
        data=(self.root/filename).read_bytes()
        if hashlib.sha256(data).hexdigest()!=pointer['sha256']:raise ValueError('Corrupt checkpoint')
        envelope=json.loads(gzip.decompress(data))
        migrated_from = None
        if envelope['identity']!=self.identity:
            previous = os.environ.get('DEEPSEARCH_CHECKPOINT_PREVIOUS_IDENTITY')
            if not previous or envelope['identity'] != dict(self.identity, release=previous):
                raise ValueError('Checkpoint identity mismatch')
            migrated_from = previous
        state=unpack(envelope['state'])
        runtime.__dict__.update(state['runtime'])
        runtime._visible_context.__dict__.update(state['tracker'])
        runtime._context_budget=runtime._build_context_budget_estimator()
        orchestrator._restore_attempt_mutable_state(state['attempt'])
        manager=orchestrator._context_compression_manager
        if state['compression'] is not None:
            if manager is None:raise ValueError('Missing compression manager')
            manager._previous_summary,manager._last_trigger_turn=state['compression']
        if len(state['raw_caches'])!=len(RAW_CACHES):raise ValueError('Raw cache topology mismatch')
        for cache, saved in zip(RAW_CACHES,state['raw_caches']):cache.__dict__.update(saved)
        atomic(self.root/'last-resume.json',json.dumps({'time':time.time(),'turn':state['loop']['effective_turn_count'],
               'release':self.identity['release'],'migrated_from':migrated_from}).encode())
        return state['loop']

    def save(self, runtime, orchestrator, values):
        if self.root is None:return
        manager=orchestrator._context_compression_manager
        state={'runtime':{k:v for k,v in runtime.__dict__.items() if k not in RUNTIME_EXCLUDE},
               'tracker':{k:v for k,v in runtime._visible_context.__dict__.items() if k!='_estimate_tokens'},
               'attempt':orchestrator._snapshot_attempt_mutable_state(),
               'compression':None if manager is None else [manager._previous_summary,manager._last_trigger_turn],
               'raw_caches':[{k:v for k,v in c.__dict__.items() if k!='_lock'} for c in RAW_CACHES],
               'loop':{k:values[k] for k in LOOP_KEYS if k in values}}
        data=gzip.compress(json.dumps({'identity':self.identity,'state':pack(state)},ensure_ascii=False,allow_nan=False).encode(),compresslevel=1)
        name=uuid.uuid4().hex+'.json.gz'
        atomic(self.root/name,data)
        previous=json.loads((self.root/'latest.json').read_text()) if (self.root/'latest.json').exists() else None
        atomic(self.root/'latest.json',json.dumps({'file':name,'sha256':hashlib.sha256(data).hexdigest(),
               'turn':values['effective_turn_count'],'time':time.time()}).encode())
        keep={name,previous['file'] if previous else name}
        for p in self.root.glob('*.json.gz'):
            if p.name not in keep:p.unlink()

# Storage-only versioned pack adapter; original identity checks remain mandatory.
from .pack_checkpoint import adapt as _adapt_pack_checkpoint
LoopCheckpoint = _adapt_pack_checkpoint(LoopCheckpoint, globals())
