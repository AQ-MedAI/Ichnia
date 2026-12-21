# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Transactional deltas: omitted records survive; deletion is explicit."""
import copy
import json

TABLES = ('requirements', 'candidates', 'evidence')
LISTS = ('conflicts', 'investigated', 'next_checks', 'blockers')
SCALARS = ('answer_status', 'draft_answer')
INSTRUCTION = '''Maintain research state with incremental commits. Call commit_research_state with base_version and patch, NOT a complete replacement state. Omitted fields and records remain unchanged. For requirements, candidates and evidence, use add for new IDs, update for existing IDs (provide the complete updated record), and delete with explicit IDs. Never change an ID to update a record. To delete evidence or requirements, first remove every reference in the same patch; dangling references reject the whole commit. For conflicts, investigated, next_checks and blockers, use add/remove with exact values; repeated additions are deduplicated. Update answer_status or draft_answer under set only when needed. The initial version is 0 and initial collections are empty; the first commit must add at least one requirement.
The harness merges the patch into the previous state, validates the ENTIRE merged state, and only then clears old ReAct and returns the COMPLETE merged state. Failed commits retain both state and context. A successful commit advances the version by one. Keep old candidates and counterevidence unless deliberately deleting them. No separate 8K state limit applies. Evidence provenance and quotation rules are unchanged. Do not include a chain of thought or diary. Commit alone and only when useful; output your final response in the format required by the system instructions when ready.'''

def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)

def empty():
    return dict(requirements=[], candidates=[], evidence=[], conflicts=[], investigated=[],
                next_checks=[], blockers=[], answer_status='not_ready', draft_answer='')

def schema(full_state_schema):
    properties = full_state_schema['properties']
    patch = {}
    for name in TABLES:
        patch[name] = dict(type='object', additionalProperties=False, properties={
            'add': properties[name] | {'minItems': 0},
            'update': properties[name] | {'minItems': 0},
            'delete': dict(type='array', items=dict(type='string'), uniqueItems=True)})
    for name in LISTS:
        patch[name] = dict(type='object', additionalProperties=False,
                          properties={k:properties[name] for k in ('add','remove')})
    patch['set'] = dict(type='object', additionalProperties=False,
                        properties={k:properties[k] for k in SCALARS})
    return dict(type='object', additionalProperties=False, required=['base_version','patch'], properties={
        'base_version':dict(type='integer', minimum=0),
        'patch':dict(type='object', additionalProperties=False, minProperties=1, properties=patch)})

def merge(previous, patch):
    if isinstance(patch, str):
        patch = json.loads(patch)
    if not isinstance(patch, dict) or not patch:
        raise ValueError('patch must be a nonempty object')
    if set(patch) - set(TABLES + LISTS + ('set',)):
        raise ValueError('Unknown patch collection')
    result = copy.deepcopy(previous if previous is not None else empty())
    before = canonical(result)
    for name in TABLES:
        if name not in patch:
            continue
        change = patch[name]
        if not isinstance(change, dict) or set(change) - {'add','update','delete'}:
            raise ValueError(name+': expected add/update/delete')
        touched=set()
        rows={r['id']:r for r in result[name]}
        for op, values in change.items():
            if not isinstance(values, list):
                raise ValueError(name+'.'+op+': expected array')
            for value in values:
                rid=value if op=='delete' else value.get('id') if isinstance(value,dict) else None
                if not isinstance(rid,str) or not rid or rid in touched:
                    raise ValueError(name+': empty, duplicate or conflicting operation ID')
                touched.add(rid)
                if op=='add':
                    if rid in rows:raise ValueError(name+': add ID already exists: '+rid)
                    rows[rid]=copy.deepcopy(value)
                else:
                    if rid not in rows:raise ValueError(name+': unknown '+op+' ID: '+rid)
                    if op=='delete':del rows[rid]
                    else:rows[rid]=copy.deepcopy(value)
        result[name]=list(rows.values())
    for name in LISTS:
        if name not in patch:continue
        change=patch[name]
        if not isinstance(change,dict) or set(change)-{'add','remove'}:
            raise ValueError(name+': expected add/remove')
        if any(not isinstance(v,list) for v in change.values()):raise ValueError(name+': expected arrays')
        added=change.get('add',[]);removed=change.get('remove',[])
        if {canonical(x) for x in added}&{canonical(x) for x in removed}:
            raise ValueError(name+': same value added and removed')
        for value in removed:
            if value not in result[name]:raise ValueError(name+': cannot remove absent value')
            result[name]=[x for x in result[name] if x!=value]
        for value in added:
            if value not in result[name]:result[name].append(copy.deepcopy(value))
    if 'set' in patch:
        values=patch['set']
        if not isinstance(values,dict) or set(values)-set(SCALARS):raise ValueError('set: unknown scalar')
        result.update(copy.deepcopy(values))
    if canonical(result)==before:raise ValueError('No-op patch: state unchanged; continue research or answer instead')
    return result
