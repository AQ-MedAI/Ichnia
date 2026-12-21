# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""No LLM calls. Exercise the actual candidate LoopCheckpoint across processes.

Use a unique allowlisted --root in storage preflight, never a real task root.
Run save, then advance as a NEW process. save exits via os._exit immediately
after confirmed checkpoint ACK to avoid benefiting from client shutdown flush.
Then run verify and reject. Requires candidate dependencies/PYTHONPATH.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import threading


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--harness', required=True)
    p.add_argument('--release-receipt')
    p.add_argument('--root', required=True)
    p.add_argument('--phase', choices=['save', 'advance', 'verify', 'reject'], required=True)
    args = p.parse_args()
    import sys
    sys.path.insert(0, args.harness)
    from recipe.web_search.agent import turn_checkpoint as tc
    from agentic.tools.web_search.documents import DocumentStore
    from agentic.tools.base import ToolResult
    from checkpoint_probe import read_point
    root = Path(args.root)
    if root.exists():
        raise ValueError('Preflight expects no physical task directory in pack mode')
    release = Path(args.release_receipt or Path(args.harness) / 'TURN_CHECKPOINT_RELEASE.json')
    identity = hashlib.sha256(b'pack-preflight:' + release.read_bytes()).hexdigest()
    os.environ['DEEPSEARCH_CHECKPOINT_ROOT'] = str(root)
    os.environ['DEEPSEARCH_CHECKPOINT_IDENTITY'] = identity
    os.environ.pop('DEEPSEARCH_CHECKPOINT_PREVIOUS_IDENTITY', None)
    task_id, question = 'pack-checkpoint-preflight-fixture', 'No model calls; storage integrity fixture.'
    if tc.LoopCheckpoint.__name__ != 'PackedCheckpoint':
        raise ValueError('Candidate checkpoint hook missing')

    class Runtime:
        def __init__(self):
            self.config = object()
            self.token_estimator = object()
            self.messages = []
            self._visible_context = type('Tracker', (), {})()
            self._visible_context.tokens = 0
            self._visible_context._estimate_tokens = lambda value: len(value)
        def _build_context_budget_estimator(self):
            return 'rebuilt'
    class Manager:
        _previous_summary = 'Summary retained'
        _last_trigger_turn = 4
    class Orchestrator:
        _context_compression_manager = Manager()
        def _snapshot_attempt_mutable_state(self):
            return dict(tool_calls={'search': 2, 'visit': 1}, token_usage=321, attempts=3)
        def _restore_attempt_mutable_state(self, state):
            self.restored = state
    class RawCache:
        def __init__(self):
            self._lock = threading.Lock()
            self.entries = {'https://example.invalid/preflight': 'Original source'}
    tc.RAW_CACHES[:] = [RawCache()]
    runtime, orchestrator = Runtime(), Orchestrator()
    checkpoint = tc.LoopCheckpoint(task_id, question)
    docs = DocumentStore(root / 'documents')
    text = 'First line\nTarget second line\nThird line'
    if args.phase == 'save':
        assert checkpoint.load(runtime, orchestrator) is None, 'Use a fresh root for a new test'
        doc = docs.put('https://example.invalid/preflight', text, truncated=False)
        runtime.messages = [{'role': 'assistant', 'content': 'retained reasoning', 'doc_id': doc['doc_id']}]
        runtime.tool_result = ToolResult(content='source tool result', metadata={'success': True})
        runtime._visible_context.tokens = 123
        checkpoint.save(runtime, orchestrator, dict(effective_turn_count=7, total_attempts=3,
            max_turns=650, max_attempts=650, total_reward=0., run_info={'doc': doc},
            done=False, reason='running', final_branch_result=None))
        receipt = checkpoint.last_commit_receipt
        assert receipt['shared_verified'] is True
        assert receipt['underlying_persistence_verified'] is False
        print(json.dumps(dict(phase='save', turn=7, receipt=receipt, no_llm_calls=True)), flush=True)
        os._exit(0)
    if args.phase == 'reject':
        checkpoint.identity['task'] = 'wrong-task-hash'
        try:
            checkpoint.load(runtime, orchestrator)
        except ValueError as exc:
            assert 'identity mismatch' in str(exc)
            print(json.dumps(dict(phase='reject', wrong_identity_rejected=True)), flush=True)
            return
        raise AssertionError('Wrong identity was accepted')
    tc.RAW_CACHES[0].entries = {}
    loop = checkpoint.load(runtime, orchestrator)
    assert runtime.messages[0]['content'] == 'retained reasoning'
    assert runtime._visible_context.tokens == 123
    assert runtime._context_budget == 'rebuilt'
    assert runtime.tool_result.content == 'source tool result'
    assert orchestrator.restored['tool_calls'] == {'search': 2, 'visit': 1}
    assert orchestrator._context_compression_manager._previous_summary == 'Summary retained'
    assert tc.RAW_CACHES[0].entries['https://example.invalid/preflight'] == 'Original source'
    doc_id = runtime.messages[0]['doc_id']
    assert docs.get(doc_id)['text'] == text
    read = json.loads(docs.read(doc_id, start_line=2, num_lines=1).content)
    found = json.loads(docs.find(doc_id, 'Target').content)
    assert read['text'] == 'L2: Target second line'
    assert found['total_matches'] == 1
    if args.phase == 'advance':
        assert loop['effective_turn_count'] == 7
        loop['effective_turn_count'] = 8
        checkpoint.save(runtime, orchestrator, loop)
        point = read_point(root, task_id)
        assert point['turn'] == 8 and point['resume']['turn'] == 7
    else:
        assert loop['effective_turn_count'] == 8
        point = read_point(root, task_id)
        assert point['turn'] == 8
    assert not root.exists(), 'New shared per-task files were created'
    print(json.dumps(dict(phase=args.phase, restored=True, point=point,
                         document_find_read=True, no_per_task_files=True, no_llm_calls=True)), flush=True)


if __name__ == '__main__':
    main()
