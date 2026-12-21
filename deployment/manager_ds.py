# Copyright 2026 Ichnia and contributors.
# SPDX-License-Identifier: Apache-2.0
"""Two independently fenced fixed owners; real pilot resume before 256 admission."""
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import uuid

from common_ds import load, paths, HERE
from protocol import task_plan, QUESTION_COUNT, VARIANTS


async def main(settings_path):
    s, rows, records = load(settings_path)
    import psutil
    import artifact_pack as core
    from pack_artifacts import read_artifact, BENCHMARK
    from pack_workflow_io import StatusCoalescer, LocalJournal
    from checkpoint_probe import read_point
    local = Path(s['local_root'])
    local.mkdir(parents=True, exist_ok=True)
    lock = (local / 'manager.lock').open('a+b')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    owner = f'{os.uname().nodename}:{s["slot"]}'
    root = Path(s['run_root'])
    slotroot = root / 'control' / f'slot-{s["slot"]}'
    owner_key = slotroot / 'owner.json'
    previous = records.read_json(owner_key)
    if previous:
        if previous['owner'] != owner:
            raise RuntimeError('Cross-host owner takeover requires explicit fencing')
        pid = previous['pid']
        if psutil.pid_exists(pid):
            process = psutil.Process(pid)
            if process.create_time() == previous['process_started'] and process.status() != psutil.STATUS_ZOMBIE:
                raise RuntimeError('Previous owner still alive')
    records.put_json(owner_key, dict(owner=owner, pid=os.getpid(),
        process_started=psutil.Process().create_time(), at=time.time()))
    # The prior manager can exit between spawn and PID-claim acknowledgement.
    # Reconcile every uniquely identified existing worker while holding the
    # exclusive manager lock, before classifying a claim as dead or admitting.
    from adoption_reconcile_v3 import reconcile
    reconciled = reconcile(s, rows, records, owner, settings_path)
    if reconciled:
        records.put_json(slotroot / 'adoption-reconciled-v3.json',
                         dict(at=time.time(), owner=owner, workers=reconciled))
    # Deployment module publishes exact identity-bound synthetic tool tests.
    gate = records.read_json(Path(s['deployment_receipt']))
    required = ('model_ready', 'native_thinking_verified', 'tool_roundtrip_verified',
                'real_search_verified', 'real_reader_verified', 'real_summary_verified', 'pack_roundtrip_verified',
                'search_cache_hit_verified','visit_cache_hit_verified')
    if not gate or not all(gate.get(k) is True for k in required):
        raise RuntimeError('Deployment preflight incomplete; admission stays closed')
    if gate['model'] != s['model'] or gate['release_fingerprint'] != s['release_fingerprint'] or gate['server_slot'] != s['slot']:
        raise RuntimeError('Deployment preflight identity mismatch')
    tasks = [t for t in task_plan(rows) if t['server_slot'] == s['slot']]
    delegated = set()
    cache = core.LocalPackCache(local / 'result-reader-cache', 2 << 30)
    status = StatusCoalescer(records, slotroot / 'status.json', interval=30)
    done, blocked, active = set(), {}, {}
    # Known identities avoid shared-directory glob. Initial reads are parallel
    # bounded, never interpreted as missing on transport errors.
    startup_limit = asyncio.Semaphore(6)
    async def inspect(t):
        async with startup_limit:
            loc = paths(s, t['trial'], t['variant'], t['unit'])
            judged = await asyncio.to_thread(records.read_json, loc['receipt'])
            if judged is not None:
                if judged['model'] != s['model'] or judged['task_id'] != t['task_id']:
                    raise ValueError('Wrong model/task judge record')
                done.add(t['id'])
                return
            claim = await asyncio.to_thread(records.read_json, loc['claim'])
            if claim and claim.get('state') == 'attention':
                blocked[t['id']] = claim['error']
    await asyncio.gather(*(inspect(t) for t in tasks))

    def live(claim, task):
        pid = claim.get('worker_pid')
        if not pid or not psutil.pid_exists(pid):
            return False
        p = psutil.Process(pid)
        if p.status() == psutil.STATUS_ZOMBIE:
            return False
        if p.create_time() != claim['worker_started']:
            raise RuntimeError('Worker PID reused')
        command = p.cmdline()
        if str(HERE / 'worker_ds.py') not in command or str(task['unit']) not in command:
            raise RuntimeError('Worker identity changed')
        return True

    # Reconciliation must adopt every existing worker before admitting resumed
    # or new tasks. Otherwise an older failed unit can consume a slot first.
    adopted_first = set()
    for task in tasks:
        claim = await asyncio.to_thread(records.read_json, paths(s, task['trial'], task['variant'], task['unit'])['claim'])
        if claim and claim.get('state') == 'running' and live(claim, task):
            adopted_first.add(task['id'])
    tasks.sort(key=lambda task: (task['id'] not in adopted_first, task['unit']))

    async def run(t, pilot=False):
        loc = paths(s, t['trial'], t['variant'], t['unit'])
        claim = await asyncio.to_thread(records.read_json, loc['claim'])
        receipt = await asyncio.to_thread(records.read_json, loc['receipt'])
        cut = None
        if receipt is None:
            if claim and claim.get('state') == 'running' and live(claim, t):
                while live(claim, t):
                    await asyncio.sleep(5)
                receipt = await asyncio.to_thread(records.read_json, loc['receipt'])
                if receipt is None:
                    raise RuntimeError('Adopted worker exited without receipt; preserve checkpoint')
            else:
                if claim and claim.get('state') == 'running' and not claim.get('planned_cut'):
                    raise RuntimeError('Unplanned dead worker; reconcile checkpoint before retry')
                claim = dict(task=t, owner=owner, state='running', at=time.time(),
                             worker_entry=str(HERE / 'worker_ds.py'), server_slot=s['slot'])
                async def spawn():
                    claim.pop('planned_cut', None)
                    await asyncio.to_thread(records.put_json, loc['claim'], claim)
                    attempt = 'ds-' + uuid.uuid4().hex
                    log = (local / (t['id'] + '.worker.log')).open('ab')
                    try:
                        proc = await asyncio.create_subprocess_exec(sys.executable, str(HERE / 'worker_ds.py'),
                            '--settings', settings_path, '--trial', str(t['trial']), '--variant', t['variant'],
                            '--unit', str(t['unit']), '--attempt', attempt, stdout=log, stderr=log,
                            start_new_session=True)
                    finally:
                        log.close()
                    claim.update(worker_pid=proc.pid, worker_started=psutil.Process(proc.pid).create_time())
                    await asyncio.to_thread(records.put_json, loc['claim'], claim)
                    return proc
                proc = await spawn()
                if pilot:
                    while proc.returncode is None:
                        point = await asyncio.to_thread(read_point, loc['checkpoint'], t['task_id'] + '_attempt-1')
                        if point is not None and point['turn'] >= 1:
                            cut = dict(at=time.time(), turn=point['turn'], identity=point['identity'])
                            claim['planned_cut'] = cut
                            await asyncio.to_thread(records.put_json, loc['claim'], claim)
                            from process_fence import stop_worker_tree
                            await stop_worker_tree(proc, str(HERE / 'worker_ds.py'))
                            proc = await spawn()
                            break
                        await asyncio.sleep(5)
                if cut:
                    while proc.returncode is None:
                        point = await asyncio.to_thread(read_point, loc['checkpoint'], t['task_id'] + '_attempt-1')
                        resume = point and point['resume']
                        if resume and resume['time'] >= cut['at'] and resume['turn'] >= cut['turn'] and point['turn'] > resume['turn']:
                            if point['identity'] != cut['identity']:
                                raise RuntimeError('Pilot identity changed across restart')
                            await asyncio.to_thread(records.put_json, slotroot / ('resume-' + t['variant'] + '.json'),
                                dict(verified=True, task=t, cut=cut, resume=resume, committed_turn=point['turn'], completed=False))
                            break
                        await asyncio.sleep(5)
                rc = await proc.wait()
                if rc:
                    raise RuntimeError(f'Worker exit {rc}; checkpoint retained, no answer replay')
                receipt = await asyncio.to_thread(records.read_json, loc['receipt'])
                if receipt is None:
                    raise RuntimeError('Successful worker lacks committed receipt')
        if receipt['server_slot'] != s['slot'] or receipt['model'] != s['model']:
            raise ValueError('Result receipt identity mismatch')
        raw = await asyncio.to_thread(read_artifact, Path(receipt['result_path']), BENCHMARK, records, cache)
        answer = json.loads(raw.splitlines()[0])
        if answer['task_id'] != t['task_id']:
            raise ValueError('Answer task identity mismatch')
        await asyncio.to_thread(records.put_json, loc['claim'], dict(task=t, owner=owner, state='completed', at=time.time(), server_slot=s['slot']))
        if cut:
            point = await asyncio.to_thread(read_point, loc['checkpoint'], t['task_id'] + '_attempt-1')
            resume = point and point['resume']
            if not resume or resume['time'] < cut['at'] or resume['turn'] < cut['turn']:
                raise RuntimeError('Actual complete-round resume evidence missing')
            if point['identity'] != cut['identity']:
                raise RuntimeError('Pilot identity changed across restart')
            await asyncio.to_thread(records.put_json, slotroot / ('resume-' + t['variant'] + '.json'),
                dict(verified=True, task=t, cut=cut, resume=resume, final_turn=point['turn'], completed=True))
        return True

    try:
        while True:
            for task_id, (t, future) in list(active.items()):
                if not future.done():
                    continue
                try:
                    await future
                    done.add(task_id)
                except Exception as exc:
                    blocked[task_id] = str(exc)
                    loc = paths(s, t['trial'], t['variant'], t['unit'])
                    await asyncio.to_thread(records.put_json, loc['claim'], dict(task=t, owner=owner,
                        state='attention', error=str(exc), at=time.time(), server_slot=s['slot']))
                del active[task_id]
            gates = {v: await asyncio.to_thread(records.read_json, slotroot / ('resume-' + v + '.json'))
                     for v in VARIANTS}
            verified = all(g and g.get('verified') for g in gates.values())
            if not verified:
                for variant in VARIANTS:
                    failed = sum(t['id'] in blocked and t['variant'] == variant for t in tasks)
                    if not gates[variant] and failed >= 3:
                        raise RuntimeError('Three pilot failures; keep inflight workers and require review: ' + variant)
            control_path = local / 'admission.json'
            control = json.loads(control_path.read_text()) if control_path.exists() else {'limit': 72, 'drain': False}
            limit = control['limit'] if verified else 2
            if type(limit) is not int or not 1 <= limit <= 72:
                raise ValueError('Invalid per-server admission limit')
            if not control.get('drain'):
                for t in tasks:
                    if t['id'] in done or t['id'] in blocked or t['id'] in active:
                        continue
                    if len(active) >= limit and t['id'] not in adopted_first:
                        continue
                    if not verified and (gates[t['variant']] or any(a['variant'] == t['variant'] for a, f in active.values())):
                        continue
                    active[t['id']] = (t, asyncio.create_task(run(t, pilot=not verified)))
            snapshot=dict(at=time.time(),active=len(active),done=len(done),blocked=blocked,assigned=len(tasks),resume_verified=verified)
            tmp=local/'live.json.tmp';tmp.write_text(json.dumps(snapshot));os.replace(tmp,local/'live.json')
            await asyncio.to_thread(status.update, dict(at=time.time(), slot=s['slot'], owner=owner,
                total=QUESTION_COUNT, completed_generated=len(done), active=len(active), blocked=blocked,
                configured_limit=72, actual_limit=limit, resume_verified=verified,
                assigned=len(tasks), delegated_to_a6=len(delegated)))
            if not active and (len(done) + len(blocked) == len(tasks) or control.get('drain')):
                await asyncio.to_thread(status.flush)
                return
            await asyncio.sleep(2)
    finally:
        # A scheduler failure deliberately does not kill independent workers.
        # Next owner must adopt exact PIDs; it never silently starts duplicates.
        if not active:
            cache.close()
        lock.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--settings', required=True)
    args = p.parse_args()
    asyncio.run(main(args.settings))
