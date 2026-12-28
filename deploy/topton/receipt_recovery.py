"""Finish one received shadow edition offline. No publisher, refresh or event client."""
import argparse
from contextlib import contextmanager, ExitStack
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import time

if __package__:
    from . import direct_shadow as direct, mxi_landing, session_shadow
    from .accept_shadow import check_snapshot, verify
    from .shadow_time import MSK, instant, market_source
else:
    import direct_shadow as direct
    import mxi_landing
    import session_shadow
    from accept_shadow import check_snapshot, verify
    from shadow_time import MSK, instant, market_source


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def key(obj):
    return sha(json.dumps(obj, sort_keys=True, allow_nan=False).encode())


def now():
    return datetime.now(MSK)


def sync(path):
    if os.name == 'posix':
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def store(path, obj, *, replace=False):
    if not path.parent.exists():
        path.parent.mkdir(parents=True, mode=0o700)
        sync(path.parent.parent)
        if path.parent.parent.name == 'delivery-audits':
            sync(path.parent.parent.parent)
    if replace or not path.exists():
        direct.save(path, obj)
    sync(path.parent)
    require(key(direct.read(path)) == key(obj), 'conflicting persisted proof')


@contextmanager
def locked(base):
    import fcntl
    # Same nonblocking order as the market writer. Never create locks in dry-run.
    with ExitStack() as stack:
        ops = base.parent/'ops'
        for path in (ops/'reconciliation.lock', base/'direct.lock', ops/'backup.lock'):
            if path.name == 'reconciliation.lock' and not path.exists():
                continue
            handle = stack.enter_context(path.open('rb'))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def source(job):
    day, = job['inputs']['sessions']
    require(datetime.fromisoformat(day).date().isoformat() == day
            and re.fullmatch('[a-f0-9]{64}', job['inputs']['version'])
            and re.fullmatch('sessions-[a-z0-9_]{8}', job['folder']), 'invalid source')
    root = direct.BASE/job['folder']/day
    require(root.resolve() == root and not (root/'latest.json').is_symlink(), 'indirect source')
    pointer = direct.read(root/'latest.json')
    require(re.fullmatch('result-[0-9a-f]{64}[.]json', pointer['result_ref']), 'invalid pointer')
    require(not (root/pointer['result_ref']).is_symlink(), 'indirect result')
    raw = (root/pointer['result_ref']).read_bytes()
    emitted, digest, audit = verify(pointer, raw)
    require(audit.get('current_diagnostic') and emitted == day
            and type(job['inputs']['snapshot']) is int and audit['snapshot'] == job['inputs']['snapshot']
            and job['inputs']['decision_day'] == audit['session'], 'wrong edition')
    return day, digest, pointer, raw


def validate_inputs(meta, doc):
    ops = direct.BASE.parent/'ops'
    require(not (ops/'refresh.pending').exists(), 'market update pending')
    if (ops/'bond-recovery.json').exists():
        require(direct.read(ops/'bond-recovery.json')['status'] == 'backup_verified', 'reconciliation incomplete')
    backup = direct.read(ops/'published.json')
    refresh = direct.read(ops/'refresh.json')
    period = market_source(refresh, backup, meta['snapshot'], instant(doc['generated_at']))
    require(backup['snapshot'] == meta['backup'] and re.fullmatch('[a-f0-9]{64}', meta['backup']),
            'backup changed')
    rows = {r['name']: r for r in doc['records']}
    for name in ('moexutils', 'moex-data'):
        require(rows[name]['last_available_period'] == str(period)
                and rows[name]['details']['shadow_backup'] == {
                    k: backup[k] for k in ('version', 'verified_at', 'fingerprint')}, 'market source changed')
    receipt = mxi_landing.accepted(direct.BASE/'mxi-shadow', datetime.fromisoformat(meta['decision_day']).date())
    expected = dict(receipt['audit'], received_at=receipt['received_at'])
    require(rows['futures-analytics']['details']['archived_session_audit'] == expected, 'decision changed')
    private = direct.folder(meta['version'])
    files = session_shadow.FILES
    require(rows['research-program-2027']['input_version'] == sha((private/files[4]).read_bytes()),
            'private release changed')
    stamps = rows['moex-analytics']['details']['availability']['timestamps']
    for field, index, attr in [('completed_at', 2, 'completed_at'), ('checked_at', 3, 'checked_at'),
                               ('newest', 1, 'as_of_max')]:
        require(instant(stamps[field]) == instant(direct.read(private/files[index])[attr]), 'private time changed')
    return key([refresh, backup, receipt, meta['version']])


def receiver(root, day, digest, pointer, raw):
    dest = root/day/digest
    require(dest.resolve() == dest, 'indirect evidence')
    feed = dest/'feeds/financial-analytics'
    check_snapshot(dest, digest)
    require(key(direct.read(feed/'latest.json')) == key(pointer)
            and (feed/pointer['result_ref']).read_bytes() == raw, 'receiver pointer or content mismatch')
    return direct.read(dest/'receipt.json')


def wait_receipt(load, pointer, day, digest, snapshot):
    start = time.monotonic()
    original = load()
    for _ in range(26):
        r = load()
        require(key(r) == key(original) and r['session'] == day and r['sha256'] == digest
                and type(r['snapshot']) is int and r['snapshot'] == snapshot
                and type(r['projects']) is int and r['projects'] == 6 and r['shadow_only'] is True,
                'wrong or changed receipt')
        received = instant(r['received_at'])
        require(instant(pointer['generated_at']) <= received, 'receipt predates generation')
        gap = (received - now()).total_seconds()
        if gap <= 0:
            return r
        left = 0.25 - (time.monotonic() - start)
        if gap > 0.25 or left <= 0:
            break
        time.sleep(min(left, max(0.01, gap)))
    raise ValueError('receiver clock still ahead')


def inspect(base, evidence=None):
    pending, accepted = base/'pending-shadow.json', base/'delivered-shadow.json'
    previous = direct.read(accepted) if accepted.exists() else None
    done = not pending.exists()
    job = ({k: previous[k] for k in ('folder', 'inputs')} if done and previous else direct.read(pending))
    day, digest, pointer, raw = source(job)
    folder = base/job['folder']
    history = folder/'completed-pending.json'
    original = history if done else pending
    require(direct.read(original) == job and history.exists() == done, 'unexpected pending history')
    if evidence is None:
        require((folder/'response.json').is_file(), 'no saved response; inspect recipient archive offline')

        def load():
            saved = direct.read(folder/'response.json')
            require(saved['job'] == job and saved['pointer'] == pointer, 'changed saved response')
            return saved['receipt']
    else:
        def load():
            return receiver(evidence, day, digest, pointer, raw)
    receipt = wait_receipt(load, pointer, day, digest, job['inputs']['snapshot'])
    inputs = validate_inputs(job['inputs'], json.loads(raw))
    plan = folder/'acceptance.json'
    audit = base/'delivery-audits'/day/(digest+'.json')
    summary = direct.audit_delivery(dict(job, receipts=[receipt]), persist=False)
    if plan.exists():
        intent = direct.read(plan)
        before = intent['previous']
        require(previous in (before, intent['delivery']), 'accepted edition changed')
    else:
        require(not done, 'no completion journal')
        before = previous
    if before:
        old, = before['receipts']
        old_day, old_digest, old_pointer, _ = source(before)
        require(old['sha256'] == old_digest and old_digest != digest
                and old['session'] == old_day <= day and old['snapshot'] == before['inputs']['snapshot']
                and old['shadow_only'] is True and old['projects'] == 6
                and instant(old_pointer['generated_at']) <= instant(old['received_at'])
                <= instant(before['delivered_at']) <= now()
                and instant(old['received_at']) <= instant(receipt['received_at']), 'previous receipt conflicts')
    pointer_bytes = (folder/day/'latest.json').read_bytes()
    require(key(json.loads(pointer_bytes)) == key(pointer), 'pointer changed during validation')
    token = key([sha(original.read_bytes()), sha(pointer_bytes), digest, inputs, receipt, summary, before])
    if not plan.exists():
        delivery = dict(job, receipts=[receipt], delivered_at=now().isoformat())
        intent = dict(token=token, previous=before, delivery=delivery, audit=summary)
    delivery = intent['delivery']
    require(intent['token'] == token and intent['audit'] == summary
            and delivery == dict(job, receipts=[receipt], delivered_at=delivery['delivered_at'])
            and instant(receipt['received_at']) <= instant(delivery['delivered_at']) <= now(),
            'changed proof or invalid chronology')
    if audit.exists():
        require(direct.read(audit) == summary, 'audit mismatch')
    if done or previous == delivery:
        require(previous == delivery and audit.exists(), 'incomplete acceptance history')
    return intent, done, plan, audit, history


def finish(base, evidence=None, apply=None, *, automatic=False):
    intent, done, plan, audit, history = inspect(base, evidence)
    token = intent['token']
    require(apply is None or token == apply, 'dry-run no longer matches')
    if not done and (automatic or apply is not None):
        store(plan, intent)
        store(audit, intent['audit'])
        require(inspect(base, evidence)[0] == intent, 'inputs changed before acceptance')
        accepted = base/'delivered-shadow.json'
        if not accepted.exists() or direct.read(accepted) != intent['delivery']:
            store(accepted, intent['delivery'], replace=True)
        require(inspect(base, evidence)[0] == intent and direct.read(accepted) == intent['delivery'],
                'acceptance verification failed')
        (base/'pending-shadow.json').rename(history)
        sync(history.parent)
        sync(base)
        done = True
    return dict(session=intent['audit']['session'], snapshot=intent['audit']['snapshot'],
                token=token, status='completed' if done else 'would_finalize',
                changes=[] if done else ['preserve previous', 'verify audit', 'accept original', 'archive pending'],
                new_release=False, readiness_event=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--evidence', type=Path, required=True, help='trusted read-only recipient archive')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='check only (default)')
    mode.add_argument('--apply', metavar='DRY_RUN_TOKEN')
    args = parser.parse_args()
    os.umask(0o077)
    with locked(direct.BASE):
        print(json.dumps(finish(direct.BASE, args.evidence.resolve(strict=True), args.apply)))


if __name__ == '__main__':
    main()
