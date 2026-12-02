"""Eight-condition executor. No network transport or detector is imported here."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
PAIRS = [('D', 'M'), ('R', 'RM'), ('P', 'PM'), ('RP', 'RPM')]
EXPECTED = {'D': (False, False, False), 'R': (False, True, False),
            'M': (False, False, True), 'RM': (False, True, True),
            'P': (True, False, False), 'RP': (True, True, False),
            'PM': (True, False, True), 'RPM': (True, True, True)}


def now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    raw = value if isinstance(value, bytes) else canonical(value).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('w', encoding='utf-8', newline='\n') as handle:
            handle.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def append_event(path, value):
    with Path(path).open('a', encoding='utf-8', newline='\n') as handle:
        handle.write(canonical(value) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def load_protocol(path=SOURCE / 'protocol.json'):
    protocol = read_json(path)
    protocol['baseline_root'] = str(SOURCE.parent)
    flags = {c['condition']: (c['planning'], c['rag'], c['review']) for c in protocol['conditions']}
    if flags != EXPECTED or len(protocol['conditions']) != 8:
        raise ValueError('Protocol must contain exactly the specified eight conditions')
    for role in ['planner', 'writer', 'reviewer', 'revision']:
        if not isinstance(protocol['stage_tokens'][role], int) or protocol['stage_tokens'][role] <= 0:
            raise ValueError('Invalid stage token limit')
    return protocol


def review_tools(protocol):
    path = SOURCE / 'review_tools.py'
    spec = importlib.util.spec_from_file_location('plan_write_original_review_tools', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sanitized_task(task):
    result = {key: task[key] for key in ['task_id', 'split', 'question']}
    if not all(isinstance(v, str) and v.strip() for v in result.values()):
        raise ValueError('Task ID, split and question must be nonempty strings')
    return result


def sanitized_passages(passages):
    result = [{k: p[k] for k in ['id', 'title', 'text']} for p in passages]
    if any(not all(isinstance(v, str) for v in p.values()) or not p['id'] for p in result):
        raise ValueError('Invalid reference passage')
    if len({p['id'] for p in result}) != len(result):
        raise ValueError('Duplicate passage ID')
    return result


def reference_block(passages):
    return '\n\n'.join(f'<passage id="{p["id"]}">\n{p["title"]}\n{p["text"]}\n</passage>' for p in passages) or '(none)'


def build_messages(protocol, role, question, passages, *, plan=None, draft=None, feedback=None):
    template = protocol['prompts'][role]
    values = {'question': question, 'reference_block': reference_block(passages)}
    if role == 'writer':
        values['plan_block'] = '(none)' if plan is None else plan
    elif role == 'reviewer':
        if draft is None:
            raise ValueError('Reviewer requires the actual draft')
        values.update(actual_draft=draft, program_length_report_json=json.dumps(review_tools(protocol).length_report(draft)))
    elif role == 'revision':
        if draft is None or feedback is None:
            raise ValueError('Revision requires draft and validated feedback')
        values.update(actual_draft=draft, validated_feedback_json=feedback)
    elif role != 'planner':
        raise ValueError('Unknown role')
    return [{'role': 'system', 'content': template['system']},
            {'role': 'user', 'content': template['user_template'].format(**values)}]


def build_payload(protocol, role, seed, messages):
    payload = {'model': protocol['model']['id'], 'messages': messages,
               **protocol['sampling'], 'seed': seed, 'max_tokens': protocol['stage_tokens'][role], 'stream': False}
    if role == 'reviewer':
        payload['response_format'] = {'type': 'json_object'}
    return payload


def validate_plan(raw, passages, finish_reason='stop'):
    result = {'parse_status': 'valid', 'errors': [], 'content_word_count': None,
              'within_target_words': None, 'finish_reason': finish_reason,
              'semantic_truth_verified': False, 'forward_raw': True}
    if finish_reason != 'stop':
        result['errors'].append('incomplete_response')

    def unique_object(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError('duplicate_json_key')
            obj[key] = value
        return obj

    try:
        obj = json.loads(raw, object_pairs_hook=unique_object,
                         parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite_json')))
    except (ValueError, TypeError):
        result['errors'].append('invalid_json')
        result['parse_status'] = 'invalid'
        return result
    if not isinstance(obj, dict) or set(obj) != {'target', 'requested_attribute', 'answer_points', 'unresolved'}:
        result['errors'].append('invalid_top_level_schema')
    else:
        good = isinstance(obj['target'], str) and isinstance(obj['requested_attribute'], str)
        good = good and isinstance(obj['unresolved'], list) and all(isinstance(s, str) for s in obj['unresolved'])
        good = good and isinstance(obj['answer_points'], list)
        if good:
            good = all(isinstance(p, dict) and set(p) == {'point', 'source'} and isinstance(p['point'], str)
                       and isinstance(p['source'], list) and all(isinstance(s, str) for s in p['source'])
                       for p in obj['answer_points'])
        if not good:
            result['errors'].append('invalid_field_types')
        else:
            allowed = {p['id'] for p in passages} | {'model_knowledge', 'unresolved'}
            if any(source not in allowed for p in obj['answer_points'] for source in p['source']):
                result['errors'].append('unknown_source_id')
            words = len(' '.join([obj['target'], obj['requested_attribute']] +
                                [p['point'] for p in obj['answer_points']] + obj['unresolved']).split())
            result.update(content_word_count=words, within_target_words=60 <= words <= 90)
    result['parse_status'] = 'valid' if not result['errors'] else 'invalid'
    return result


class TransportFailure(Exception):
    """Only sanitized error codes are written to disk; never exception text."""

    def __init__(self, code, *, retryable=False, fatal=False, http_status=None, billing_uncertain=False):
        super().__init__(code)
        self.code = code
        self.retryable = retryable
        self.fatal = fatal
        self.http_status = http_status
        self.billing_uncertain = billing_uncertain


class StoreError(RuntimeError):
    pass


class RunStore:
    """One writer per run, atomic stage files, write-ahead attempt records."""

    def __init__(self, path, manifest):
        self.path = Path(path)
        self.manifest = copy.deepcopy(manifest)
        self.signature = digest(manifest)
        self.lock = self.path / 'run.lock'
        self._locked = False

    def __enter__(self):
        self.path.mkdir(parents=True, exist_ok=True)
        try:
            with self.lock.open('x', encoding='utf-8') as handle:
                handle.write(canonical({'pid': os.getpid(), 'created_utc': now()}))
            self._locked = True
            manifest_path = self.path / 'manifest.json'
            if manifest_path.exists():
                saved = read_json(manifest_path)
                if saved != {'signature': self.signature, 'inputs': self.manifest}:
                    raise StoreError('Manifest changed; use a new run directory')
            else:
                if any(self.path.glob('*.jsonl')) or (self.path / 'stages').exists():
                    raise StoreError('Existing records without a manifest')
                atomic_json(manifest_path, {'signature': self.signature, 'inputs': self.manifest})
            (self.path / 'stages').mkdir(exist_ok=True)
            (self.path / 'validations').mkdir(exist_ok=True)
            self.attempts = read_jsonl(self.path / 'attempts.jsonl') if (self.path / 'attempts.jsonl').exists() else []
            # A stage with physical attempts but no terminal cache is ambiguous.
            # Refuse automatic resume instead of potentially billing it twice.
            for event in self.attempts:
                if event['event'] == 'attempt_started' and not (self.path / 'stages' / (event['stage_key'] + '.json')).exists():
                    raise StoreError('Unresolved attempted stage; reconcile before resume')
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *args):
        if self._locked:
            self.lock.unlink()
            self._locked = False

    def cache(self, key):
        path = self.path / 'stages' / (key + '.json')
        if not path.exists():
            return None
        value = read_json(path)
        record_hash = value.pop('record_sha256', None)
        if record_hash != digest(value) or value.get('stage_key') != key or value.get('run_signature') != self.signature:
            raise StoreError('Corrupt or foreign stage cache')
        if value.get('request_sha256') != digest(value.get('request')):
            raise StoreError('Cached request hash mismatch')
        if value.get('text_sha256') != digest(value.get('final_text', '').encode('utf-8')):
            raise StoreError('Cached text hash mismatch')
        return value

    def save_stage(self, record):
        saved = {**record, 'record_sha256': digest(record)}
        atomic_json(self.path / 'stages' / (record['stage_key'] + '.json'), saved)
        self.event('stage_terminal', stage_key=record['stage_key'], status=record['status'],
                   parent_stage_keys=record['parent_stage_keys'])

    def event(self, event, **fields):
        append_event(self.path / 'events.jsonl', {'event': event, 'timestamp_utc': now(), 'run_signature': self.signature,
                                                'mode': self.manifest['mode'], **fields})

    def attempt_event(self, event, **fields):
        row = {'event': event, 'timestamp_utc': now(), 'run_signature': self.signature, 'mode': self.manifest['mode'], **fields}
        append_event(self.path / 'attempts.jsonl', row)
        self.attempts.append(row)

    def validation(self, record, kind, result):
        value = {'run_signature': self.signature, 'stage_key': record['stage_key'], 'kind': kind, 'result': result}
        path = self.path / 'validations' / (record['stage_key'] + '.' + kind + '.json')
        if path.exists() and read_json(path) != value:
            raise StoreError('Validation changed for cached stage')
        if not path.exists():
            atomic_json(path, value)
            self.event('validation', stage_key=record['stage_key'], kind=kind, result=result)


class StageClient:
    def __init__(self, protocol, store, transport, *, max_api_attempts, max_total_output_tokens,
                 sleep=time.sleep):
        self.protocol, self.store, self.transport = protocol, store, transport
        self.max_api_attempts = max_api_attempts
        self.max_total_output_tokens = max_total_output_tokens
        if type(max_api_attempts) is not int or type(max_total_output_tokens) is not int or max_api_attempts < 1 or max_total_output_tokens < 1:
            raise ValueError('Positive request and output-token resource caps are required')
        self.sleep = sleep
        self.abort_reason = None
        self.physical_attempts = sum(e['event'] == 'attempt_started' for e in store.attempts)
        self.reserved_output_tokens = sum(e.get('reserved_output_tokens', 0) for e in store.attempts if e['event'] == 'attempt_started')

    def stage(self, task, seed, branch, role, messages, parents, *, blocked_reason=None):
        payload = None if messages is None else build_payload(self.protocol, role, seed, messages)
        identity = {'run_signature': self.store.signature, 'task_id': task['task_id'], 'split': task['split'],
                    'seed': seed, 'branch': branch, 'stage': role, 'request': payload,
                    'parent_stage_keys': [p['stage_key'] for p in parents], 'blocked_reason': blocked_reason}
        key = digest(identity)
        cached = self.store.cache(key)
        if cached is not None:
            self.store.event('stage_cache_hit', stage_key=key)
            if cached.get('fatal'):
                self.abort_reason = cached['status']
            return cached
        record = {**identity, 'stage_key': key, 'mode': self.store.manifest['mode'], 'request_sha256': digest(payload), 'status': 'pending',
                  'final_text': '', 'text_sha256': digest(b''), 'finish_reason': None, 'usage': {},
                  'physical_attempts': 0, 'fatal': False, 'billing_uncertain_any_attempt': False,
                  'created_utc': now(), 'latency_seconds': 0.0}
        if blocked_reason or self.abort_reason:
            record.update(status='upstream_failure' if blocked_reason else 'run_aborted', error_code=blocked_reason or self.abort_reason)
            self.store.save_stage(record)
            return record
        for attempt in range(1, self.protocol['max_attempts_per_stage'] + 1):
            cap = payload['max_tokens']
            if self.physical_attempts >= self.max_api_attempts or self.reserved_output_tokens + cap > self.max_total_output_tokens:
                record.update(status='resource_limit', fatal=True, error_code='request_or_output_token_cap')
                self.abort_reason = 'resource_limit'
                break
            attempt_id = uuid.uuid4().hex
            self.store.attempt_event('attempt_started', attempt_id=attempt_id, stage_key=key, attempt=attempt,
                                     task_id=task['task_id'], seed=seed, branch=branch, stage=role,
                                     request=payload, parent_stage_keys=record['parent_stage_keys'], reserved_output_tokens=cap)
            self.physical_attempts += 1
            self.reserved_output_tokens += cap
            record['physical_attempts'] += 1
            clock = time.monotonic()
            retry = False
            for field in ['error_code', 'http_status', 'billing_uncertain', 'response']:
                record.pop(field, None)
            try:
                response = self.transport.send(copy.deepcopy(payload), {k: identity[k] for k in ['task_id', 'split', 'seed', 'branch', 'stage']})
                try:
                    canonical(response)
                    record['response'] = response
                    if response.get('model') != payload['model']:
                        raise TransportFailure('model_mismatch', fatal=True)
                    choice = response['choices'][0]
                    text = choice['message']['content']
                    finish = choice['finish_reason']
                    if not isinstance(text, str) or not isinstance(finish, str):
                        raise ValueError('Response types')
                    usage = response.get('usage', {})
                    if not isinstance(usage, dict) or any(type(v) is not int or v < 0 for k, v in usage.items() if k in ['prompt_tokens', 'completion_tokens', 'total_tokens']):
                        raise ValueError('Usage types')
                    record.update(final_text=text, text_sha256=digest(text.encode('utf-8')), finish_reason=finish,
                                  usage=usage, request_id=response.get('id'), returned_model=response['model'],
                                  output_truncated=finish == 'length', status='success' if text.strip() else 'empty_output')
                    if usage.get('completion_tokens', 0) > cap:
                        raise TransportFailure('provider_output_cap_exceeded', fatal=True)
                except (KeyError, IndexError, TypeError, ValueError, AttributeError):
                    raise TransportFailure('invalid_response', fatal=True)
            except TransportFailure as error:
                record.update(status=error.code, fatal=error.fatal, error_code=error.code,
                              http_status=error.http_status, billing_uncertain=error.billing_uncertain)
                record['billing_uncertain_any_attempt'] |= error.billing_uncertain
                retry = error.retryable and not error.fatal and attempt < self.protocol['max_attempts_per_stage']
                if error.fatal:
                    self.abort_reason = error.code
            except Exception as error:
                # Programming/transport errors are logged without credentials or exception messages.
                record.update(status='unexpected_transport_error', fatal=True, error_code=type(error).__name__)
                self.abort_reason = record['status']
            finally:
                record['latency_seconds'] += time.monotonic() - clock
                self.store.attempt_event('attempt_finished', attempt_id=attempt_id, stage_key=key, attempt=attempt,
                                         status=record['status'], retry_scheduled=retry,
                                         response=record.get('response'), error_code=record.get('error_code'),
                                         billing_uncertain=record.get('billing_uncertain', False))
            if not retry:
                break
            self.sleep(min(8, 2 ** attempt))
        self.store.save_stage(record)
        return record


def run_unit(client, task, retrieval, seed):
    """Four shared draft branches produce eight final rows and 14 stage nodes."""
    protocol = client.protocol
    task = sanitized_task(task)
    if retrieval['task_id'] != task['task_id']:
        raise ValueError('Retrieval belongs to another task')
    references = sanitized_passages(retrieval['passages'])
    tools = review_tools(protocol)
    rows = []
    pairs = sorted(PAIRS, key=lambda pair: digest([protocol['execution_seed'], task['task_id'], seed, pair[0]]))
    for initial, reviewed in pairs:
        planning, rag, _ = EXPECTED[initial]
        passages = references if rag else []
        ancestors, plan_record, plan_validation = [], None, None
        if planning:
            plan_record = client.stage(task, seed, initial, 'planner', build_messages(protocol, 'planner', task['question'], passages), [])
            ancestors.append(plan_record)
            if plan_record['status'] == 'success':
                plan_validation = validate_plan(plan_record['final_text'], passages, plan_record['finish_reason'])
                client.store.validation(plan_record, 'plan', plan_validation)
        plan_failed = planning and plan_record['status'] != 'success'
        draft_messages = None if plan_failed else build_messages(protocol, 'writer', task['question'], passages,
                                                                plan=plan_record['final_text'] if planning else None)
        draft = client.stage(task, seed, initial, 'writer', draft_messages, ancestors,
                             blocked_reason='planner_failed' if plan_failed else None)
        ancestors.append(draft)
        rows.append(final_row(client, task, seed, initial, draft, draft, plan_record, ancestors, passages, plan_validation))
        review_messages = None if draft['status'] != 'success' else build_messages(protocol, 'reviewer', task['question'], passages, draft=draft['final_text'])
        review = client.stage(task, seed, reviewed, 'reviewer', review_messages, [draft],
                              blocked_reason='writer_failed' if draft['status'] != 'success' else None)
        reviewed_ancestors = ancestors + [review]
        validation = None
        if review['status'] == 'success':
            validation = tools.validate_review(review['final_text'], draft['final_text'], review['finish_reason'])
            client.store.validation(review, 'review', validation)
            revision_messages = build_messages(protocol, 'revision', task['question'], passages, draft=draft['final_text'], feedback=tools.revision_feedback(validation))
        else:
            revision_messages = None
        revision = client.stage(task, seed, reviewed, 'revision', revision_messages, [draft, review],
                                blocked_reason='reviewer_failed' if review['status'] != 'success' else None)
        reviewed_ancestors.append(revision)
        row = final_row(client, task, seed, reviewed, revision, draft, plan_record, reviewed_ancestors, passages, plan_validation)
        row['review_validation'] = validation
        rows.append(row)
    return sorted(rows, key=lambda row: list(EXPECTED).index(row['condition']))


def final_row(client, task, seed, condition, output, draft, plan, stages, passages, plan_validation):
    p, r, m = EXPECTED[condition]
    text = output['final_text']
    return {'sample_id': f'{task["task_id"]}:{condition}:{seed}', 'task_id': task['task_id'], 'split': task['split'],
            'condition': condition, 'seed': seed, 'factors': {'planning': p, 'rag': r, 'review': m},
            'run_signature': client.store.signature, 'mode': client.store.manifest['mode'],
            'generation_status': output['status'], 'final_text': text, 'text_sha256': output['text_sha256'],
            'finish_reason': output['finish_reason'], 'program_length_check': review_tools(client.protocol).length_report(text),
            'draft_stage_key': draft['stage_key'], 'draft_text_sha256': draft['text_sha256'],
            'plan_stage_key': plan['stage_key'] if plan else None, 'plan_text_sha256': plan['text_sha256'] if plan else None,
            'plan_validation': plan_validation, 'retrieved_doc_ids': [p['id'] for p in passages],
            'stage_keys': [s['stage_key'] for s in stages], 'workflow_calls': len(stages),
            'physical_attempts_for_path': sum(s['physical_attempts'] for s in stages),
            'shared_initial_with': {'M': 'D', 'RM': 'R', 'PM': 'P', 'RPM': 'RP'}.get(condition),
            'workflow_usage': {k: sum(s['usage'].get(k, 0) for s in stages) for k in ['prompt_tokens', 'completion_tokens', 'total_tokens']}}


def make_manifest(protocol, tasks, retrievals, seeds, *, mode, limits):
    if mode not in ['offline_simulation', 'live']:
        raise ValueError('Explicit run mode is required')
    tasks = [sanitized_task(t) for t in tasks]
    if len({t['task_id'] for t in tasks}) != len(tasks) or not tasks:
        raise ValueError('Task list must be nonempty and unique')
    if not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Seed list must contain unique integers')
    if any(retrievals[t['task_id']]['task_id'] != t['task_id'] for t in tasks):
        raise ValueError('Retrieval belongs to another task')
    retrievals = {t['task_id']: {'task_id': t['task_id'], 'passages': sanitized_passages(retrievals[t['task_id']]['passages'])} for t in tasks}
    files = {str(p): digest(p.read_bytes()) for p in sorted(SOURCE.glob('*.py'))}
    files[str(SOURCE / 'protocol.json')] = digest((SOURCE / 'protocol.json').read_bytes())
    for name in ['config.json', 'data/tasks.jsonl', 'data/retrieval.jsonl']:
        original = Path(protocol['baseline_root']) / name
        files[str(original)] = digest(original.read_bytes())
    return {'mode': mode, 'protocol': protocol, 'tasks': tasks, 'retrievals': retrievals, 'seeds': list(seeds),
            'limits': limits, 'implementation_sha256': files}


def generation_coverage(task_ids, seeds, rows, started_units=()):
    """Count completed eight-condition units against every planned task and seed."""
    units = {}
    for row in rows:
        unit = units.setdefault((row['task_id'], row['seed']), {})
        unit[row['condition']] = row['generation_status']
    questions = {}
    completed_units = 0
    for task_id in task_ids:
        statuses = {}
        for seed in seeds:
            unit = units.get((task_id, seed), {})
            if len(unit) == len(EXPECTED) and all(value == 'success' for value in unit.values()):
                status = 'complete'
                completed_units += 1
            elif (task_id, seed) in started_units or any(value != 'not_started' for value in unit.values()):
                status = 'partial'
            else:
                status = 'not_started'
            statuses[str(seed)] = status
        distinct = set(statuses.values())
        question_status = statuses[str(seeds[0])] if len(distinct) == 1 else 'partial'
        questions[task_id] = {'status': question_status, 'by_seed': statuses}
    return {'planned_questions': len(questions), 'questions': questions,
            'planned_units': len(questions) * len(seeds), 'completed_units': completed_units}


def execute(protocol, tasks, retrievals, seeds, path, transport, *, mode, max_api_attempts, max_total_output_tokens, sleep=time.sleep):
    limits = {'max_api_attempts': max_api_attempts, 'max_total_output_tokens': max_total_output_tokens}
    manifest = make_manifest(protocol, tasks, retrievals, seeds, mode=mode, limits=limits)
    rows = []
    with RunStore(path, manifest) as store:
        client = StageClient(protocol, store, transport, sleep=sleep, **limits)
        units = sorted([(t, seed) for t in manifest['tasks'] for seed in seeds],
                       key=lambda unit: digest([protocol['execution_seed'], unit[0]['task_id'], unit[1]]))
        try:
            for task, seed in units:
                rows.extend(run_unit(client, task, manifest['retrievals'][task['task_id']], seed))
                atomic_json(store.path / 'outputs.json', rows)
                store.event('unit_finished', task_id=task['task_id'], seed=seed, rows=8)
                if client.abort_reason:
                    break
        except (KeyboardInterrupt, Exception) as error:
            client.abort_reason = type(error).__name__
            # Only committed rows can be scored after interruption.
            outputs = store.path / 'outputs.json'
            rows = read_json(outputs) if outputs.exists() else []
            raise
        finally:
            started = {(e['task_id'], e['seed']) for e in store.attempts if e['event'] == 'attempt_started'}
            coverage = generation_coverage([t['task_id'] for t in manifest['tasks']], seeds, rows, started)
            summary = {'mode': mode, 'run_signature': store.signature, **coverage,
                       'condition_outputs': len(rows), 'success_outputs': sum(r['generation_status'] == 'success' for r in rows),
                       'physical_attempts': client.physical_attempts, 'reserved_output_tokens': client.reserved_output_tokens,
                       'abort_reason': client.abort_reason, 'detector_runs': 0, 'finished_utc': now()}
            atomic_json(store.path / 'summary.json', summary)
    return rows, summary
