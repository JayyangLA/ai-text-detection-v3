"""Exercise the real executor with synthetic responses and all network calls blocked."""
from __future__ import annotations

import argparse
import copy
import io
import json
import re
import socket
import tempfile
import unittest
import urllib.request
import urllib.error
from contextlib import ExitStack, redirect_stderr
from pathlib import Path
from unittest.mock import patch

from workflow import (EXPECTED, SOURCE, RunStore, StoreError, TransportFailure, atomic_json,
                      build_messages, build_payload, canonical, digest, execute, load_protocol,
                      make_manifest, read_json, read_jsonl, validate_plan)

ROUTE = SOURCE.parent


def response(text, payload, finish='stop', model=None, usage=None):
    return {'id': 'OFFLINE_RESPONSE', 'model': model or payload['model'],
            'choices': [{'message': {'content': text}, 'finish_reason': finish}],
            'usage': usage if usage is not None else {'prompt_tokens': 10, 'completion_tokens': 12, 'total_tokens': 22}}


class SimulatedTransport:
    """Scripted test fixtures, not a language model or external service."""

    def __init__(self, actions=None):
        self.actions = {key: list(value) for key, value in (actions or {}).items()}
        self.calls = []

    def send(self, payload, context):
        self.calls.append({'request': copy.deepcopy(payload), 'context': dict(context)})
        choices = self.actions.get((context['branch'], context['stage']), [])
        if choices:
            action = choices.pop(0)
            if isinstance(action, Exception):
                raise action
            if callable(action):
                return action(payload, context)
            if isinstance(action, str):
                return response(action, payload)
            return copy.deepcopy(action)
        marker = f'{context["branch"]}_{context["seed"]}'
        if context['stage'] == 'planner':
            passage = re.search(r'<passage id="([^"]+)">', payload['messages'][1]['content'])
            plan = {'target': 'OFFLINE_PLAN_' + marker, 'requested_attribute': 'simulated attribute',
                    'answer_points': [{'point': ' '.join(['synthetic'] * 60),
                                       'source': [passage.group(1) if passage else 'model_knowledge']}],
                    'unresolved': ['OFFLINE_SIMULATION_ONLY']}
            return response(json.dumps(plan, ensure_ascii=False, indent=2), payload)
        if context['stage'] == 'reviewer':
            draft = re.search(r'<draft>\n(.*?)\n</draft>', payload['messages'][1]['content'], re.S).group(1)
            return response(json.dumps({'issues': [{'quote': draft.split()[0], 'suggestion': 'This is simulated content advice.'}]}), payload)
        return response('OFFLINE_SIMULATION_' + context['stage'].upper() + '_' + marker + ' ' + ' '.join(['synthetic'] * 74), payload)


class OfflineChecks(unittest.TestCase):
    def setUp(self):
        self.protocol = load_protocol()
        artifact = read_json(ROUTE / 'deliverables/EXAMPLE_STAGE_IO.json')
        meta = artifact['task_metadata']
        self.task = {'task_id': meta['task_id'], 'question': meta['question'], 'split': 'test',
                     'human_text': 'HUMAN_ANSWER_MUST_NOT_LEAK', 'qa_pairs': 'EVALUATION_QA_MUST_NOT_LEAK'}
        self.retrieval = {'task_id': self.task['task_id'], 'passages': artifact['existing_retrieval']['passages'],
                          'human_reference': 'RETRIEVAL_EXTRA_MUST_NOT_LEAK'}
        temp_root = (ROUTE / 'verification/tmp').resolve()
        temp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='case_', dir=temp_root)
        if not Path(self.temp.name).resolve().is_relative_to(temp_root):
            raise RuntimeError('Temporary verification path escaped the intended root')
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'run'

    def run_case(self, actions=None, *, seeds=None, path=None, **limits):
        transport = SimulatedTransport(actions)
        rows, summary = execute(self.protocol, [self.task], {self.task['task_id']: self.retrieval}, seeds or [1729],
                                path or self.path, transport, mode='offline_simulation',
                                max_api_attempts=limits.get('max_api_attempts', 1000),
                                max_total_output_tokens=limits.get('max_total_output_tokens', 1_000_000), sleep=lambda seconds: None)
        return rows, summary, transport

    def stage_records(self, path=None):
        return [read_json(p) for p in (path or self.path).joinpath('stages').glob('*.json')]

    def test_interrupt_persists_every_planned_question_before_first_output(self):
        class InterruptedTransport:
            def send(self, payload, context):
                raise KeyboardInterrupt()

        other = {**self.task, 'task_id': 'second'}
        refs = {self.task['task_id']: self.retrieval, 'second': {**self.retrieval, 'task_id': 'second'}}
        with self.assertRaises(KeyboardInterrupt):
            execute(self.protocol, [self.task, other], refs, [1729, 2718], self.path, InterruptedTransport(),
                    mode='offline_simulation', max_api_attempts=100, max_total_output_tokens=100000)
        summary = read_json(self.path / 'summary.json')
        self.assertEqual(summary['planned_units'], 4)
        self.assertEqual(summary['completed_units'], 0)
        self.assertEqual(summary['abort_reason'], 'KeyboardInterrupt')
        self.assertCountEqual([q['status'] for q in summary['questions'].values()], ['partial', 'not_started'])

    def test_all_eight_conditions_and_fourteen_stages(self):
        rows, summary, transport = self.run_case()
        self.assertEqual({r['condition'] for r in rows}, set(EXPECTED))
        self.assertEqual(len(transport.calls), 14)
        self.assertEqual(summary['success_outputs'], 8)
        self.assertEqual(len(self.stage_records()), 14)

    def test_two_plans_and_four_shared_drafts(self):
        rows, _, transport = self.run_case()
        by = {r['condition']: r for r in rows}
        self.assertEqual(sum(c['context']['stage'] == 'planner' for c in transport.calls), 2)
        self.assertEqual(sum(c['context']['stage'] == 'writer' for c in transport.calls), 4)
        for left, right in [('D', 'M'), ('R', 'RM'), ('P', 'PM'), ('RP', 'RPM')]:
            self.assertEqual(by[left]['draft_stage_key'], by[right]['draft_stage_key'])
            self.assertEqual(by[left]['draft_text_sha256'], by[right]['draft_text_sha256'])
            self.assertEqual(by[left]['plan_stage_key'], by[right]['plan_stage_key'])
            self.assertEqual(by[left]['stage_keys'], by[right]['stage_keys'][:-2])
        self.assertIsNone(by['D']['plan_stage_key'])
        self.assertNotEqual(by['P']['plan_stage_key'], by['RP']['plan_stage_key'])

    def test_prompts_match_reviewable_v02_artifact(self):
        artifact = read_json(ROUTE / 'deliverables/EXAMPLE_STAGE_IO.json')
        for role in ['planner', 'writer', 'reviewer', 'revision']:
            for key in ['system', 'user_template']:
                self.assertEqual(self.protocol['prompts'][role][key], artifact['prompt_templates'][role][key])
        for enabled, key in [(False, 'planner_without_rag'), (True, 'planner_with_rag')]:
            refs = self.retrieval['passages'] if enabled else []
            payload = build_payload(self.protocol, 'planner', 1729, build_messages(self.protocol, 'planner', self.task['question'], refs))
            self.assertEqual(payload, artifact['resolved_request_examples'][key])
        for refs, material, key in [([], None, 'writer_D_without_plan_or_rag'), (self.retrieval['passages'], None, 'writer_R_without_plan'),
                                    (self.retrieval['passages'], artifact['manually_authored_RP_to_RPM_example']['planner_output'], 'writer_RP_with_manual_plan')]:
            payload = build_payload(self.protocol, 'writer', 1729, build_messages(self.protocol, 'writer', self.task['question'], refs, plan=material))
            self.assertEqual(payload, artifact['resolved_request_examples'][key])

    def test_writer_system_is_identical_and_no_plan_is_empty_block(self):
        _, _, transport = self.run_case()
        writers = [c for c in transport.calls if c['context']['stage'] == 'writer']
        self.assertEqual(len({c['request']['messages'][0]['content'] for c in writers}), 1)
        for call in writers:
            user = call['request']['messages'][1]['content']
            if call['context']['branch'] in ['D', 'R']:
                self.assertIn('<prewriting_material>\n(none)\n</prewriting_material>', user)
            else:
                self.assertIn('OFFLINE_PLAN_', user)

    def test_reference_inputs_and_no_reference_answer_leak(self):
        _, _, transport = self.run_case()
        for call in transport.calls:
            user = call['request']['messages'][1]['content']
            rag = call['context']['branch'] in ['R', 'RM', 'RP', 'RPM']
            for passage in self.retrieval['passages']:
                self.assertEqual(passage['text'] in user, rag)
            if not rag:
                self.assertIn('<reference_passages>\n(none)\n</reference_passages>', user)
        saved = (self.path / 'manifest.json').read_text(encoding='utf-8') + canonical(transport.calls)
        for sentinel in ['HUMAN_ANSWER_MUST_NOT_LEAK', 'EVALUATION_QA_MUST_NOT_LEAK', 'RETRIEVAL_EXTRA_MUST_NOT_LEAK']:
            self.assertNotIn(sentinel, saved)

    def test_reviewer_revision_have_no_plan_and_use_the_actual_draft(self):
        rows, _, transport = self.run_case()
        stages = {r['stage_key']: r for r in self.stage_records()}
        for row in rows:
            if row['factors']['review']:
                for call in [c for c in transport.calls if c['context']['branch'] == row['condition']]:
                    text = canonical(call['request'])
                    self.assertNotIn('OFFLINE_PLAN_', text)
                    self.assertNotIn('prewriting_material', text)
                    self.assertIn(stages[row['draft_stage_key']]['final_text'], call['request']['messages'][1]['content'])

    def test_role_caps_seeds_and_response_format(self):
        _, _, transport = self.run_case(seeds=[1729, 2718])
        self.assertEqual(len(transport.calls), 28)
        for call in transport.calls:
            request, context = call['request'], call['context']
            self.assertEqual(request['max_tokens'], self.protocol['stage_tokens'][context['stage']])
            self.assertEqual(request['seed'], context['seed'])
            self.assertFalse(request['enable_thinking'])
            self.assertEqual(request['temperature'], 0.7)
            self.assertEqual('response_format' in request, context['stage'] == 'reviewer')

    def test_seed_stage_ids_do_not_cross(self):
        rows, summary, _ = self.run_case(seeds=[1729, 2718])
        self.assertEqual(len(rows), 16)
        keys = [{key for r in rows if r['seed'] == seed for key in r['stage_keys']} for seed in [1729, 2718]]
        self.assertFalse(keys[0] & keys[1])
        self.assertEqual(summary['physical_attempts'], 28)

    def test_complete_stage_and_attempt_logging(self):
        _, _, transport = self.run_case()
        attempts = read_jsonl(self.path / 'attempts.jsonl')
        starts = [e for e in attempts if e['event'] == 'attempt_started']
        ends = [e for e in attempts if e['event'] == 'attempt_finished']
        self.assertEqual(len(starts), 14)
        self.assertEqual({e['attempt_id'] for e in starts}, {e['attempt_id'] for e in ends})
        self.assertEqual([e['request'] for e in starts], [c['request'] for c in transport.calls])
        by = {r['stage_key']: r for r in self.stage_records()}
        for record in by.values():
            self.assertEqual(record['mode'], 'offline_simulation')
            self.assertEqual(record['text_sha256'], digest(record['final_text'].encode('utf-8')))
            self.assertTrue(all(key in by for key in record['parent_stage_keys']))
        self.assertEqual(len(list((self.path / 'validations').glob('*.json'))), 6)

    def test_invalid_plan_raw_forwarded_without_repair(self):
        raw = 'OFFLINE_INVALID_PLAN_NOT_JSON'
        rows, _, transport = self.run_case({('P', 'planner'): [raw]})
        by = {r['condition']: r for r in rows}
        self.assertEqual(by['P']['generation_status'], 'success')
        self.assertEqual(by['P']['plan_validation']['parse_status'], 'invalid')
        call = next(c for c in transport.calls if c['context']['branch'] == 'P' and c['context']['stage'] == 'writer')
        self.assertIn('<prewriting_material>\n' + raw + '\n</prewriting_material>', call['request']['messages'][1]['content'])
        self.assertEqual(len(transport.calls), 14)

    def test_unknown_source_and_wrong_types_are_rejected(self):
        valid = {'target': 'x', 'requested_attribute': 'y', 'answer_points': [{'point': 'z', 'source': ['not_supplied']}], 'unresolved': []}
        self.assertIn('unknown_source_id', validate_plan(json.dumps(valid), [])['errors'])
        for change in [{'target': []}, {'requested_attribute': 3}, {'answer_points': [{}]}, {'answer_points': [{'point': 'z', 'source': 'bad'}]}, {'unresolved': 'bad'}]:
            obj = {**valid, **change}
            self.assertEqual(validate_plan(json.dumps(obj), [])['parse_status'], 'invalid')

    def test_duplicate_keys_nonfinite_and_extra_fields_rejected(self):
        for raw in ['{"target":"x","target":"y"}', '{"target":NaN}', '[]', 'null', '{"extra":1}']:
            self.assertEqual(validate_plan(raw, [])['parse_status'], 'invalid')

    def test_word_count_excludes_json_keys_and_source_labels(self):
        plan = {'target': 'one', 'requested_attribute': 'two three', 'answer_points': [{'point': 'four five', 'source': ['model_knowledge']}], 'unresolved': ['six seven']}
        result = validate_plan(json.dumps(plan), [])
        self.assertEqual(result['content_word_count'], 7)
        self.assertFalse(result['within_target_words'])
        self.assertEqual(result['parse_status'], 'valid')

    def test_truncated_plan_is_flagged_and_still_forwarded(self):
        rows, _, transport = self.run_case({('P', 'planner'): [lambda p, c: response('OFFLINE_PARTIAL_PLAN', p, finish='length')]})
        row = next(r for r in rows if r['condition'] == 'P')
        self.assertIn('incomplete_response', row['plan_validation']['errors'])
        self.assertEqual(row['generation_status'], 'success')
        self.assertEqual(len(transport.calls), 14)

    def test_empty_plan_blocks_only_its_writer_and_reviewed_path(self):
        rows, _, transport = self.run_case({('P', 'planner'): ['   ']})
        by = {r['condition']: r for r in rows}
        self.assertEqual(by['P']['generation_status'], 'upstream_failure')
        self.assertEqual(by['PM']['generation_status'], 'upstream_failure')
        self.assertTrue(all(by[k]['generation_status'] == 'success' for k in set(by) - {'P', 'PM'}))
        self.assertFalse(any(c['context']['branch'] in ['P', 'PM'] and c['context']['stage'] != 'planner' for c in transport.calls))

    def test_writer_failure_retains_rows_without_fallback_text(self):
        rows, _, _ = self.run_case({('D', 'writer'): ['']})
        by = {r['condition']: r for r in rows}
        self.assertEqual(by['D']['generation_status'], 'empty_output')
        self.assertEqual(by['M']['generation_status'], 'upstream_failure')
        self.assertEqual(by['M']['final_text'], '')
        self.assertEqual(len(rows), 8)

    def test_invalid_review_is_quarantined_and_revision_runs(self):
        for raw in ['not JSON', '{"issues":[{"quote":"missing quote","suggestion":"Change this claim."}]}']:
            path = self.path.with_name('review_' + digest(raw)[:8])
            rows, _, transport = self.run_case({('M', 'reviewer'): [raw]}, path=path)
            row = next(r for r in rows if r['condition'] == 'M')
            self.assertEqual(row['generation_status'], 'success')
            call = next(c for c in transport.calls if c['context']['branch'] == 'M' and c['context']['stage'] == 'revision')
            self.assertIn('"content_issues": []', call['request']['messages'][1]['content'])
            self.assertEqual(len(transport.calls), 14)

    def test_empty_valid_review_still_calls_revision(self):
        rows, _, transport = self.run_case({('M', 'reviewer'): ['{"issues": []}']})
        self.assertEqual(next(r for r in rows if r['condition'] == 'M')['review_validation']['parse_status'], 'valid')
        self.assertEqual(sum(c['context']['stage'] == 'revision' for c in transport.calls), 4)

    def test_truncated_review_forwards_no_content_advice(self):
        rows, _, _ = self.run_case({('M', 'reviewer'): [lambda p, c: response('{"issues":[]}', p, finish='length')]})
        row = next(r for r in rows if r['condition'] == 'M')
        self.assertEqual(row['review_validation']['parse_status'], 'incomplete_response')
        self.assertEqual(row['generation_status'], 'success')

    def test_empty_reviewer_blocks_revision_only(self):
        rows, _, transport = self.run_case({('M', 'reviewer'): ['']})
        by = {r['condition']: r for r in rows}
        self.assertEqual(by['D']['generation_status'], 'success')
        self.assertEqual(by['M']['generation_status'], 'upstream_failure')
        self.assertFalse(any(c['context']['branch'] == 'M' and c['context']['stage'] == 'revision' for c in transport.calls))

    def test_empty_revision_does_not_fall_back_to_draft(self):
        rows, _, _ = self.run_case({('M', 'revision'): ['']})
        by = {r['condition']: r for r in rows}
        self.assertTrue(by['D']['final_text'])
        self.assertEqual(by['M']['generation_status'], 'empty_output')
        self.assertEqual(by['M']['final_text'], '')

    def test_technical_retry_has_same_payload_and_full_attempt_log(self):
        rows, _, transport = self.run_case({('P', 'planner'): [TransportFailure('http_429', retryable=True, http_status=429)]})
        calls = [c for c in transport.calls if c['context']['branch'] == 'P' and c['context']['stage'] == 'planner']
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])
        record = next(s for s in self.stage_records() if s['branch'] == 'P' and s['stage'] == 'planner')
        self.assertNotIn('error_code', record)
        self.assertEqual(record['physical_attempts'], 2)
        self.assertTrue(all(r['generation_status'] == 'success' for r in rows))

    def test_retry_exhaustion_blocks_downstream_without_content_retry(self):
        actions = [TransportFailure('network_error', retryable=True, billing_uncertain=True) for _ in range(3)]
        rows, _, transport = self.run_case({('P', 'planner'): actions})
        self.assertEqual(sum(c['context']['branch'] == 'P' and c['context']['stage'] == 'planner' for c in transport.calls), 3)
        self.assertEqual(next(r for r in rows if r['condition'] == 'PM')['generation_status'], 'upstream_failure')

    def test_timeout_billing_uncertainty_is_retained_after_success(self):
        self.run_case({('P', 'planner'): [TransportFailure('network_error', retryable=True, billing_uncertain=True)]})
        stage = next(s for s in self.stage_records() if s['branch'] == 'P' and s['stage'] == 'planner')
        self.assertEqual(stage['status'], 'success')
        self.assertTrue(stage['billing_uncertain_any_attempt'])
        attempts = [e for e in read_jsonl(self.path / 'attempts.jsonl') if e['event'] == 'attempt_finished' and e['stage_key'] == stage['stage_key']]
        self.assertEqual([a['billing_uncertain'] for a in attempts], [True, False])

    def test_fatal_error_stops_all_further_transport_calls(self):
        pairs = sorted(['D', 'R', 'P', 'RP'], key=lambda branch: digest([self.protocol['execution_seed'], self.task['task_id'], 1729, branch]))
        first = pairs[0]
        role = 'planner' if first in ['P', 'RP'] else 'writer'
        rows, summary, transport = self.run_case({(first, role): [TransportFailure('http_401', fatal=True, http_status=401)]})
        self.assertEqual(summary['abort_reason'], 'http_401')
        self.assertEqual(len(transport.calls), 1)
        self.assertEqual(len(rows), 8)

    def test_model_mismatch_and_bad_response_are_fatal(self):
        first = min(['D', 'R', 'P', 'RP'], key=lambda branch: digest([self.protocol['execution_seed'], self.task['task_id'], 1729, branch]))
        role = 'planner' if first in ['P', 'RP'] else 'writer'
        for index, action in enumerate([lambda p, c: response('text', p, model='OTHER_MODEL'), lambda p, c: None,
                                         lambda p, c: response('text', p, usage={'completion_tokens': 'bad'})]):
            _, summary, transport = self.run_case({(first, role): [action]}, path=self.path.with_name('malformed_' + str(index)))
            self.assertIsNotNone(summary['abort_reason'])
            self.assertEqual(len(transport.calls), 1)

    def test_resource_caps_stop_before_extra_request(self):
        for kwargs in [{'max_api_attempts': 1}, {'max_total_output_tokens': 1}]:
            _, summary, transport = self.run_case(path=self.path.with_name('limit_' + next(iter(kwargs))), **kwargs)
            self.assertEqual(summary['abort_reason'], 'resource_limit')
            self.assertLessEqual(len(transport.calls), 1)

    def test_resume_reuses_success_and_failed_stages_without_new_calls(self):
        for index, actions in enumerate([None, {('D', 'writer'): ['']} ]):
            path = self.path.with_name('resume_' + str(index))
            first, _, _ = self.run_case(actions, path=path)
            second, _, transport = self.run_case(path=path)
            self.assertEqual(first, second)
            self.assertEqual(transport.calls, [])

    def test_changed_manifest_or_mode_cannot_reuse_cache(self):
        self.run_case()
        self.protocol['prompts']['writer']['system'] += ' CHANGED'
        with self.assertRaises(StoreError):
            self.run_case()
        self.protocol = load_protocol()
        with self.assertRaises(StoreError):
            execute(self.protocol, [self.task], {self.task['task_id']: self.retrieval}, [1729], self.path,
                    SimulatedTransport(), mode='live', max_api_attempts=1000, max_total_output_tokens=1_000_000)

    def test_tampered_cache_is_rejected(self):
        self.run_case()
        path = next((self.path / 'stages').glob('*.json'))
        value = read_json(path)
        value['final_text'] += ' TAMPER'
        atomic_json(path, value)
        with self.assertRaises(StoreError):
            self.run_case()

    def test_unresolved_write_ahead_attempt_refuses_resume(self):
        manifest = make_manifest(self.protocol, [self.task], {self.task['task_id']: self.retrieval}, [1729],
                                 mode='offline_simulation', limits={'max_api_attempts': 1000, 'max_total_output_tokens': 1_000_000})
        with RunStore(self.path, manifest) as store:
            store.attempt_event('attempt_started', attempt_id='OFFLINE_INTERRUPTED', stage_key='missing', reserved_output_tokens=384)
        with self.assertRaises(StoreError):
            self.run_case()

    def test_one_writer_lock(self):
        manifest = make_manifest(self.protocol, [self.task], {self.task['task_id']: self.retrieval}, [1729], mode='offline_simulation', limits={})
        with RunStore(self.path, manifest):
            with self.assertRaises(FileExistsError):
                with RunStore(self.path, manifest):
                    self.fail('Second writer acquired lock')
            self.assertTrue((self.path / 'run.lock').exists())

    def test_wrong_retrieval_and_duplicate_seeds_rejected(self):
        wrong = copy.deepcopy(self.retrieval)
        wrong['task_id'] = 'another_question'
        with self.assertRaises(ValueError):
            make_manifest(self.protocol, [self.task], {self.task['task_id']: wrong}, [1729], mode='offline_simulation', limits={})
        with self.assertRaises(ValueError):
            make_manifest(self.protocol, [self.task], {self.task['task_id']: self.retrieval}, [1729, 1729], mode='offline_simulation', limits={})

    def test_cli_is_disabled_without_execute(self):
        import run_experiment
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            run_experiment.main([])
        self.assertEqual(error.exception.code, 2)

    def test_inactive_manifest_refuses_execution_before_loading_transport(self):
        import run_experiment
        template = SOURCE / 'RUN_MANIFEST_TEMPLATE.json'
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            run_experiment.main(['--execute', '--manifest', str(template), '--output', str(ROUTE / 'runs/DO_NOT_CREATE')])
        self.assertEqual(error.exception.code, 2)
        self.assertFalse((ROUTE / 'runs/DO_NOT_CREATE').exists())

    def test_http_adapter_serializes_only_payload_with_fake_opener(self):
        from live_transport import HTTPTransport
        captured = []

        def fake_opener(request, timeout):
            captured.append((request, timeout))
            return io.BytesIO(b'{"model":"offline","choices":[]}')

        adapter = HTTPTransport('https://example.invalid/v1', 'OFFLINE_DUMMY_KEY', interval=0, opener=fake_opener)
        body = {'messages': [{'role': 'user', 'content': 'OFFLINE_ONLY'}]}
        result = adapter.send(body, {'stage': 'writer', 'private_metadata': 'NOT_IN_REQUEST'})
        self.assertEqual(result['model'], 'offline')
        self.assertEqual(json.loads(captured[0][0].data), body)
        self.assertEqual(captured[0][0].get_header('Authorization'), 'Bearer OFFLINE_DUMMY_KEY')
        self.assertEqual(captured[0][0].full_url, 'https://example.invalid/v1/chat/completions')

    def test_http_status_mapping_with_fake_opener(self):
        from live_transport import HTTPTransport
        for status, retryable, fatal in [(401, False, True), (403, False, True), (404, False, True),
                                           (429, True, False), (503, True, False), (400, False, False)]:
            def fake_opener(request, timeout, code=status):
                raise urllib.error.HTTPError(request.full_url, code, 'SECRET_ERROR_BODY_NOT_LOGGED', {}, io.BytesIO(b'SECRET'))

            adapter = HTTPTransport('https://example.invalid/v1', 'OFFLINE_DUMMY_KEY', interval=0, opener=fake_opener)
            with self.assertRaises(TransportFailure) as caught:
                adapter.send({}, {})
            self.assertEqual(caught.exception.retryable, retryable)
            self.assertEqual(caught.exception.fatal, fatal)
            self.assertEqual(caught.exception.http_status, status)
            self.assertNotIn('SECRET', str(caught.exception))

    def test_http_decode_and_timeout_with_fake_opener(self):
        from live_transport import HTTPTransport
        adapter = HTTPTransport('https://example.invalid/v1', 'OFFLINE_DUMMY_KEY', interval=0,
                                opener=lambda request, timeout: io.BytesIO(b'not JSON'))
        with self.assertRaises(TransportFailure) as caught:
            adapter.send({}, {})
        self.assertTrue(caught.exception.fatal)

        def timeout_opener(request, timeout):
            raise TimeoutError('OFFLINE_TEST')

        adapter = HTTPTransport('https://example.invalid/v1', 'OFFLINE_DUMMY_KEY', interval=0, opener=timeout_opener)
        with self.assertRaises(TransportFailure) as caught:
            adapter.send({}, {})
        self.assertTrue(caught.exception.retryable)
        self.assertTrue(caught.exception.billing_uncertain)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROUTE / 'verification/offline')
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    network_attempts = []

    def blocked(*values, **kwargs):
        network_attempts.append('BLOCKED_NETWORK_ATTEMPT')
        raise AssertionError('Network access is prohibited in offline verification')

    originals = {str(p): None for p in [ROUTE / 'config.json', ROUTE / 'data/tasks.jsonl', ROUTE / 'data/retrieval.jsonl', SOURCE / 'review_tools.py']}
    before = {p: digest(Path(p).read_bytes()) for p in originals}
    with ExitStack() as stack:
        for target in ['socket.socket', 'socket.create_connection', 'urllib.request.urlopen',
                       'http.client.HTTPConnection.connect', 'http.client.HTTPSConnection.connect']:
            stack.enter_context(patch(target, blocked))
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(OfflineChecks)
        check_names = [test.id() for test in suite]
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        # Retain one fully logged smoke run using this same executor and fixture transport.
        if result.wasSuccessful():
            artifact = read_json(ROUTE / 'deliverables/EXAMPLE_STAGE_IO.json')
            task = {'task_id': artifact['task_metadata']['task_id'], 'question': artifact['task_metadata']['question'], 'split': 'test'}
            retrieval = {'task_id': task['task_id'], 'passages': artifact['existing_retrieval']['passages']}
            transport = SimulatedTransport()
            protocol = load_protocol()
            manifest = make_manifest(protocol, [task], {task['task_id']: retrieval}, [1729, 2718], mode='offline_simulation',
                                     limits={'max_api_attempts': 1000, 'max_total_output_tokens': 1_000_000})
            smoke_path = args.output / 'smoke_runs' / digest(manifest)
            rows, summary = execute(protocol, [task], {task['task_id']: retrieval}, [1729, 2718],
                                    smoke_path, transport, mode='offline_simulation',
                                    max_api_attempts=1000, max_total_output_tokens=1_000_000, sleep=lambda value: None)
            smoke = {'path': str(smoke_path), 'outputs': len(rows), 'unique_stages': len(list((smoke_path / 'stages').glob('*.json'))),
                     'new_simulated_transport_calls': len(transport.calls), 'summary': summary}
        else:
            smoke = None
    unchanged = all(digest(Path(p).read_bytes()) == h for p, h in before.items())
    report = {'mode': 'offline_verification', 'passed': result.wasSuccessful() and not network_attempts and unchanged,
              'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
              'checks': check_names,
              'network_attempts': len(network_attempts), 'actual_api_calls': 0, 'detector_runs': 0,
              'original_files_checked': len(before), 'original_files_unchanged': unchanged, 'smoke': smoke,
              'scope': 'Synthetic local responses only; not generation, detector scores, or scientific results.'}
    atomic_json(args.output / 'report.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
