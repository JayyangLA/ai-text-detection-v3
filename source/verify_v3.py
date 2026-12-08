"""Synthetic five-detector integration checks; no ML model or network may load."""
from __future__ import annotations
import ast
import builtins
import copy
import io
import json
import math
import re
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

from project import ROOT, atomic_json, conditions, digest, load_config, read_json, registry, inspect_asset
from detectors import build_views, score_records, load_generation_rows
from verify_offline import SimulatedTransport
from workflow import execute, load_protocol, read_jsonl
from analysis import analyze_bundle, auc, cutoff, freeze_rules
from native_backends import BACKENDS, softmax_probability, split_super, superannotate_category


class FakeTokenizer:
    def encode(self, text, **kwargs):
        return text.split()

    def decode(self, ids, **kwargs):
        return ' '.join(ids)


def fixture_rows(config):
    rows = []

    def human(task, value, split):
        return {'sample_id': task + ':human', 'task_id': task, 'split': split, 'condition': 'human',
                'seed': None, 'label': 0, 'generation_status': 'human_reference',
                'final_text': f'OFFLINE_SYNTHETIC v={value:.3f} ' + 'word ' * 26}

    for i in range(config['analysis']['calibration_expected_n']):
        rows.append(human('cal_' + str(i), .01 + .02 * i, 'calibration'))
    for i in range(3):
        task = 'OFFLINE_QUESTION_' + str(i)
        rows.append(human(task, .3 + .05 * i, 'test'))
        for ci, name in enumerate(conditions()):
            for seed in [1729, 2718]:
                value = .6 + .1 * ('P' in name) - .08 * ('R' in name) - .04 * ('M' in name) + .01 * i + .005 * (seed == 2718)
                rows.append({'sample_id': f'{task}:{name}:{seed}', 'task_id': task, 'split': 'test',
                             'condition': name, 'seed': seed, 'label': 1, 'generation_status': 'success', 'finish_reason': 'stop',
                             'final_text': f'OFFLINE_SYNTHETIC v={value:.3f} ' + 'word ' * (17 + ci)})
    return rows


class FakeFactory:
    def __init__(self, bad=False):
        self.loaded, self.closed, self.calls, self.bad = [], [], [], bad

    def __call__(self, spec, config):
        owner = self
        owner.loaded.append(spec['id'])

        class Backend:
            def score(self, text):
                owner.calls.append((spec['id'], text))
                value = float(re.search(r'v=([0-9.]+)', text).group(1))
                # Deliberately below-chance synthetic RADAR scores test that signs are not selected from data.
                if spec.get('ai_class') == 0:
                    value = 1 - value
                return {'score': math.nan if owner.bad else value,
                        'audit': {'mode': 'offline_simulation', 'not_a_model_result': True}}

            def close(self):
                owner.closed.append(spec['id'])
        return Backend()


def reseal(bundle):
    bundle['payload_sha256'] = digest({k: v for k, v in bundle.items() if k != 'payload_sha256'})


class B3Checks(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.config['analysis'].update(calibration_expected_n=20, human_reference_count=3,
                                       bootstrap_replicates=12, reuse_primary_b21_cutoffs=False)
        tmp_root = (ROOT / 'verification/tmp').resolve()
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='v3_', dir=tmp_root)
        assert Path(self.temp.name).resolve().is_relative_to(tmp_root)
        self.addCleanup(self.temp.cleanup)

    def score(self, config=None, rows=None, cache_dir=None, factory=None):
        cfg = config or self.config
        return score_records(rows or fixture_rows(cfg), cfg, FakeTokenizer(), factory or FakeFactory(),
                             seeds=[1729, 2718], cache_dir=cache_dir, mode='offline_simulation')

    def budget_limited_run(self):
        tasks = [t for t in read_jsonl(ROOT / 'data/tasks.jsonl') if t['split'] == 'dev'][:3]
        refs = {r['task_id']: r for r in read_jsonl(ROOT / 'data/retrieval.jsonl')}
        path = Path(self.temp.name) / 'run'
        # Exercise the production artifact reader with a local scripted transport.
        _, summary = execute(load_protocol(), tasks, refs, [1729], path, SimulatedTransport(),
                             mode='live', max_api_attempts=14, max_total_output_tokens=100000)
        return path, summary

    def test_budget_abort_manifest_survives_scoring_and_analysis(self):
        path, summary = self.budget_limited_run()
        rows, seeds = load_generation_rows(path)
        questions = summary['questions']
        self.assertEqual(summary['planned_units'], 3)
        self.assertEqual(summary['completed_units'], 1)
        self.assertCountEqual([q['status'] for q in questions.values()], ['complete', 'partial', 'not_started'])
        self.config['analysis'].update(calibration_expected_n=100, human_reference_count={'dev': 20})
        # Supply synthetic values without changing identity, status or truncation.
        for row in rows:
            if row['final_text']:
                row['final_text'] = 'v=0.5 ' + 'word ' * 20
        bundle = score_records(rows, self.config, FakeTokenizer(), FakeFactory(), seeds=seeds, mode='offline_simulation')
        result = analyze_bundle(bundle, self.config)
        self.assertEqual(result['generation_coverage']['questions'], questions)
        for view in result['exclusions']:
            self.assertEqual(view['complete_questions'], 1)
            self.assertCountEqual(view['excluded_questions'], [q for q in questions if questions[q]['status'] != 'complete'])

    def test_unverified_final_text_or_terminal_stage_is_rejected(self):
        path, _ = self.budget_limited_run()
        outputs = path / 'outputs.json'
        original = read_json(outputs)
        for condition in ['D', 'RPM']:
            row = next(r for r in original if r['condition'] == condition and r['generation_status'] == 'success')
            index = original.index(row)
            for change in ['stale_hash', 'updated_hash', 'wrong_stage', 'missing_stage', 'finish_reason']:
                with self.subTest(condition=condition, change=change):
                    rows = copy.deepcopy(original)
                    altered = rows[index]
                    if change in ['stale_hash', 'updated_hash']:
                        altered['final_text'] += ' changed'
                        if change == 'updated_hash':
                            altered['text_sha256'] = digest(altered['final_text'].encode())
                    elif change == 'wrong_stage':
                        altered['stage_keys'] = next(r['stage_keys'] for r in original if r['condition'] != condition)
                    elif change == 'missing_stage':
                        altered['stage_keys'] = ['0' * 64]
                    else:
                        altered['finish_reason'] = 'length'
                    atomic_json(outputs, rows)
                    with self.assertRaisesRegex(ValueError, row['sample_id']):
                        load_generation_rows(path)

    def test_final_truncation_counts_all_eight_conditions_before_view_exclusion(self):
        rows = fixture_rows(self.config)
        for row in rows:
            if row['condition'] == 'RPM':
                row.update(generation_status='upstream_failure', finish_reason=None, final_text='')
            elif row['condition'] == 'P' and row['seed'] == 1729:
                row['finish_reason'] = 'length'
        result = analyze_bundle(self.score(rows=rows), self.config)
        self.assertEqual(result['comparisons'], [])
        self.assertTrue(all(v['complete_questions'] == 0 for v in result['exclusions']))
        counts = result['final_output_truncation_by_condition']
        self.assertEqual(set(counts), set(conditions()))
        self.assertEqual(counts['P'], dict(planned=6, successful=6, truncated=3, rate=.5))
        self.assertEqual(counts['RPM'], dict(planned=6, successful=0, truncated=0, rate=None))
        self.assertTrue(all(counts[n]['rate'] == 0 for n in conditions() if n not in ['P', 'RPM']))

    def test_default_five_are_native_and_enabled(self):
        self.assertEqual(set(registry(self.config)), {'fast_gpt2', 'desklib', 'roberta', 'superannotate', 'radar'})
        for spec in registry(self.config).values():
            self.assertIn(spec['backend'], BACKENDS)

    def test_modules_do_not_duplicate_detector_name_lists(self):
        for name in ['detectors.py', 'analysis.py']:
            tree = ast.parse((ROOT / 'source' / name).read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    self.assertFalse(any(isinstance(t, ast.Name) and t.id == 'DETECTORS' and isinstance(node.value, (ast.List, ast.Tuple)) for t in node.targets))

    def test_all_five_score_every_valid_view(self):
        factory = FakeFactory()
        bundle = self.score(factory=factory)
        self.assertEqual(set(factory.loaded), set(registry(self.config)))
        self.assertEqual(set(factory.closed), set(factory.loaded))
        for row in bundle['rows']:
            for view in row['views'].values():
                if view['status'] == 'success':
                    self.assertEqual(set(view['scores']), set(registry(self.config)))
                    self.assertTrue(all(s == 'success' for s in view['detector_status'].values()))

    def test_analysis_covers_all_detectors_and_four_planning_pairs(self):
        result = analyze_bundle(self.score(), self.config)
        self.assertEqual(set(result['detectors']), set(registry(self.config)))
        self.assertEqual(len(result['conditions']), 8)
        for item in result['comparisons']:
            self.assertTrue({'P-D', 'RP-R', 'PM-M', 'RPM-RM'} <= set(item['contrasts']))
            for metrics in item['mean_over_seeds'].values():
                if metrics['tpr'] is not None:
                    self.assertAlmostEqual(metrics['fnr'], 1 - metrics['tpr'])

    def test_extra_registry_entry_automatically_reaches_scoring_and_analysis(self):
        extra = copy.deepcopy(self.config['detectors'][2])
        extra.update(id='offline_extra_detector', display_name='OFFLINE_EXTRA')
        self.config['detectors'].append(extra)
        bundle = self.score()
        result = analyze_bundle(bundle, self.config)
        self.assertEqual(len(bundle['registry']), 6)
        self.assertEqual(len(result['detectors']), 6)
        self.assertIn(extra['id'], {r['detector'] for r in result['comparisons']})

    def test_duplicate_detector_ids_are_rejected(self):
        self.config['detectors'].append(copy.deepcopy(self.config['detectors'][0]))
        with self.assertRaises(ValueError):
            registry(self.config)

    def test_matched_prefix_is_shared_across_all_eight_conditions_and_seeds(self):
        rows = build_views(fixture_rows(self.config), self.config, FakeTokenizer(), [1729, 2718])
        for task in ['OFFLINE_QUESTION_0', 'OFFLINE_QUESTION_1', 'OFFLINE_QUESTION_2']:
            group = [r for r in rows if r['task_id'] == task]
            self.assertEqual(len(group), 17)
            self.assertEqual(len({r['views']['matched']['gpt2_tokens'] for r in group}), 1)

    def test_incomplete_question_is_not_selectively_included(self):
        rows = fixture_rows(self.config)
        missing = next(r for r in rows if r['condition'] == 'RPM')
        task = missing['task_id']
        rows.remove(missing)
        bundle = self.score(rows=rows)
        self.assertTrue(all(r['views']['matched']['status'] == 'incomplete_question_block' for r in bundle['rows'] if r['task_id'] == task))
        result = analyze_bundle(bundle, self.config)
        self.assertTrue(all(r['complete_questions'] == 2 for r in result['comparisons']))

    def test_missing_active_detector_score_refuses_partial_analysis(self):
        bundle = self.score()
        row = next(r for r in bundle['rows'] if r['split'] == 'test')
        del row['views']['primary']['scores']['radar']
        reseal(bundle)
        with self.assertRaises(ValueError):
            analyze_bundle(bundle, self.config)

    def test_missing_calibration_refuses_threshold_fitting(self):
        rows = fixture_rows(self.config)
        rows.remove(next(r for r in rows if r['split'] == 'calibration'))
        with self.assertRaises(ValueError):
            analyze_bundle(self.score(rows=rows), self.config)

    def test_no_development_or_test_selected_sign_flip(self):
        result = analyze_bundle(self.score(), self.config)
        items = [r for r in result['comparisons'] if r['detector'] == 'radar' and r['view'] == 'primary']
        self.assertTrue(all(r['sign'] == 1 for r in items))
        self.assertTrue(all(r['mean_over_seeds']['D']['auroc'] < .5 for r in items))

    def test_test_scores_do_not_change_calibration(self):
        bundle = self.score()
        before = freeze_rules(bundle, self.config)
        for row in bundle['rows']:
            if row['split'] == 'test':
                for view in row['views'].values():
                    view['scores'] = {k: value + 100 for k, value in view['scores'].items()}
        self.assertEqual(before, freeze_rules(bundle, self.config))

    def test_native_operating_points_do_not_become_additional_detectors(self):
        result = analyze_bundle(self.score(), self.config)
        self.assertEqual(len(result['detectors']), 5)
        native = [r for r in result['comparisons'] if r['operating_point'] == 'native_alert']
        self.assertTrue(native)
        self.assertTrue(all(r['direction_rule'] == 'official_ai_positive' and r['sign'] == 1 for r in native))

    def test_score_cache_reuse_needs_no_backend_load_or_forward(self):
        cache = Path(self.temp.name) / 'cache'
        first = self.score(cache_dir=cache)
        factory = FakeFactory()
        second = self.score(cache_dir=cache, factory=factory)
        self.assertEqual(first, second)
        self.assertEqual(factory.loaded, [])
        self.assertEqual(factory.calls, [])

    def test_cache_tampering_is_detected(self):
        cache = Path(self.temp.name) / 'cache'
        self.score(cache_dir=cache)
        file = next(cache.rglob('*.json'))
        value = read_json(file)
        next(iter(value['values'].values()))['score'] += 10
        atomic_json(file, value)
        with self.assertRaises(ValueError):
            self.score(cache_dir=cache)

    def test_nonfinite_backend_output_fails_and_closes_backend(self):
        factory = FakeFactory(bad=True)
        with self.assertRaises(ValueError):
            self.score(factory=factory)
        self.assertEqual(factory.loaded, factory.closed)

    def test_score_artifact_checksum_rejects_tampering(self):
        bundle = self.score()
        bundle['rows'][0]['views']['primary']['scores']['radar'] = .2
        with self.assertRaises(ValueError):
            analyze_bundle(bundle, self.config)

    def test_auc_ties_and_threshold_order_statistic(self):
        self.assertEqual(auc([0, 1], [0, 1]), .5)
        self.assertEqual(auc([0, 1], [2, 3]), 1)
        self.assertEqual(cutoff(list(range(100)), .05), 95)
        self.assertAlmostEqual(softmax_probability([2, 0], 0), math.exp(2) / (math.exp(2) + 1), places=14)

    def test_superannotate_categories_use_strict_boundaries(self):
        self.assertEqual(superannotate_category(.7), 'uncertain')
        self.assertEqual(superannotate_category(.7001), 'probably_generated')
        self.assertEqual(superannotate_category(.9), 'probably_generated')

    def test_superannotate_chunking_preserves_upstream_boundary(self):
        tokenizer = FakeTokenizer()
        text = 'word ' * 511
        self.assertEqual(split_super(text, tokenizer), [text])
        long_sentence = 'word ' * 513
        chunks = split_super(long_sentence, tokenizer, lambda text: [text])
        self.assertEqual(chunks[0], '')
        self.assertEqual(chunks[1], long_sentence.strip())

    def test_scoring_and_analysis_entries_are_disabled_by_default(self):
        import detectors
        import analysis
        for function in [detectors.main, analysis.main]:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                function([])
            self.assertEqual(caught.exception.code, 2)

    def test_detector_list_does_not_load_a_model(self):
        import detectors
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(detectors.main(['--list']), 0)
        self.assertEqual(set(output.getvalue().splitlines()), set(registry(self.config)))

    def test_development_split_and_cpu_metadata_remain_analyzable(self):
        self.config['analysis']['human_reference_count'] = {'dev': 3, 'test': 100}
        self.config['detection']['device'] = 'cpu'
        rows = fixture_rows(self.config)
        for row in rows:
            if row['split'] == 'test':
                row['split'] = 'dev'
        bundle = self.score(rows=rows)
        self.assertEqual(bundle['evaluation_split'], 'dev')
        self.assertEqual(bundle['device'], 'cpu')
        result = analyze_bundle(bundle, self.config)
        self.assertTrue(all(r['human_reference_n'] == 3 for r in result['comparisons']))


def main():
    attempted_network, attempted_ml = [], []
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.split('.')[0] in ['torch', 'transformers', 'safetensors']:
            attempted_ml.append(name)
            raise AssertionError('ML model libraries may not load in registry integration checks')
        return original_import(name, *args, **kwargs)

    def block_network(*args, **kwargs):
        attempted_network.append(True)
        raise AssertionError('Network prohibited')

    with ExitStack() as stack:
        stack.enter_context(patch('builtins.__import__', guarded_import))
        for target in ['socket.socket', 'socket.create_connection', 'urllib.request.urlopen',
                       'http.client.HTTPConnection.connect', 'http.client.HTTPSConnection.connect']:
            stack.enter_context(patch(target, block_network))
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(B3Checks)
        names = [test.id() for test in suite]
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    assets = [inspect_asset(load_config(), name) for name in load_config()['models']]
    report = {'experiment_id': 'v3', 'mode': 'offline_verification', 'tests_run': result.testsRun,
              'passed': result.wasSuccessful() and not attempted_network and not attempted_ml and all(not a['missing'] for a in assets),
              'failures': len(result.failures), 'errors': len(result.errors), 'checks': names,
              'actual_api_calls': 0, 'actual_detector_inference': 0, 'network_attempts': len(attempted_network),
              'ml_library_import_attempts': len(attempted_ml), 'native_detector_ids': list(registry(load_config())),
              'assets': assets, 'scope': 'Synthetic fixtures only; no real generation, model loading or scoring.'}
    atomic_json(ROOT / 'verification/native_detectors_report.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
