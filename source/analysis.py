"""Eight-condition AUROC/TPR/FNR analysis over the shared native detector registry."""
from __future__ import annotations
import argparse
import bisect
import math
import random
from workflow import generation_coverage
from pathlib import Path
from project import (ROOT, atomic_json, conditions, digest, generation_protocol, load_config,
                     read_json, registry)


def auc(human, ai):
    if not human or not ai:
        raise ValueError('AUROC requires both classes')
    h = sorted(human)
    return sum(bisect.bisect_left(h, value) + .5 * (bisect.bisect_right(h, value) - bisect.bisect_left(h, value))
               for value in ai) / (len(h) * len(ai))


def cutoff(human, target_fpr):
    values = sorted(human)
    rank = math.ceil((len(values) + 1) * (1 - target_fpr))
    return values[rank - 1] if rank <= len(values) else None


def quantile(values, p):
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def direction(spec, name):
    if name == 'official_ai_positive':
        return spec['official_sign']
    if name == 'b21_frozen_compatible':
        return spec['b21_frozen_sign']
    raise ValueError('Unknown predeclared direction rule')


def freeze_rules(bundle, config):
    rules = {}
    reference = read_json(ROOT / 'provenance/primary_frozen_cutoffs.json')['cutoffs']
    for name, spec in registry(config).items():
        rules[name] = {}
        for view in bundle['views']:
            calibration = [r['views'][view]['scores'][name] for r in bundle['rows']
                           if r['label'] == 0 and r['split'] == 'calibration' and r['views'][view]['status'] == 'success']
            if len(calibration) != config['analysis']['calibration_expected_n']:
                raise ValueError('Incomplete independent human calibration: ' + name + '/' + view)
            if not all(math.isfinite(value) for value in calibration):
                raise ValueError('Nonfinite calibration score')
            rules[name][view] = {}
            for rule_name in config['analysis']['direction_rules']:
                sign = direction(spec, rule_name)
                cal = [sign * value for value in calibration]
                computed = cutoff(cal, config['analysis']['target_fpr'])
                chosen, origin = computed, 'V3 independent humans only; rank ceil((n+1)*(1-alpha))'
                if (view == 'primary' and config['analysis'].get('reuse_primary_b21_cutoffs', True)
                        and name in reference and rule_name in reference[name]):
                    chosen = reference[name][rule_name]
                    if computed is None or not math.isclose(computed, chosen, rel_tol=1e-6, abs_tol=1e-6):
                        raise ValueError('Human calibration drifted from frozen primary reference: ' + name)
                    origin = 'Copied fixed B2.1 primary threshold, checked against the same 100 humans'
                entries = {'human_calibrated': {'cutoff': chosen, 'operator': '>', 'sign': sign,
                                                'calibration_n': len(cal), 'origin': origin}}
                if rule_name == 'official_ai_positive' and config['analysis']['native_thresholds_secondary'] and spec['native_cutoff'] is not None:
                    entries['native_alert'] = {'cutoff': spec['native_cutoff'], 'operator': '>', 'sign': 1,
                                               'origin': spec.get('native_cutoff_origin', 'Native classifier operating point; secondary')}
                rules[name][view][rule_name] = entries
    return rules


def metric_values(human, arrays, threshold, names):
    result = {}
    for name in names:
        seeds = arrays[name]
        tpr = (sum(value > threshold for values in seeds for value in values) / sum(map(len, seeds))) if threshold is not None else None
        result[name] = {'auroc': sum(auc(human, values) for values in seeds) / len(seeds),
                        'tpr': tpr, 'fnr': None if tpr is None else 1 - tpr,
                        'fpr': sum(value > threshold for value in human) / len(human) if threshold is not None else None,
                        'mean_score': sum(map(sum, seeds)) / sum(map(len, seeds))}
    return result


def contrast_coefficients():
    protocol = generation_protocol()
    result = {left + '-' + right: {left: 1.0, right: -1.0} for left, right in protocol['primary_comparisons']}
    by_flags = {(c['planning'], c['rag'], c['review']): c['condition'] for c in protocol['conditions']}

    def planning_delta(rag, review):
        return {by_flags[True, rag, review]: 1.0, by_flags[False, rag, review]: -1.0}

    def combine(parts):
        combined = {}
        for weight, values in parts:
            for name, coefficient in values.items():
                combined[name] = combined.get(name, 0) + weight * coefficient
        return combined

    result['planning_mean_over_backgrounds'] = combine([(.25, planning_delta(r, m)) for r in [False, True] for m in [False, True]])
    for m in [False, True]:
        result['planning_by_rag_review_' + str(int(m))] = combine([(1, planning_delta(True, m)), (-1, planning_delta(False, m))])
    for r in [False, True]:
        result['planning_by_review_rag_' + str(int(r))] = combine([(1, planning_delta(r, True)), (-1, planning_delta(r, False))])
    return result


def contrasts(values, coefficients):
    return {contrast: {metric: None if any(values[name][metric] is None for name in weights)
                       else sum(weight * values[name][metric] for name, weight in weights.items())
                       for metric in ['auroc', 'tpr', 'fnr', 'mean_score']}
            for contrast, weights in coefficients.items()}


def validate_bundle(bundle, config):
    if bundle.get('payload_sha256') != digest({k: v for k, v in bundle.items() if k != 'payload_sha256'}):
        raise ValueError('Score payload checksum mismatch')
    detectors = registry(config)
    if bundle['registry'] != detectors or bundle['config_sha256'] != digest(config):
        raise ValueError('Registry/config does not match score manifest')
    if bundle['conditions'] != conditions():
        raise ValueError('Scored conditions differ from protocol')
    seen = set()
    for row in bundle['rows']:
        if row['sample_id'] in seen:
            raise ValueError('Duplicate sample ID')
        seen.add(row['sample_id'])
        if row['condition'] not in conditions() + ['human']:
            raise ValueError('Unknown condition')
        if (row['label'] == 0) != (row['condition'] == 'human'):
            raise ValueError('Human label/condition mismatch')
        for view in bundle['views']:
            item = row['views'][view]
            if item['status'] == 'success':
                if set(item['scores']) != set(detectors) or any(item['detector_status'].get(name) != 'success' for name in detectors):
                    raise ValueError('A native detector is missing; refusing partial analysis')
                if not all(math.isfinite(value) for value in item['scores'].values()):
                    raise ValueError('Nonfinite analysis input')


def analyze_bundle(bundle, config, *, evaluation_split=None):
    validate_bundle(bundle, config)
    evaluation_split = evaluation_split or bundle['evaluation_split']
    names = conditions()
    seeds = bundle['seeds']
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Invalid generation seeds')
    rules = freeze_rules(bundle, config)
    coefficients = contrast_coefficients()
    comparisons, exclusions = [], []
    expected_ai = {(name, seed) for name in names for seed in seeds}
    all_ids = sorted({r['task_id'] for r in bundle['rows'] if r['split'] == evaluation_split and r['label'] == 1})
    generated = [r for r in bundle['rows'] if r['split'] == evaluation_split and r['label'] == 1]
    coverage = generation_coverage(all_ids, seeds, generated)
    truncation = {}
    for name in names:
        successful = [r for r in generated if r['condition'] == name and r['generation_status'] == 'success']
        truncated = sum(r['finish_reason'] == 'length' for r in successful)
        truncation[name] = {'planned': coverage['planned_units'], 'successful': len(successful),
                            'truncated': truncated, 'rate': truncated / len(successful) if successful else None}
    for view in bundle['views']:
        by = {}
        humans_by_task = {}
        for row in bundle['rows']:
            if row['split'] != evaluation_split:
                continue
            key = row['task_id'], row['condition'], row['seed']
            if key in by:
                raise ValueError('Duplicate condition/seed in analysis')
            by[key] = row
            if row['label'] == 0 and row['views'][view]['status'] == 'success':
                humans_by_task[row['task_id']] = row
        complete = [task for task in all_ids if all((task, name, seed) in by and by[task, name, seed]['views'][view]['status'] == 'success'
                                                   for name, seed in expected_ai) and task in humans_by_task]
        human_ids = complete if view == 'matched' else sorted(humans_by_task)
        count_rule = config['analysis']['human_reference_count']
        expected_humans = count_rule[evaluation_split] if isinstance(count_rule, dict) else count_rule
        if view != 'matched' and len(human_ids) != expected_humans:
            raise ValueError('Incomplete fixed human reference set')
        exclusions.append({'view': view, 'complete_questions': len(complete), 'excluded_questions': [task for task in all_ids if task not in complete]})
        if not complete:
            continue
        # Every enabled detector participates in every analysis loop, from the same registry.
        for detector, spec in registry(config).items():
            for direction_name, operating_points in rules[detector][view].items():
                for point_name, rule in operating_points.items():
                    sign, threshold = rule['sign'], rule['cutoff']
                    h = [sign * humans_by_task[task]['views'][view]['scores'][detector] for task in human_ids]
                    a = {name: [[sign * by[task, name, seed]['views'][view]['scores'][detector] for task in complete] for seed in seeds] for name in names}
                    observed = metric_values(h, a, threshold, names)
                    delta = contrasts(observed, coefficients)
                    draws = {name: {metric: [] for metric in value} for name, value in delta.items()}
                    rng = random.Random(config['analysis']['bootstrap_seed'])
                    for _ in range(config['analysis']['bootstrap_replicates']):
                        ix = [rng.randrange(len(complete)) for _ in complete]
                        hi = ix if view == 'matched' else [rng.randrange(len(h)) for _ in h]
                        sampled_h = [h[i] for i in hi]
                        sampled_a = {name: [[values[i] for i in ix] for values in per_seed] for name, per_seed in a.items()}
                        sampled_delta = contrasts(metric_values(sampled_h, sampled_a, threshold, names), coefficients)
                        for name in draws:
                            for metric in draws[name]:
                                if sampled_delta[name][metric] is not None:
                                    draws[name][metric].append(sampled_delta[name][metric])
                    intervals = {name: {metric: {'estimate': estimate, 'ci95': [quantile(draws[name][metric], .025), quantile(draws[name][metric], .975)] if draws[name][metric] else None,
                                                'degenerate_bootstrap': len(set(draws[name][metric])) == 1}
                                        for metric, estimate in estimates.items()} for name, estimates in delta.items()}
                    comparisons.append({'detector': detector, 'view': view, 'direction_rule': direction_name,
                                         'operating_point': point_name, 'threshold': threshold, 'sign': sign,
                                         'calibration': rule, 'complete_questions': len(complete), 'human_reference_n': len(h),
                                         'question_ids': complete,
                                         'per_seed': {str(seed): metric_values(h, {name: [a[name][index]] for name in names}, threshold, names)
                                                      for index, seed in enumerate(seeds)},
                                         'mean_over_seeds': observed, 'contrasts': intervals})
    return {'experiment_id': 'v3', 'mode': bundle['mode'], 'score_signature': bundle['signature'],
            'detectors': list(registry(config)), 'conditions': names, 'seeds': seeds,
            'primary_direction_rule': config['analysis']['primary_direction_rule'], 'primary_view': config['analysis']['primary_view'],
            'generation_coverage': coverage, 'final_output_truncation_by_condition': truncation,
            'frozen_rules': rules, 'comparisons': comparisons, 'exclusions': exclusions,
            'bootstrap_unit': 'question: all eight conditions and seeds retained; fixed cutoffs; primary humans independently resampled; matched humans paired',
            'bootstrap_replicates': config['analysis']['bootstrap_replicates'],
            'interpretation': ['FNR = 1 - TPR; not independent evidence.', 'Directions are fixed; no V3 development/test sign selection.',
                               'B2.1-compatible direction is a separate operating rule, not an extra detector.',
                               'Percentile intervals are exploratory and uncorrected for multiple comparisons.',
                               'Calibration thresholds stay fixed during bootstrap.', 'Matched thresholds do not guarantee 5% test FPR after varying-length prefix selection.']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute or args.scores is None:
        parser.error('Analysis disabled without --execute and an explicit score artifact')
    path = args.scores.resolve()
    if not path.is_relative_to((ROOT / 'runs').resolve()):
        parser.error('Score artifact must belong to AI Text Detection v3/runs')
    config, bundle = load_config(), read_json(path)
    config['detection']['device'] = bundle['device']
    if bundle['mode'] != 'live':
        parser.error('Simulated scores cannot be reported as a real experiment')
    if bundle.get('generation_rows_verified') is not True:
        parser.error('Re-score the generation run to verify final stages and account for the full manifest')
    result = analyze_bundle(bundle, config)
    destination = path.with_name('metrics.json')
    if destination.exists() and read_json(destination)['score_signature'] != result['score_signature']:
        raise ValueError('Refuse to overwrite incompatible analysis')
    atomic_json(destination, result)
    print('Analyzed ' + ', '.join(result['detectors']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
