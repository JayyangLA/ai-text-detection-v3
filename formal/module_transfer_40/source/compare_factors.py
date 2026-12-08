"""Compare module, generator, and dataset changes using the archived V3 scores."""
from itertools import combinations

import numpy as np

from analyze import archived_scores, resampling
from compare import CONDITIONS, DOMAINS, intervals, key
from prepare import V3, D_ONLY, EXPANSION, atomic_json, digest, read_json


def metric_samples(values, human, threshold, common_threshold, weights):
    question_weights, human_weights = weights
    ai = values[..., None]
    pair_wins = ((ai > human) + 0.5 * (ai == human)).mean(axis=2)
    misses = (values <= threshold).mean(axis=2)
    common_misses = (values <= common_threshold).mean(axis=2)

    estimates = np.stack((pair_wins.mean(axis=(1, 2)), misses.mean(axis=1),
                          common_misses.mean(axis=1)), axis=-1)
    auc_samples = np.stack([((question_weights @ wins) * human_weights).sum(axis=1)
                            for wins in pair_wins], axis=-1)
    samples = np.stack((auc_samples, question_weights @ misses.T,
                        question_weights @ common_misses.T), axis=-1)
    return estimates, samples


def metric_difference(new, old):
    return tuple(changed - baseline for changed, baseline in zip(new, old))


def contrast(new, old, common_threshold=False):
    # Positive values indicate a lower AUROC or a higher FNR in the new condition.
    columns = [0, 2 if common_threshold else 1]
    direction = np.array([-1, 1])
    estimates, draws = metric_difference(new, old)
    return dict(zip(
        ('auroc_drop', 'fnr_increase'),
        intervals(estimates[columns] * direction, draws[:, columns] * direction),
    ))


def main():
    design = read_json(EXPANSION / 'data/design.json')
    published = read_json(EXPANSION / 'results/comparison.json')
    original = read_json(V3 / 'runs/test20_two_seeds/scores.json')
    mage = read_json(V3 / 'analysis/mage_test20/scores.json')
    baseline = read_json(D_ONLY / 'scores.json')['rows']
    assert mage['input_payload_sha256'] == original['payload_sha256']
    assert digest(design) == published['design_sha256']

    qwen, deepseek = design['models']
    ids = {domain: design['original_ids'][domain] + design['new_ids'][domain]
           for domain in DOMAINS}
    replicates = design['bootstrap_replicates']
    rng = np.random.default_rng(design['bootstrap_seed'])
    # Resample the two unrelated question pools independently.
    weights = {domain: resampling(100, len(ids[domain]), replicates, rng)
               for domain in DOMAINS}

    results = {}
    checked_cells = 0
    for name, record in published['results'].items():
        sign = record['sign']
        ai, humans = archived_scores(name, original, mage, baseline, sign, qwen)
        for row in read_json(EXPANSION / 'results/scores' / f'{name}.json')['rows']:
            k = key(row)
            assert k not in ai
            ai[k] = sign * row['score']
        expected_count = (sum(map(len, ids.values())) * len(design['models'])
                          * len(CONDITIONS) * len(design['seeds']))
        assert len(ai) == expected_count and all(np.isfinite(score) for score in ai.values())

        operating_points = record['domain_operating_points']
        common_threshold = operating_points['ASQA']['threshold']
        arms = [(model, condition) for model in design['models'] for condition in CONDITIONS]
        metrics, human_fpr = {}, {}
        for domain, questions in ids.items():
            test_refs = humans[domain, 'test']
            human = np.array([test_refs[q] for q in questions]
                             + [s for q, s in test_refs.items() if q not in questions])
            assert len(human) == 100
            operating_point = operating_points[domain]
            threshold = operating_point['threshold']
            assert int((human > threshold).sum()) == operating_point['test_fp']
            human_fpr[domain] = {'domain_threshold': float((human > threshold).mean()),
                                 'asqa_threshold': float((human > common_threshold).mean())}
            values = np.array([[[ai[domain, model, q, seed, arm] for seed in design['seeds']]
                                for q in questions] for model, arm in arms])
            estimates, samples = metric_samples(values, human, threshold,
                                                common_threshold, weights[domain])
            for i, (model, condition) in enumerate(arms):
                expected = record['combined40'][f'{domain}/{model}']['conditions'][condition]
                np.testing.assert_allclose(estimates[i, :2], [expected['auroc'], expected['fnr']],
                                           atol=1e-12, rtol=0)
                checked_cells += 1
                metrics[domain, model, condition] = estimates[i], samples[:, i]

        within_domain = {}
        for domain in DOMAINS:
            qwen_metrics = {c: metrics[domain, qwen, c] for c in CONDITIONS}
            deepseek_metrics = {c: metrics[domain, deepseek, c] for c in CONDITIONS}
            modules = ('R', 'M', 'S')
            interventions = {c: qwen_metrics[c] for c in modules}
            interventions['generator'] = deepseek_metrics['D']
            within_domain[domain] = {
                'versus_qwen_direct': {c: contrast(after, qwen_metrics['D'])
                                       for c, after in interventions.items()},
                'pairwise': {f'{a}_versus_{b}': contrast(interventions[a], interventions[b])
                             for a, b in combinations(('generator', 'R', 'M', 'S'), 2)},
                'versus_deepseek_direct': {c: contrast(deepseek_metrics[c], deepseek_metrics['D'])
                                           for c in modules},
                'generator_by_workflow': {c: contrast(deepseek_metrics[c], qwen_metrics[c])
                                          for c in CONDITIONS},
                'module_effect_deepseek_minus_qwen': {
                    c: contrast(metric_difference(deepseek_metrics[c], deepseek_metrics['D']),
                                metric_difference(qwen_metrics[c], qwen_metrics['D']))
                    for c in modules
                },
            }

        dataset_switch = {}
        for label, model in (('Qwen', qwen), ('DeepSeek', deepseek)):
            asqa = metrics['ASQA', model, 'D']
            lfrqa = metrics['LFRQA', model, 'D']
            dataset_switch[label] = {
                'domain_thresholds': contrast(lfrqa, asqa),
                'frozen_asqa_threshold': contrast(lfrqa, asqa, common_threshold=True),
            }
        lfrqa_qwen = metrics['LFRQA', qwen, 'D']
        asqa_alternatives = {'generator': metrics['ASQA', deepseek, 'D'],
                             **{c: metrics['ASQA', qwen, c] for c in ('R', 'M', 'S')}}
        results[name] = {
            'within_domain': within_domain,
            'asqa_to_lfrqa_direct': dataset_switch,
            'asqa_alternative_versus_dataset_switch': {
                c: contrast(alternative, lfrqa_qwen) for c, alternative in asqa_alternatives.items()
            },
            'test_human_fpr': human_fpr,
        }

    output = EXPANSION / 'results/factor_effects.json'
    atomic_json(output, {
        'view': 'primary',
        'questions_per_domain': {domain: len(questions) for domain, questions in ids.items()},
        'seeds': design['seeds'],
        'models': {'Qwen': qwen, 'DeepSeek': deepseek},
        'bootstrap_replicates': replicates,
        'bootstrap_seed': design['bootstrap_seed'],
        'bootstrap_unit': 'question within dataset; group both seeds and paired human reference',
        'intervals': 'unadjusted percentile 95%',
        'signs': {'auroc_drop': 'baseline minus changed',
                  'fnr_increase': 'changed minus baseline'},
        'published_cells_verified': checked_cells,
        'design_sha256': digest(design),
        'comparison_sha256': digest(published),
        'results': results,
    })
    print(f'Verified {checked_cells} published cells and wrote {output}')


if __name__ == '__main__':
    main()
