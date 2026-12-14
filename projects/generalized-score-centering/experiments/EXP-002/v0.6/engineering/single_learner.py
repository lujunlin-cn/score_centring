"""One seed on one sampler/learner pair. The caller owns launch and execution freeze."""
from functools import partial

import accelerated_learner
import fused_rollout
import linked_sampling
import training
from build_data import MODELS
from probe_paired_step import scoped
from reward_gate import arms
from single_training import prefetched


def plan(*, mode='verl', prefetch=2):
    """Include this execution choice in the single-host wrapper's freeze."""
    if mode not in ('fused', 'copy', 'verl') or type(prefetch) is not int or prefetch not in (1, 2):
        raise ValueError('Invalid single-host sampler or prefetch depth')
    return dict(mode=mode, prefetch=prefetch, sampler=0, learner=1, width=2,
                scope='within one update', gradient='accelerated_learner.accumulate_group',
                diagnostics='single_diagnostics.evaluate', cached_initial=[MODELS[0]], overlap=[MODELS[1]])


def _verl_sample(*args, **kwargs):
    stats = {}
    group = linked_sampling.generate(*args, **kwargs, mode='verl', statistics=stats)
    if not stats.get('verl_offload'):
        raise RuntimeError('Requested veRL offload was not used')
    return group


def _two_ahead(draw, start, stop, pool):
    for position, group, _ in prefetched(draw, start, stop, pool, depth=2):
        yield position, group
        del group


def _publish(path, value):
    # training._train appends replay metadata in a different order from fresh
    # journals. Preserve the original bytes, including the final peak_bytes field.
    if path.name.startswith('update_') and path.exists():
        value = value.copy()
        value['peak_bytes'] = value.pop('peak_bytes')
    training.publish(path, value)


def train(case, sampler, tokenizer, valid, config, *, mode='verl', prefetch=2):
    """Reuse the original paired SGD, checkpoint, restart and stop handling."""
    settings = plan(mode=mode, prefetch=prefetch)
    name = config['model']
    if (name not in MODELS or config['seed'] not in training.SEEDS or config['width'] != settings['width']
            or config['arms'] != list(arms(name))):
        raise ValueError('Expected a registered seed, width two and the original model arms')
    if (case/'logs/stopped.json').exists():
        raise RuntimeError('Training stop already recorded')
    if mode == 'verl':
        # Import on the main thread before any sampling or learner work begins.
        import verl.utils.activation_offload
        generate = _verl_sample
    elif mode == 'copy':
        generate = partial(linked_sampling.generate, mode='copy')
    else:
        generate = fused_rollout.generate
    (case/'logs').mkdir(parents=True, exist_ok=True)
    training.publish(case/'run_manifest.json', config)
    training.publish(case/'single_learner.json', settings)
    # Private bindings isolate concurrent callers. A resumed step uses the
    # same iterator and strict journal verification as its initial execution.
    ordered = training.ordered_groups if prefetch == 1 else _two_ahead
    loop = scoped(training._train, ordered_groups=ordered, publish=_publish)
    run = scoped(training.train, _train=loop)
    return run(case, sampler, tokenizer, valid, config, sample_group=generate,
               accumulate=accelerated_learner.accumulate_group, prefetch=True)


def run_case(root, freeze, name, seed, tokenizer):
    """Dispatch one seed per process after the single-host execution freeze.

    The launcher records freeze['single_learner'] = plan(...) and assigns the
    process-local sampler/learner pair. An old two-host freeze is incompatible.
    """
    from unittest.mock import patch
    import diagnostics
    import run_experiment
    import single_diagnostics

    settings = freeze.get('single_learner')
    if ('parallel_cases' in freeze or not isinstance(settings, dict)
            or settings != plan(mode=settings.get('mode'), prefetch=settings.get('prefetch'))
            or freeze.get('protocol') != 'EXP-002/v0.6' or name not in MODELS or seed not in training.SEEDS
            or freeze.get('gates', {}).get('widths', {}).get(name) != 2
            or freeze.get('models') != list(MODELS) or freeze.get('seeds') != list(training.SEEDS)
            or training.read(root/'execution_freeze.json') != freeze):
        raise ValueError('Expected a matching single-host EXP-002 v0.6 execution freeze')
    bound_train = partial(train, mode=settings['mode'], prefetch=settings['prefetch'])
    worker = scoped(run_experiment.run_case, train=bound_train)
    original = diagnostics.evaluate

    def evaluate(*args):
        # run_case imports evaluate locally. Restore the original inside its
        # callback so the single-host adapter can reuse the condition writer.
        with patch.object(diagnostics, 'evaluate', original):
            return single_diagnostics.evaluate(*args)

    with patch.object(diagnostics, 'evaluate', evaluate):
        return worker(root, freeze, name, seed, tokenizer)
