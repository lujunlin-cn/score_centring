"""Device field semantics, coverage, duplicate journals and matching probe evidence."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import summarize_devices as summary


def at(seconds):
    return datetime.fromtimestamp(1797206400 + seconds, timezone.utc).isoformat()


def sample(t, *, host='master', core=0, power=100, card='6', hbm=1024):
    row = dict(power_w=power, ai_core_percent=core, hbm_mb=hbm, processes=[99])
    raw = (f'| {card} 910B2 | OK | {power} 41 0 / 0 |\n'
           f'| 0 | 0000:A3:00.0 | {core if core is not None else "N/A"} 0 / 0 {hbm} / 65536 |\n')
    return dict(host=host, time=at(t), devices={card: row}, raw=raw)


class Summaries(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def monitor(self, records, name='node_0.jsonl', suffix=''):
        path = self.root/name
        path.write_text(''.join(json.dumps(row)+'\n' for row in records)+suffix, encoding='utf8')
        return path

    def update(self, seed, step, finish, duration, *, tokens=1000, model='Qwen3-0.6B', smoke=False):
        case = self.root/model/str(seed)
        logs = case/'logs'
        logs.mkdir(parents=True, exist_ok=True)
        row = dict(model=model, seed=seed, step=step, responses=64, prompt_groups=8, mixed_groups=4,
                   elapsed_s=duration, finished=at(finish), valid_tokens=tokens, peak_bytes=[101, 202],
                   arms={arm: dict(valid_tokens=tokens) for arm in ('AB' if model.endswith('0.6B') else 'A')})
        (case/'run_manifest.json').write_text(json.dumps(dict(engineering_only=smoke, seed=seed, model=model)))
        output = logs/f'update_{step:02d}.json'
        output.write_text(json.dumps(row))
        return output

    def test_distinguishes_zero_utilization_power_and_missing_observations(self):
        records = [sample(0, core=0, power=120), sample(30, core=0, power=140),
                   sample(60, core=None, power=110), dict(time=at(90), host='master', error='timeout'),
                   sample(120, core=20, power=200), sample(210, core=60, power=220, hbm=4000)]
        path = self.monitor(records, suffix='{"time":')
        report = summary.summarize_monitors([path])
        node = report['nodes'][0]
        self.assertEqual(node['errors'], 1)
        self.assertEqual(node['checked_raw_samples'], 5)
        self.assertTrue(node['incomplete_tail_ignored'])
        self.assertEqual(node['long_gaps'], 1)
        card = node['physical_devices']['6']
        self.assertEqual(card['ai_core_percent']['time_weighted_mean'], 0)
        self.assertEqual(card['ai_core_percent']['zero_sample_fraction'], .5)
        self.assertEqual(card['ai_core_percent']['covered_s'], 30)
        self.assertEqual(card['power_w']['covered_s'], 60)
        self.assertAlmostEqual(card['power_w']['observed_energy_wh'], (130+125)*30/3600)
        self.assertEqual(card['hbm_mb']['sampled_peak'], 4000)
        self.assertEqual(card['process_samples_by_pid'], {99: 5})
        self.assertAlmostEqual(report['ai_core_percent']['allocation_time_coverage'], 30/(8*210))

    def test_intervals_clip_to_requested_timezone_window(self):
        left = self.monitor([sample(0, core=0), sample(30, core=60), sample(60, core=40)])
        right = self.monitor([sample(15, host='worker', core=40), sample(45, host='worker', core=20)],
                             'node_1.jsonl')
        report = summary.summarize_monitors([left, right], summary.stamp(at(15)), summary.stamp(at(45)))
        self.assertEqual(report['window_s'], 30.)
        self.assertEqual(report['detected_cards'], 2)
        self.assertEqual(report['ai_core_percent']['covered_card_seconds'], 60.)
        self.assertEqual(report['ai_core_percent']['allocation_time_coverage'], .25)
        self.assertEqual(report['ai_core_percent']['time_weighted_mean'], (45+55+30+30)/4)
        with self.assertRaises(ValueError):
            summary.stamp('2026-12-14T09:00:00')
        with self.assertRaises(ValueError):
            summary.summarize_monitors([left, left])

    def test_missing_card_gap_cannot_be_interpolated(self):
        middle = sample(30, card='2')
        path = self.monitor([sample(0), middle, sample(60)])
        node = summary.summarize_monitors([path])['nodes'][0]
        self.assertIsNone(node['physical_devices']['6']['power_w']['observed_energy_wh'])
        self.assertEqual(node['physical_devices']['2']['ai_core_percent']['samples'], 1)
        with self.assertRaisesRegex(ValueError, 'non-increasing'):
            summary.summarize_monitors([self.monitor([sample(0), sample(0)])])

    def test_invalid_raw_columns_and_malformed_lines(self):
        row = sample(0)
        row['devices']['6']['ai_core_percent'] = 100
        with self.assertRaisesRegex(ValueError, 'AICore'):
            summary.summarize_monitors([self.monitor([row])])
        with self.assertRaisesRegex(ValueError, 'complete monitor row'):
            summary.summarize_monitors([self.monitor([sample(0)], suffix='invalid\n')])

    def test_three_seeds_use_wall_clock_and_shared_ab_denominator(self):
        for seed in (1, 2, 3):
            self.update(seed, 1, 20, 20)
            self.update(seed, 2, 50, 20)
        report = summary.summarize_updates([self.root, self.root/'Qwen3-0.6B'/'1'])
        model, = report['by_model']
        self.assertEqual(model['updates'], 6)
        self.assertEqual(model['responses'], 384)
        self.assertEqual(model['valid_tokens'], 6000)
        self.assertEqual(model['valid_tokens_per_wall_s'], 120.)
        self.assertEqual(model['wall_s'], 50.)
        self.assertEqual(model['projected_64_step_critical_path_s'], 64*30)
        for seed in report['by_seed']:
            self.assertEqual(seed['estimated_remaining_training_s'], 62*30)
        report = summary.summarize_updates([self.root], summary.stamp(at(10)), summary.stamp(at(55)))
        self.assertEqual(report['excluded_by_window'], 3)
        self.assertEqual(report['by_model'][0]['updates'], 3)

    def test_engineering_has_no_formal_progress_and_stopped_case_has_no_eta(self):
        smoke = self.update(1, 1, 15, 10, smoke=True)
        case = self.update(2, 1, 25, 12, model='Qwen3-1.7B')
        (case.parent/'stopped.json').write_text('{}')
        report = summary.summarize_updates([smoke, case])
        self.assertEqual(len(report['by_model']), 2)
        self.assertTrue(all(item['remaining_steps'] is None for item in report['by_seed']))
        row = summary.read(smoke)
        row['arms']['B']['valid_tokens'] += 1
        smoke.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, 'denominator'):
            summary.summarize_updates([smoke])

    def test_command_aligns_telemetry_with_update_and_preserves_previous_file(self):
        self.monitor([sample(0, core=80), sample(30, core=0), sample(60, core=0)])
        self.update(1, 1, 60, 30, tokens=3000)
        output = self.root/'summary.json'
        args = ['summarize_devices.py', '--monitor', str(self.root), '--updates', str(self.root),
                '--output', str(output)]
        with patch('sys.argv', args):
            summary.main()
            with self.assertRaises(FileExistsError):
                summary.main()
        result = summary.read(output)
        self.assertEqual(result['monitor']['ai_core_percent']['time_weighted_mean'], 20.)
        model, = result['training']['by_model']
        self.assertEqual(model['allocation_during_update_span']['ai_core_percent']['time_weighted_mean'], 0.)
        self.assertEqual(model['valid_tokens_per_allocated_card_s'], 12.5)
        self.assertIsNone(model['estimated_remaining_training_s'])

    def test_match_only_identical_full_trajectory_references(self):
        base = self.root/'base'
        base.mkdir()
        identity = dict(batch=2, length=1024, model='Qwen3-1.7B', arm='A', q_sha256='a'*64)
        reference = dict(identity=identity, forward_s=10, backward_s=30, peak_bytes=800,
                         gradient_sha256='d'*64)
        raw = json.dumps(reference).encode()
        (base/'reference.json').write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        variants = []
        for index, seconds in enumerate((20, 16, 17)):
            directory = self.root/f'candidate-{index}'
            directory.mkdir()
            variants.append(directory)
            metadata = dict(identity=identity, reference_sha256=digest if index < 2 else 'f'*64)
            timing = dict(elapsed_s=seconds, forward_s=2., loss_s=1., backward_s=seconds-3, peak_bytes=900)
            delta = dict(rel_l2=.009)
            for file, data in {'summary': dict(metadata=metadata, runtime=timing, delta=delta),
                               'gradient': dict(timing=timing, gradient_sha256='b'*64, within_tolerance=True, delta=delta),
                               'forward': dict(exact_probability=True, q_sha256='a'*64),
                               'loss': dict(exact_loss=True)}.items():
                (directory/f'{file}.json').write_text(json.dumps(data))
        baseline, wide, dx, other = summary.summarize_probes([base, *variants])
        self.assertEqual(baseline['elapsed_s'], 40)
        self.assertEqual(wide['speedup_vs_matching_reference'], 2.)
        self.assertEqual(dx['speedup_vs_first_candidate'], 20/16)
        self.assertTrue(dx['same_gradient_as_first_candidate'])
        self.assertIsNone(other['speedup_vs_matching_reference'])
        (variants[0]/'loss.json').write_text('{"exact_loss": false}')
        with self.assertRaisesRegex(ValueError, 'Invalid engineering'):
            summary.summarize_probes([variants[0]])


if __name__ == '__main__':
    unittest.main()
