"""Offline audit regressions. All examples are synthetic, with no production imports."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

import check_receipts as audit


class ReceiptTests(unittest.TestCase):
    def test_journal_tamper(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "row_000.json"
            record = {"data": {"tokens": [1, 2, 3]}}
            record["sha256"] = audit.digest(record["data"])
            path.write_text(json.dumps(record), encoding="utf8")
            self.assertEqual(audit.envelope(path), record["data"])
            record["data"]["tokens"][1] = 4
            path.write_text(json.dumps(record), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "altered receipt"):
                audit.envelope(path)

    def test_grade_only_last_complete_answer(self):
        question = {"numbers": [1, 3, 3, 5], "target": 6}
        text = "<answer>0</answer>\n<answer>(1/3)*3+5</answer><answer>"
        self.assertEqual(audit.grade(text, False, question), ("correct", "correct"))
        self.assertEqual(audit.grade(text, True, question), ("format", "invalid_token"))
        fixtures = {
            "1/(3-3)+5": ("expression", "division_by_zero"),
            "6": ("numbers", "number_multiset"),
            "1+3+3+5": ("math", "value"),
            "1**3+3+5": ("expression", "syntax"),
            "6 = 6": ("format", "answer_format"),
        }
        for expr, expected in fixtures.items():
            with self.subTest(expr=expr):
                self.assertEqual(audit.grade(f"<answer>{expr}</answer>", False, question), expected)

    def test_microblock_order_and_boundaries(self):
        lengths = [1, 3, 19, 18, 1, 1, 2, 2]
        blocks = list(audit.microblocks(lengths))
        self.assertEqual(list(map(len, blocks)), [4, 32, 5, 2, 4])
        self.assertEqual(blocks[1][:6], [4, 23, 5, 24, 6, 25])
        self.assertEqual(sorted(i for block in blocks for i in block), list(range(sum(lengths))))


class WireTests(unittest.TestCase):
    def test_id_stream_padding_and_domain(self):
        ids = [audit.VOCAB - 1, 0, 10001]
        raw = sum(x << (18*i) for i, x in enumerate(ids)).to_bytes(7, "little")
        self.assertEqual(audit.unpack(raw, len(ids)).tolist(), ids)
        with self.assertRaisesRegex(ValueError, "padding"):
            audit.unpack(raw[:-1] + bytes([raw[-1] | 128]), len(ids))
        with self.assertRaisesRegex(ValueError, "18-bit"):
            audit.unpack(audit.VOCAB.to_bytes(3, "little"), 1)
        with self.assertRaisesRegex(ValueError, "byte count"):
            audit.unpack(raw[:-1], len(ids))

    def test_head_tie_order_and_duplicate(self):
        table = np.zeros(32, dtype=audit.ID_PROB)
        table["id"] = np.arange(32)
        table["prob"] = 1/32
        self.assertEqual(len(audit.head_rows(table.tobytes(), 1)[0]), 32)
        table["id"][:2] = [1, 0]
        with self.assertRaisesRegex(ValueError, "order"):
            audit.head_rows(table.tobytes(), 1)
        table["id"][:2] = [0, 0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.head_rows(table.tobytes(), 1)

    def test_draw_coordinates_match_dense_rng(self):
        stream = ("test", 1, "primary", 7)
        ids = [audit.VOCAB - 1, 0, 2, 2, 3, 12345]
        sample = audit.clock_sample(audit.generator(*stream), ids)
        source = audit.generator(*stream).random_raw(audit.VOCAB)
        for index in ids:
            u = ((int(source[index]) >> 12) + 0.5)*2**-52
            self.assertEqual(sample[index], -math.log1p(-u))
        self.assertTrue(0 < audit.midpoint(0) < audit.midpoint(2**64 - 1) < 1)

    def test_visible_competitor_rejects_false_winner(self):
        stream = ("test", 0, "MC32/extra", 2)
        head = {4: .4, 12: .2, 40: .1}
        clocks = audit.clock_sample(audit.generator(*stream), list(head))
        order = sorted(head, key=lambda i: clocks[i]/head[i])
        time = audit.race_check(*stream, order[0], head)
        self.assertEqual(time, clocks[order[0]] / head[order[0]])
        with self.assertRaisesRegex(ValueError, "competitor"):
            audit.race_check(*stream, order[-1], head)

    def test_clock_window_includes_both_edges(self):
        a = math.log(4096)/4095
        b = 4096*a
        for bits, bins in [(24, 108), (32, 28266)]:
            self.assertEqual(audit.clock_index(bits, a, .5), 0)
            self.assertEqual(audit.clock_index(bits, b, .5), bins)
            self.assertEqual(audit.clock_index(bits, math.nextafter(a, 0), .5), bins+1)
            self.assertEqual(audit.clock_index(bits, math.nextafter(b, math.inf), .5), bins+1)


class RiskTests(unittest.TestCase):
    def test_signed_bias_and_zero_groups(self):
        vectors = np.zeros((len(audit.LABELS), 2))
        vectors[0] = [1, 1]
        vectors[1] = [2, 0]
        vectors[2] = [-1, 2]
        vectors[-1] = [-2, 1]
        row = dict(labels=audit.LABELS, gram=vectors @ vectors.T, coefficients=[1, -1])
        values = audit.risks(row)
        self.assertEqual(values["MC"], dict(mse=4.5, bias2=-2., variance=6.5))
        self.assertEqual(values["MC"], values["P"])
        self.assertEqual(values["TOP32"], dict(mse=5., bias2=5., variance=0.))
        row["coefficients"] = [0]*8
        with self.assertRaisesRegex(ValueError, "Constant reward"):
            audit.risks(row)
        row["gram"][:] = 0
        self.assertTrue(all(x == 0 for method in audit.risks(row).values() for x in method.values()))

    def test_indefinite_and_corrupted_gram(self):
        for matrix in [[[1, 2], [2, 1]], [[0, .01], [.01, 1]], [[1, 2], [0, 2]], [[1, 0], [0, math.nan]]]:
            with self.assertRaises(ValueError):
                audit.checked_gram(matrix, 2)

    @staticmethod
    def examples():
        rows = []
        for i, seed in enumerate(audit.SEEDS):
            for j in range(32):
                base = (i+1)*(j+1)
                risk = {m: dict(mse=base, variance=base, bias2=0.) for m in audit.METHODS}
                risk["G"] = dict(mse=.8*base, variance=.8*base, bias2=0.)
                rows.append(dict(phase="confirm", seed=seed, sid=f"{i}_{j}", reference_norm2=1.,
                                 correct=1, tokens=1024, reasons={"correct": 1, "value": 7}, metrics=risk))
        return rows

    def test_no_bootstrap_for_incomplete_confirmation(self):
        rows = self.examples()[:-1]
        with self.assertRaisesRegex(ValueError, "Incomplete confirmation"):
            audit.bootstrap([rows[:32], rows[32:64], rows[64:]])
        summary, draws, deletion = audit.summarize_phase(rows, "confirm")
        self.assertEqual((summary["bootstrap_draws"], draws, deletion), (0, {}, {}))
        self.assertEqual(audit.classify(summary), "UNRESOLVED")

    def test_paired_bootstrap_deletions_and_thresholds(self):
        rows = self.examples()
        summary, samples, deletions = audit.summarize_phase(rows, "confirm")
        main = summary["comparisons"]["G_vs_MC"]
        self.assertEqual(samples["MC"].shape, (5000, 3))
        self.assertEqual(main["valid_resamples"], 5000)
        self.assertEqual(len(deletions["G_vs_MC"]), 99)
        np.testing.assert_allclose(main["ci95"], [.2, .2])
        indices = np.random.default_rng(20261216).integers(32, size=(3, 32))
        first = np.mean((indices+1)*np.arange(1, 4)[:, None])
        self.assertAlmostEqual(samples["MC"][0, 0], first)
        self.assertEqual(audit.classify(summary), "SUPPORTED")
        for ci, verdict in [([-.15, -.01], "REVERSE"), ([-.1, .02], "BELOW_TARGET"),
                            ([.05, .25], "UNRESOLVED"), ([.051, .25], "SUPPORTED")]:
            main["ci95"] = ci
            self.assertEqual(audit.classify(summary), verdict)
        main["valid_resamples"] = 4749
        self.assertEqual(audit.classify(summary), "UNRESOLVED")
        main["valid_resamples"] = 4750
        self.assertEqual(audit.classify(summary), "SUPPORTED")
        main["seed_gains"] = [.1, -.2, -.1]
        self.assertEqual(audit.classify(summary), "UNRESOLVED")
        main["seed_gains"] = [.1, .2, .3]
        main["leave_one_seed"] = [0., .1, .1]
        self.assertEqual(audit.classify(summary), "UNRESOLVED")
        main["leave_one_seed"] = [.1, .1, .1]
        summary["by_seed"][str(audit.SEEDS[1])]["mixed"] = 7
        self.assertEqual(audit.classify(summary), "UNRESOLVED")

    def test_deletion_keeps_seeds_equally_weighted(self):
        rows = self.examples()
        rows[0]["metrics"]["G"]["mse"] = 100
        gains = audit.sensitivity([rows[:32], rows[32:64], rows[64:]], "G", "MC")
        self.assertAlmostEqual(gains["group", audit.SEEDS[0], 0, "0_0"], .2)
        self.assertAlmostEqual(gains["seed", audit.SEEDS[0], None, None], .2)
        baseline = 16.5 + 33 + 48
        expected = .2 - (100-.8)/(32 * baseline)
        self.assertAlmostEqual(gains["group", audit.SEEDS[2], 31, "2_31"], expected)
        self.assertIsNone(audit.gain(1., 0.))


if __name__ == "__main__":
    unittest.main()
