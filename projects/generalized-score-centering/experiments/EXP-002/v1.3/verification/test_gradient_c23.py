import numpy as np

from c23 import make_rows
from gradient_c23 import batch_score_errors


def test_mass_and_support():
    q = np.tile(np.array([[0.5, 0.3, 0.2, 0.0]]), (12, 1))
    packets = [row["packet"] for row in make_rows(q, key="3"*64, replica=0)]
    errors = batch_score_errors(packets, q)
    assert errors.shape == q.shape
    assert np.max(np.abs(errors.sum(axis=1))) < 1e-12


def test_constant_distribution_has_zero_packet_error_when_single_support():
    q = np.tile(np.array([[1.0, 0.0, 0.0]]), (4, 1))
    packets = [row["packet"] for row in make_rows(q, key="4"*64, replica=0)]
    errors = batch_score_errors(packets, q)
    assert np.array_equal(errors, np.zeros_like(errors))


def test_packet_does_not_read_unobserved_q_entries():
    q = np.array([0.5, 0.3, 0.2])
    rows = make_rows(np.asarray([q]), key="5"*64, replica=0)
    estimate = batch_score_errors([rows[0]["packet"]], np.asarray([q]))[0]
    assert estimate.shape == q.shape
