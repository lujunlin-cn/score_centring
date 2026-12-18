import numpy as np

from c23 import _rng, derive_key, make_row, make_rows
from packet_codec import decode_packet


def test_row_round_trip_and_mass():
    q = np.array([0.4, 0.3, 0.2, 0.1])
    row = make_row(q, key="0"*64, replica=0, position=3)
    support, counts, summed = decode_packet(row["packet"], vocab=4)
    assert support == row["support"]
    assert counts == row["counts"]
    assert summed == row["summed"]
    assert abs(row["mc"].sum() - 1) < 1e-12
    assert abs(row["c23"].sum() - 1) < 1e-12


def test_replicas_are_independent_and_replayable():
    q = np.tile(np.array([[0.6, 0.2, 0.1, 0.1]]), (20, 1))
    first = make_rows(q, key="1"*64, replica=0)
    second = make_rows(q, key="1"*64, replica=1)
    assert [item["packet"] for item in first] != [item["packet"] for item in second]
    replay = make_rows(q, key="1"*64, replica=0)
    assert [item["packet"] for item in first] == [item["packet"] for item in replay]
    assert [item["support"] for item in first] == [item["support"] for item in replay]
    assert [item["summed"] for item in first] == [item["summed"] for item in replay]


def test_constant_support_has_zero_conditional_variance():
    q = np.array([1.0, 0.0, 0.0])
    row = make_row(q, key="2"*64, replica=0, position=0)
    assert row["support"] == (0,)
    assert np.array_equal(row["mc"], row["c23"])


def test_winner_and_conditional_streams_are_domain_separated():
    winner = _rng("3" * 64, 0, 7, "winners").integers(0, 2**63, size=8)
    conditional = _rng("3" * 64, 0, 7, "conditional").integers(0, 2**63, size=8)
    assert not np.array_equal(winner, conditional)


def test_extreme_observed_masses_use_finite_conditional_law():
    row = make_row(np.array([1e-300, 1e-200, 1.0]), key="4" * 64,
                   replica=0, position=0)
    assert np.isfinite(row["c23"]).all()
    assert abs(float(row["c23"].sum()) - 1.0) < 1e-12


def test_group_key_is_semantically_unique_and_replayable():
    first = derive_key(semantic_id="q-1", seed=2026121401,
                       phase="development", group=0)
    second = derive_key(semantic_id="q-2", seed=2026121401,
                        phase="development", group=0)
    assert first != second and len(first) == 64
    assert first == derive_key(semantic_id="q-1", seed=2026121401,
                               phase="development", group=0)
