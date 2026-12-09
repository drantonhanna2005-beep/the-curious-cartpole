"""
Tests for replay_buffer.py   (run:  python test_replay_buffer.py   or   pytest -q)
Needs only numpy.
"""
import numpy as np

from replay_buffer import ReplayBuffer


def make_transition(i, dim=4):
    """Transition whose every field encodes i, so we can check fields stay aligned."""
    s = np.full(dim, i, dtype=np.float32)
    return s, i % 2, float(i), s + 0.5, (i % 5 == 0)


def fill(buf, n):
    for i in range(n):
        buf.push(*make_transition(i))


# ---------------------------- storage ---------------------------------- #
def test_empty_buffer():
    buf = ReplayBuffer(10)
    assert len(buf) == 0 and buf.capacity == 10 and not buf.is_ready(1)


def test_len_grows_then_caps_at_capacity():
    buf = ReplayBuffer(5)
    sizes = []
    for i in range(8):
        buf.push(*make_transition(i))
        sizes.append(len(buf))
    assert sizes == [1, 2, 3, 4, 5, 5, 5, 5]


def test_stores_transition_correctly():
    buf = ReplayBuffer(3)
    buf.push([0.1, 0.2, 0.3, 0.4], 1, 1.0, [0.5, 0.6, 0.7, 0.8], True)
    s, a, r, ns, d = buf.sample(1)
    assert np.allclose(s[0], [0.1, 0.2, 0.3, 0.4]) and np.allclose(ns[0], [0.5, 0.6, 0.7, 0.8])
    assert a[0] == 1 and r[0] == 1.0 and d[0] == 1.0


def test_circular_overwrites_oldest():
    cap = 5
    buf = ReplayBuffer(cap)
    fill(buf, 8)                              # transitions 0..7, 0,1,2 must be overwritten
    s, a, r, ns, d = buf.sample(cap)          # whole buffer
    assert sorted(r.tolist()) == [3.0, 4.0, 5.0, 6.0, 7.0]
    assert buf.position == 8 % cap


def test_position_wraps_and_slots_are_replaced_in_order():
    buf = ReplayBuffer(3)
    fill(buf, 3)
    assert buf.position == 0
    buf.push(*make_transition(100))           # overwrites slot 0 (the oldest, i=0)
    assert buf.position == 1
    _, _, r, _, _ = buf.sample(3)
    assert sorted(r.tolist()) == [1.0, 2.0, 100.0]


def test_capacity_one():
    buf = ReplayBuffer(1)
    fill(buf, 4)
    assert len(buf) == 1
    assert buf.sample(1)[2][0] == 3.0


def test_inputs_are_copied_on_push():
    buf = ReplayBuffer(2)
    state = np.zeros(4, dtype=np.float32)
    buf.push(state, 0, 1.0, state, False)
    state += 99                               # mutate caller's array afterwards
    assert np.all(buf.sample(1)[0] == 0)


# ---------------------------- sampling --------------------------------- #
def test_sample_shapes_and_dtypes():
    buf = ReplayBuffer(100)
    fill(buf, 50)
    s, a, r, ns, d = buf.sample(16)
    assert s.shape == (16, 4) and ns.shape == (16, 4)
    assert a.shape == r.shape == d.shape == (16,)
    assert s.dtype == np.float32 and ns.dtype == np.float32
    assert a.dtype == np.int64                # what torch.LongTensor expects
    assert r.dtype == np.float32 and d.dtype == np.float32


def test_sampled_fields_stay_aligned():
    buf = ReplayBuffer(50)
    fill(buf, 50)
    s, a, r, ns, d = buf.sample(30)
    for k in range(30):
        i = int(r[k])
        assert np.all(s[k] == i) and np.allclose(ns[k], i + 0.5)
        assert a[k] == i % 2 and d[k] == float(i % 5 == 0)


def test_no_duplicates_inside_a_batch():
    buf = ReplayBuffer(100)
    fill(buf, 100)
    for _ in range(50):
        r = buf.sample(64)[2]
        assert len(set(r.tolist())) == 64


def test_sampling_is_random_and_uniform():
    buf = ReplayBuffer(100, seed=0)
    fill(buf, 100)
    a = buf.sample(10)[2]
    b = buf.sample(10)[2]
    assert not np.array_equal(a, b)           # different draws
    counts = np.zeros(100)
    for _ in range(2000):                     # expected count per item = 2000*10/100 = 200
        for v in buf.sample(10)[2]:
            counts[int(v)] += 1
    assert counts.min() > 130 and counts.max() < 280    # no item starved / favoured


def test_sampling_only_returns_stored_transitions_after_wrap():
    buf = ReplayBuffer(10)
    fill(buf, 25)                             # holds 15..24
    for _ in range(20):
        assert all(15 <= v <= 24 for v in buf.sample(5)[2])


def test_seed_reproducibility():
    b1, b2 = ReplayBuffer(50, seed=7), ReplayBuffer(50, seed=7)
    fill(b1, 50); fill(b2, 50)
    assert np.array_equal(b1.sample(20)[2], b2.sample(20)[2])


def test_sampled_arrays_are_copies():
    buf = ReplayBuffer(10)
    fill(buf, 10)
    s, *_ = buf.sample(10)
    s[:] = -1                                 # mutate the batch
    assert np.all(buf.sample(10)[0] >= 0)     # buffer untouched


def test_partially_filled_buffer_samples_only_valid_slots():
    buf = ReplayBuffer(1000)
    fill(buf, 20)
    r = buf.sample(20)[2]
    assert sorted(r.tolist()) == [float(i) for i in range(20)]   # no zero-filled garbage rows


# ---------------------------- errors / helpers ------------------------- #
def test_invalid_arguments():
    for bad in (0, -3, 2.5, None, True):
        try:
            ReplayBuffer(bad)
        except ValueError:
            continue
        raise AssertionError(f"capacity {bad!r} should be rejected")
    buf = ReplayBuffer(10)
    for call in (lambda: buf.sample(1),                              # empty buffer
                 lambda: (fill(buf, 3), buf.sample(4)),              # more than stored
                 lambda: buf.sample(0)):
        try:
            call()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_inconsistent_state_dimension_rejected():
    buf = ReplayBuffer(5)
    buf.push(np.zeros(4), 0, 0.0, np.zeros(4), False)
    for bad in (lambda: buf.push(np.zeros(3), 0, 0.0, np.zeros(3), False),
                lambda: buf.push(np.zeros(4), 0, 0.0, np.zeros(3), False)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def _rejects(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def test_rejects_nan_and_inf():
    buf = ReplayBuffer(5)
    ok = np.zeros(4)
    for bad_state in (np.array([np.nan, 0, 0, 0]), np.array([0, np.inf, 0, 0]), np.array([0, 0, -np.inf, 0])):
        assert _rejects(lambda: buf.push(bad_state, 0, 1.0, ok, False))
        assert _rejects(lambda: buf.push(ok, 0, 1.0, bad_state, False))
    assert _rejects(lambda: buf.push(ok, 0, float("nan"), ok, False))
    assert _rejects(lambda: buf.push(ok, 0, float("inf"), ok, False))
    assert len(buf) == 0 and buf.position == 0           # nothing was stored


def test_action_validation():
    buf = ReplayBuffer(10, num_actions=2)
    ok = np.zeros(4)
    buf.push(ok, 0, 1.0, ok, False)
    buf.push(ok, 1, 1.0, ok, False)
    buf.push(ok, np.int64(1), 1.0, ok, False)            # numpy ints (env.action_space.sample()) are fine
    for bad in (2, -1, 1.7, 1.0, np.array([1]), "1", None, True):
        assert _rejects(lambda: buf.push(ok, bad, 1.0, ok, False)), f"action {bad!r} should be rejected"
    assert len(buf) == 3


def test_action_without_num_actions_only_checks_integer():
    buf = ReplayBuffer(10)                               # no action-space bound given
    buf.push(np.zeros(4), 5, 1.0, np.zeros(4), False)    # any non-negative int is OK
    assert _rejects(lambda: buf.push(np.zeros(4), 1.5, 1.0, np.zeros(4), False))
    assert _rejects(lambda: buf.push(np.zeros(4), -1, 1.0, np.zeros(4), False))
    assert _rejects(lambda: ReplayBuffer(10, num_actions=0))
    assert _rejects(lambda: ReplayBuffer(10, num_actions=2.5))


def test_rejected_push_leaves_buffer_untouched():
    buf = ReplayBuffer(3, num_actions=2)
    fill_ok = lambda i: buf.push(np.full(4, i), 0, float(i), np.full(4, i), False)
    fill_ok(0); fill_ok(1)
    pos, size = buf.position, len(buf)
    assert _rejects(lambda: buf.push([np.nan] * 4, 0, 1.0, np.zeros(4), False))
    assert _rejects(lambda: buf.push(np.zeros(4), 9, 1.0, np.zeros(4), False))
    assert (buf.position, len(buf)) == (pos, size)
    assert sorted(buf.sample(2)[2].tolist()) == [0.0, 1.0]
    # a rejected FIRST push must not lock in a state dimension either
    fresh = ReplayBuffer(3)
    assert _rejects(lambda: fresh.push([np.nan] * 3, 0, 1.0, [0] * 3, False))
    fresh.push(np.zeros(4), 0, 1.0, np.zeros(4), False)  # dimension 4 still accepted
    assert len(fresh) == 1


def test_is_ready_validates_batch_size():
    buf = ReplayBuffer(10)
    fill(buf, 5)
    for bad in (0, -1, 2.5, None, True):
        assert _rejects(lambda: buf.is_ready(bad)), f"batch_size {bad!r} should be rejected"
    assert buf.is_ready(np.int64(5))


def test_is_ready_and_clear():
    buf = ReplayBuffer(10)
    fill(buf, 5)
    assert buf.is_ready(5) and not buf.is_ready(6)
    buf.clear()
    assert len(buf) == 0 and buf.position == 0
    fill(buf, 2)
    assert sorted(buf.sample(2)[2].tolist()) == [0.0, 1.0]


def test_done_is_stored_as_float_flag():
    buf = ReplayBuffer(4)
    buf.push(np.zeros(4), 0, 1.0, np.zeros(4), True)
    buf.push(np.zeros(4), 0, 1.0, np.zeros(4), False)
    d = buf.sample(2)[4]
    assert sorted(d.tolist()) == [0.0, 1.0]


def test_works_with_gymnasium_style_usage():
    """Simulates the exact loop of the project's train_dqn (random 'env')."""
    rng = np.random.default_rng(1)
    buf = ReplayBuffer(1000)
    batch_size = 64
    trained_batches = 0
    for step in range(500):
        state = rng.normal(size=4).astype(np.float32)
        next_state = rng.normal(size=4).astype(np.float32)
        terminated, truncated = bool(rng.random() < 0.05), step == 499
        buf.push(state, int(rng.integers(2)), 1.0, next_state, terminated)  # done = terminated
        if len(buf) >= batch_size:
            s, a, r, ns, d = buf.sample(batch_size)
            assert s.shape == (batch_size, 4) and a.shape == (batch_size,)
            trained_batches += 1
    assert trained_batches == 500 - batch_size + 1


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\nAll {len(tests)} tests passed.")
