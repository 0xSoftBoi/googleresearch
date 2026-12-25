"""Tests for the opt-in paired block bootstrap in timesfm3.evaluation."""

import numpy as np
import pytest

from timesfm3.evaluation import compare, paired_bootstrap


def _fixture():
    rng = np.random.default_rng(123)
    a = rng.gamma(2.0, 1.0, 300)
    b = rng.gamma(2.0, 1.1, 300)
    a[5] = np.nan
    c = rng.gamma(2.0, 0.9, 300)
    groups = np.repeat(np.arange(10), 30)
    return a, b, c, groups


def _ar1_losses(n=600, phi=0.8, seed=11):
    """Paired losses whose differential is a strongly autocorrelated AR(1)."""
    rng = np.random.default_rng(seed)
    d = np.zeros(n)
    for i in range(1, n):
        d[i] = phi * d[i - 1] + rng.normal(0, 0.3)
    b = np.full(n, 2.0)
    a = b + d
    return a, b


# (a) The default path is bit-identical to the code before block_length existed.
# Expected values were computed on the original implementation (commit 1608b2a).

def test_default_paired_bootstrap_is_bit_identical_to_before():
    a, b, _, groups = _fixture()
    assert paired_bootstrap(a, b, resamples=500, seed=7) == (
        0.9480648987177063, 0.8455059185947651, 1.0451026302318)
    assert paired_bootstrap(a, b, groups, resamples=500, seed=7) == (
        0.9480648987177063, 0.8316513457821512, 1.0521654172040737)


def test_default_compare_is_bit_identical_to_before():
    a, b, c, groups = _fixture()
    expected_flat = {
        "a": (0.9480648987177063, 0.8454557081921041, 1.0516876618595932,
              0.3243473846793375, 0.3243473846793375),
        "c": (0.8300780693087072, 0.7429864205764485, 0.9167263824773546,
              0.0003596117461583314, 0.0007192234923166628),
    }
    expected_grouped = {
        "a": (0.9480648987177063, 0.8423678784111287, 1.0671627375110395,
              0.3243473846793375, 0.3243473846793375),
        "c": (0.8300780693087072, 0.7449069495788664, 0.9182518595337312,
              0.0003596117461583314, 0.0007192234923166628),
    }
    losses = {"ref": b, "a": a, "c": c}
    for grp, expected in ((None, expected_flat), (groups, expected_grouped)):
        out = compare(losses, "ref", grp, resamples=400, seed=3)
        got = {k: (v.ratio, v.ci_low, v.ci_high, v.p_value, v.p_adjusted)
               for k, v in out.items()}
        assert got == expected


# (b) Under strong serial dependence the block CI is clearly wider.

@pytest.mark.parametrize("seed", [11, 12, 13])
def test_block_ci_is_wider_on_autocorrelated_loss_differences(seed):
    a, b = _ar1_losses(n=2000, seed=seed)
    _, lo_iid, hi_iid = paired_bootstrap(a, b, resamples=1000, seed=0)
    _, lo_blk, hi_blk = paired_bootstrap(a, b, resamples=1000, seed=0,
                                         block_length=25)
    width_iid, width_blk = hi_iid - lo_iid, hi_blk - lo_blk
    # For AR(1) with phi=0.8 the long-run/iid std ratio is sqrt(1.8/0.2) = 3;
    # finite blocks recover most of it (observed ~2.4-2.7x here).
    assert width_blk > 2.0 * width_iid, (width_iid, width_blk)


def test_auto_block_length_also_widens_and_compare_passes_it_through():
    a, b = _ar1_losses(n=2000)
    _, lo_iid, hi_iid = paired_bootstrap(a, b, resamples=1000, seed=0)
    _, lo_auto, hi_auto = paired_bootstrap(a, b, resamples=1000, seed=0,
                                           block_length="auto")
    assert (hi_auto - lo_auto) > 2.0 * (hi_iid - lo_iid)

    out = compare({"ref": b, "m": a}, "ref", resamples=1000, seed=0,
                  block_length="auto")["m"]
    assert (out.ci_low, out.ci_high) == (lo_auto, hi_auto)
    # p-values do not depend on the bootstrap choice.
    plain = compare({"ref": b, "m": a}, "ref", resamples=1000, seed=0)["m"]
    assert out.p_value == plain.p_value


# (c) block_length=1 is the iid procedure.

def test_block_length_one_matches_the_iid_bootstrap():
    a, b, _, _ = _fixture()
    iid = paired_bootstrap(a, b, resamples=500, seed=7)
    one = paired_bootstrap(a, b, resamples=500, seed=7, block_length=1)
    # Blocks of length one draw the same start indices from the same stream,
    # so not just the distribution but every resample coincides.
    assert one == iid

    # And across seeds the interval widths agree in distribution.
    def width(**kw):
        _, lo, hi = paired_bootstrap(a, b, resamples=300, **kw)
        return hi - lo

    w_iid = [width(seed=s) for s in range(20)]
    w_one = [width(seed=s, block_length=1) for s in range(20)]
    assert np.mean(w_one) == pytest.approx(np.mean(w_iid), rel=1e-12)


# (d) Reproducible with a seed.

def test_block_bootstrap_is_reproducible_with_a_seed():
    a, b = _ar1_losses()
    first = paired_bootstrap(a, b, resamples=500, seed=42, block_length=10)
    second = paired_bootstrap(a, b, resamples=500, seed=42, block_length=10)
    other = paired_bootstrap(a, b, resamples=500, seed=43, block_length=10)
    assert first == second
    assert first[0] == other[0]
    assert first[1:] != other[1:]


def test_block_bootstrap_point_estimate_is_unchanged():
    a, b = _ar1_losses()
    ratio, lo, hi = paired_bootstrap(a, b, resamples=500, block_length=15)
    assert ratio == pytest.approx(np.mean(a) / np.mean(b))
    assert lo <= ratio <= hi


# (e) Invalid lengths raise.

@pytest.mark.parametrize("bad", [0, -3, 2.5, 4.0, "five", "AUTO", True, 1000])
def test_invalid_block_lengths_raise(bad):
    a, b = _ar1_losses(n=100)
    with pytest.raises(ValueError):
        paired_bootstrap(a, b, resamples=50, block_length=bad)


def test_numpy_integer_block_length_is_accepted():
    a, b = _ar1_losses(n=100)
    assert paired_bootstrap(a, b, resamples=50, block_length=np.int64(5)) == \
        paired_bootstrap(a, b, resamples=50, block_length=5)


def test_groups_and_block_length_together_raise():
    a, b = _ar1_losses(n=100)
    groups = np.repeat(np.arange(10), 10)
    with pytest.raises(ValueError):
        paired_bootstrap(a, b, groups, resamples=50, block_length=5)
    with pytest.raises(ValueError):
        compare({"ref": b, "m": a}, "ref", groups, resamples=50, block_length=5)
