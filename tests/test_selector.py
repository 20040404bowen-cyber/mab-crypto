import numpy as np
from cbandit.bandit import DiscountedTS, rebalance
from cbandit.reward import arm_reward
from cbandit.risk import net_target
from cbandit.stats import paired_bootstrap


def _path(rewards):
    p, w, out = DiscountedTS((3,), seed=2), np.zeros(3), []
    for x in rewards:
        w = rebalance(w, p.weights())
        out.append(w)
        p.update(x)
    return np.array(out)


def test_future_rewards_never_change_past_weights():
    r = np.random.default_rng(1).standard_normal((60, 3))
    changed = r.copy()
    changed[40:] = 99
    a, b = _path(r), _path(changed)
    assert np.allclose(a[:41], b[:41])
    assert not np.allclose(a[41:], b[41:])


def test_weights_are_never_negative_or_leveraged():
    w = _path(np.random.default_rng(1).standard_normal((60, 3)))
    assert (w >= 0).all() and (w.sum(1) <= 1 + 1e-9).all()


def test_losing_arms_go_to_cash():
    p = DiscountedTS((3,), seed=2)
    for _ in range(100):
        p.update(np.array([-1., -1., -1.]))
    assert p.weights().sum() < .05


def test_a_planted_winner_is_found():
    p = DiscountedTS((3,), seed=2)
    for _ in range(100):
        p.update(np.array([.5, 0., 0.]))
    assert p.weights()[0] >= .85


def test_reward_direction_and_path():
    assert arm_reward([1, 1, 1]) == 0
    assert arm_reward([1, 1.02]) > 0 > arm_reward([1, .98])
    assert arm_reward([1, .95, 1.02]) < arm_reward([1, 1.01, 1.02])


def test_old_drawdown_is_not_charged_again():
    assert np.isclose(arm_reward([.9, .91], peak=1), (.91 / .9 - 1) / (.2 / np.sqrt(52)))


def test_risk_gate():
    w, cur = np.array([.5, .3]), np.array([.1, .1])
    pos = np.array([[.5, .5], [.5, 0]])
    assert np.allclose(net_target(w, pos, 0, False, cur)[0], [.4, .25])
    assert np.allclose(net_target(w, pos, .2, False, cur)[0], [.2, .1])
    assert np.allclose(net_target(w, pos, 0, True, cur)[0], cur)
    assert net_target(w, pos, .3, False, cur)[0].sum() == 0


def test_bootstrap_separates_real_gain_from_none():
    g = np.random.default_rng(3)
    base = g.normal(.001, .03, 520)
    assert paired_bootstrap(base + .002 + g.normal(0, .003, 520), base)["lower_90"] > 0
    assert abs(paired_bootstrap(base + g.normal(0, .003, 520), base)["diff"]) < .3
