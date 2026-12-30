"""Strategy-selection policies. The last axis is always the arm axis."""
import math
import numpy as np

_Phi = np.vectorize(lambda v: 0.5 * (1.0 + math.erf(v / math.sqrt(2.0))))

class DiscountedTS:
    """Full-information discounted Gaussian Thompson sampling.

    Every arm is shadow-traded, so every arm's reward is observed each period.
    Rewards are net of cost and scaled to roughly unit variance.
    """
    def __init__(self, shape, gamma=0.974, kappa=26.0, draws=200, seed=0):
        self.gamma, self.kappa, self.draws = gamma, kappa, draws
        self.n = np.zeros(shape)
        self.s = np.zeros(shape)
        self.rng = np.random.default_rng(seed)

    def posterior(self):
        prec = self.n + self.kappa          # kappa = weeks of "no edge" prior
        return self.s / prec, 1.0 / np.sqrt(prec)

    def weights(self):
        """P(arm is best), with cash as a riskless arm that always earns 0."""
        mu, sd = self.posterior()
        z = self.rng.standard_normal((self.draws,) + mu.shape)
        theta = mu + sd * z
        best = theta.argmax(-1)
        beats_cash = theta.max(-1) > 0
        k = mu.shape[-1]
        return np.stack([((best == i) & beats_cash).mean(0) for i in range(k)], -1)

    def exact_weights(self, points=2001):
        """Same quantity as weights(), integrated instead of sampled, so there is no
        random noise to cause trades. For one selector (one-dimensional state)."""
        mu, sd = self.posterior()
        x = np.linspace(0.0, max(1e-9, float((mu + 8 * sd).max())), points)
        z = (x[:, None] - mu) / sd
        pdf = np.exp(-0.5 * z * z) / (sd * math.sqrt(2 * math.pi))
        cdf = _Phi(z)
        out = []
        for i in range(len(mu)):
            f = pdf[:, i] * np.delete(cdf, i, axis=1).prod(1)
            out.append(float(((f[1:] + f[:-1]) * np.diff(x)).sum() / 2))
        return np.array(out)

    def update(self, reward):
        self.n = self.gamma * self.n + 1.0
        self.s = self.gamma * self.s + np.clip(reward, -3, 3)

def rebalance(current, target, band=0.20, step=0.5):
    """Trade only when the gap is worth the cost, then close half of it."""
    gap = np.abs(target - current).sum(-1, keepdims=True)
    return np.where(gap > band, current + step * (target - current), current)

class NoiseAwareTS(DiscountedTS):
    """As DiscountedTS, but learns how noisy each arm is instead of assuming all are alike.

    Without this, an arm that rarely trades and slowly loses to fees looks "uncertain"
    when it is in fact reliably poor."""
    def __init__(self, shape, prior_weeks_noise=8.0, prior_noise=0.6, **kw):
        super().__init__(shape, **kw)
        self.a = np.full(shape, prior_weeks_noise)
        self.b = np.full(shape, prior_weeks_noise * prior_noise ** 2)

    def posterior(self):
        mu, sd = super().posterior()
        return mu, sd * np.sqrt(self.b / self.a)

    def update(self, reward):
        r = np.clip(reward, -3, 3)
        self.a = self.gamma * self.a + 1.0
        self.b = self.gamma * self.b + (r - super().posterior()[0]) ** 2
        super().update(reward)


class FixedShare:
    """Simpler rival: shifts money towards recent winners, never holds cash itself."""
    def __init__(self, k, rate=0.10, share=0.02):
        self.w, self.rate, self.share = np.full(k, 1.0 / k), rate, share

    def exact_weights(self):
        return self.w.copy()

    def update(self, reward):
        v = self.w * np.exp(self.rate * np.clip(reward, -3, 3))
        self.w = (1 - self.share) * v / v.sum() + self.share / len(v)
