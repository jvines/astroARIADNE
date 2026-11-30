"""Genealogical bootstrap: nested-sampling errors under copy-based replacement.

Vendored from DAEDALUS d9e8af4 (daedalus/genealogy.py), as in MOIRAI. dynesty's rwalk and
slice proposals, like DAEDALUS (and every constrained-MCMC nested sampler),
start each replacement from a copy of a random live point. The live cloud is
therefore a branching population, and all dependence between its points comes from
shared ancestry. A child inherits its parent's mode, model index or
neighbourhood until the MCMC decorrelates it. Between separated modes or
models that decorrelation never happens, and the live shares drift like a
neutral Moran process. Their fluctuations accumulate as
``2 p (1 - p) Delta(ln X) / n`` instead of staying multinomial, so
Skilling's ``sqrt(H / n)`` under-states the error of ``ln Z``. The ratio to
``sqrt(H / n)`` does not shrink with ``n_live`` or with longer chains.

The only independent units of the run are the initial prior draws. Each
founds a *family*: its descendant tree, following every point to the live
point its replacement was copied from (``Results.dead_parent``). The
bootstrap resamples the ``n`` founder families with replacement. The points
of the drawn families, with multiplicities, form a nested-sampling run with
a variable live count (dynamic-NS bookkeeping: a point is live from the
contour it was born on, ``Results.dead_birth``, to its own). Each replica is
re-weighted with the same recursion as the run, and the spread of ``ln Z``
over replicas is the error.

Two limits:

* When the kernel decorrelates every newborn, family membership carries no
  information about position. Replicas then differ only by ordinary
  nested-sampling noise, and the error reduces to Skilling's.
* When modes stop exchanging points, a mode's share in a replica is a sum
  of family sizes. Founder family sizes carry exactly the accumulated
  Moran variance, so the replicas reproduce the drift. No mode labels are
  needed, and slow continuous mixing (families clumped in parameter space)
  is covered in the same way.

This is Higson et al.'s (2018) thread bootstrap with the resampling unit
changed. Threads (a point and the replacements born on its contours) are
independent only when replacements are independent draws. Under copying
the dependence follows the copy genealogy instead, and resampling threads
reproduces only multinomial share noise around the realised, already
drifted, trajectory.
"""

from __future__ import annotations

import numpy as np

__all__ = ["GenealogyBootstrap", "founders", "genealogy_logz_err",
           "record_dynesty_genealogy"]


def founders(birth: np.ndarray, parent: np.ndarray) -> np.ndarray:
    """Dead-order index of each point's founder (its initial-draw ancestor);
    points without a parent (initial draws, gamma-adaptive promotions) found
    their own family."""
    birth = np.asarray(birth, np.int64)
    parent = np.asarray(parent, np.int64)
    f = np.arange(birth.size)
    for i in np.argsort(birth, kind="stable"):
        p = parent[i]
        if p >= 0:
            f[i] = f[p]
    return f


class GenealogyBootstrap:
    """Replicas of a run obtained by resampling founder families.

    Parameters mirror the `Results` fields: dead-point log-likelihoods in
    dead order (final live points last), ``dead_birth``, ``dead_parent``,
    ``n_iter`` and the starting ``log_X0``.
    """

    def __init__(self, log_likelihoods, birth, parent, n_iter: int,
                 log_X0: float = 0.0) -> None:
        ll = np.asarray(log_likelihoods, dtype=float)
        birth = np.asarray(birth, np.int64)
        parent = np.asarray(parent, np.int64)
        if birth.size != ll.size or parent.size != ll.size:
            raise ValueError("genealogy must align with log_likelihoods "
                             "(record it with record_dynesty_genealogy)")
        self.n_pts = ll.size
        self.n_iter = int(n_iter)
        self.log_X0 = float(log_X0)
        self.ll = ll
        fam = founders(birth, parent)
        roots, self.family = np.unique(fam, return_inverse=True)
        self.n_families = roots.size
        # death index of each point (1-based); final live points share the
        # last index and split the remaining volume, as the run does
        self.death = np.arange(1, self.n_pts + 1, dtype=np.int64)
        self.final = self.death > self.n_iter
        self.death[self.final] = self.n_iter + 1
        self.birth = np.minimum(birth, self.n_iter)
        # founder families still represented among the final live points.
        # The estimate rests on these (cf. the Eve-index degeneracy of
        # Lee & Whiteley 2018): it degrades when only a handful survive.
        self.n_surviving_families = int(np.unique(self.family[self.final]).size)

    def weights(self, m: np.ndarray) -> tuple[np.ndarray, float]:
        """Log importance weights (ln L + ln dX, dead order) and ln Z of the
        run with point multiplicities ``m`` (``m = 1`` reproduces the run)."""
        m = np.asarray(m, dtype=float)
        N, n_iter = self.n_pts, self.n_iter
        # live count just before death j: sum of m over b < j <= d
        add = np.bincount(self.birth, weights=m, minlength=n_iter + 2)
        rem = np.bincount(self.death, weights=m, minlength=n_iter + 2)
        live = (np.concatenate([[0.0], np.cumsum(add)[:n_iter]])
                - np.concatenate([[0.0], np.cumsum(rem)[:n_iter]]))
        nj = live[1:n_iter + 1]
        md = m[:n_iter]
        on = md > 0
        s = np.where(on, md / np.maximum(nj, 1e-300), 0.0)
        lx = self.log_X0 - np.cumsum(s)
        lxb = np.concatenate([[self.log_X0], lx[:-1]])
        lw = np.full(N, -np.inf)
        with np.errstate(divide="ignore"):
            lw[:n_iter] = np.where(on, lxb + np.log(-np.expm1(-s)), -np.inf)
            mf = m[n_iter:]
            tot = mf.sum()
            if tot > 0:
                lx_end = lx[-1] if n_iter else self.log_X0
                lw[n_iter:] = lx_end + np.log(mf / tot)
        lw += self.ll
        good = np.isfinite(lw)
        log_Z = float(np.logaddexp.reduce(lw[good])) if good.any() else -np.inf
        return lw, log_Z

    def replicates(self, n: int = 200, rng=None):
        """Yield ``(log_w, log_Z)`` for ``n`` family-resampled replicas."""
        rng = np.random.default_rng(rng)
        for _ in range(int(n)):
            cnt = np.bincount(rng.integers(self.n_families,
                                           size=self.n_families),
                              minlength=self.n_families)
            yield self.weights(cnt[self.family].astype(float))

    def log_Z_err(self, n: int = 200, rng=None) -> float:
        """Standard deviation of ln Z over ``n`` replicas."""
        z = np.fromiter((lz for _, lz in self.replicates(n, rng)), float)
        z = z[np.isfinite(z)]
        return float(np.std(z, ddof=1)) if z.size > 1 else float("inf")

    def label_log_Z(self, labels, n: int = 200, rng=None):
        """ln Z and per-label ln Z_k over ``n`` replicas.

        ``labels`` are integer codes ``0..K-1`` per dead point. Returns
        ``(log_Z (n,), log_Z_k (n, K))``.
        """
        codes = np.asarray(labels, np.int64)
        K = int(codes.max()) + 1 if codes.size else 0
        lz, lzk = [], []
        for lw, z in self.replicates(n, rng):
            fin = np.isfinite(lw)
            mx = float(np.max(lw[fin])) if fin.any() else 0.0
            w = np.where(fin, np.exp(np.where(fin, lw, mx) - mx), 0.0)
            zk = np.bincount(codes, weights=w, minlength=K)
            with np.errstate(divide="ignore"):
                lzk.append(np.log(zk) + mx)
            lz.append(z)
        return np.asarray(lz), np.asarray(lzk).reshape(len(lz), K)

DYNAMIC_FALLBACK_WARNING = (
    "dynamic nested sampling: the genealogical-bootstrap ln Z error is not "
    "available (dynesty builds each batch's sampler internally and renumbers "
    "its iterations, so the copy genealogy cannot be recorded); the quoted "
    "ln Z error is dynesty's Skilling estimate, which under-states the "
    "seed-to-seed scatter when the live points drift between separated "
    "regions. Use the static sampler for an honest error.")
HOOK_FAILED_WARNING = (
    "could not record the copy genealogy ({}); the quoted ln Z error falls "
    "back to dynesty's Skilling estimate, which can under-state the scatter.")


def record_dynesty_genealogy(sampler):
    """Record the copy genealogy of a static ``dynesty`` sampler.

    dynesty's MCMC proposals (``rwalk``, ``slice``, ...) start from a copy
    of a random live point (``propose_live``) but do not save which one.
    Call this on the sampler *before* ``run_nested``. It wraps the proposal,
    and returns a function that maps ``sampler.results`` to the dead-order
    parent index of every sample (-1 for the initial draws). That index is
    the ``parent`` argument of :class:`GenealogyBootstrap`, used together
    with ``results.samples_it`` as ``birth``, ``results.niter`` and
    ``results.logl``. The chain itself is unchanged.

    Works with a proposal pool (``pool=``, ``queue_size > 1``): dynesty
    proposes a whole queue in the main process, evolves it in parallel and
    consumes it first in, first out, so each proposal's parent is queued
    alongside it and taken off when its point is consumed. The parent is
    identified by its sample id and birth iteration, which stay valid in
    ``results`` even after it has died while its child was queued.
    """
    pending = []          # parents of the queued proposals, queue order
    last = {}
    parents = {}
    orig_propose = sampler.propose_live
    orig_fill = sampler._fill_queue
    orig_get = sampler._get_point_value
    orig_new = sampler._new_point

    def propose_live(*args):
        u, ax = orig_propose(*args)
        hit = np.flatnonzero(np.all(sampler.live_u == u, axis=1))
        pending.append((int(hit[0]), int(sampler.live_it[hit[0]]))
                       if hit.size else None)
        return u, ax

    def fill_queue(loglstar):
        del pending[:]    # only refilled once the queue is empty
        return orig_fill(loglstar)

    def get_point_value(loglstar):
        ret = orig_get(loglstar)
        last["key"] = pending.pop(0) if pending else None
        return ret

    def new_point(loglstar):
        out = orig_new(loglstar)
        parents[int(sampler.it)] = last.pop("key", None)   # newborn's live_it
        return out

    sampler.propose_live = propose_live
    sampler._fill_queue = fill_queue
    sampler._get_point_value = get_point_value
    sampler._new_point = new_point

    def parent_of(results) -> np.ndarray:
        sid = np.asarray(results.samples_id)
        sit = np.asarray(results.samples_it)
        pos = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(sid, sit))}
        out = np.full(sid.size, -1, dtype=np.int64)
        for k, b in enumerate(sit):
            key = parents.get(int(b)) if b > 0 else None
            if key is not None:
                out[k] = pos.get(key, -1)
        return out

    return parent_of


GENEALOGY_REPLICAS = 200


def genealogy_logz_err(results, parent_of, seed, fallback,
                       n=GENEALOGY_REPLICAS):
    """ln Z error of one dynesty run from the genealogical bootstrap over
    founder families (``n`` replicas, seeded from ``seed``). Returns
    ``(error, method)``; falls back to ``fallback`` (dynesty's Skilling
    error), method ``'skilling'``, when the genealogy was not recorded or
    the bootstrap fails."""
    if parent_of is None:
        return float(fallback), "skilling"
    try:
        g = GenealogyBootstrap(np.asarray(results.logl),
                               np.asarray(results.samples_it),
                               parent_of(results), int(results.niter))
        rng = np.random.default_rng(
            np.random.SeedSequence([0 if seed is None else int(seed), 7]))
        err = g.log_Z_err(n, rng)
    except Exception:
        return float(fallback), "skilling"
    if not np.isfinite(err) or err <= 0:
        return float(fallback), "skilling"
    return float(err), "genealogy_bootstrap"


def dynesty_finite_fraction(logl, nlive, logvol_init=0.0):
    """ln of the prior fraction with finite ln L that a static dynesty run
    started from, and the variance of that estimate.

    dynesty (>= 2.1) handles a region of -inf likelihood (grid holes)
    correctly in ln Z: initial draws with -inf are kept as a tie at
    ``-1e300`` (or the model's own floor) and the run starts at
    ``logvol_init = -ln(attempts)``, shrinking linearly through the tie.
    The volume of the finite region, f_hat = exp(logvol_init) k / n with
    k = nlive minus the leading tie, is a binomial estimate whose variance
    (1 - f_hat) / k on ln f_hat is in neither dynesty's error nor the
    genealogical bootstrap (which starts every replica at ln X = 0); it
    goes into the ln Z error in quadrature. Returns ``(ln f_hat, var)``;
    ``(0, 0)`` for an all-finite start."""
    logl = np.asarray(logl, float)
    n = int(nlive)
    if logl.size == 0 or n <= 0:
        return 0.0, 0.0
    k_bad = int(np.argmax(logl != logl[0])) if np.any(logl != logl[0]) else logl.size
    if k_bad == 1 and logl[0] > -1e299:       # a lone lowest point, not a tie
        k_bad = 0
    k_bad = min(k_bad, n - 1)
    k = n - k_bad
    f = float(np.exp(logvol_init)) * k / n
    if f >= 1.0:
        return 0.0, 0.0
    return float(np.log(f)), float((1.0 - f) / k)

