// priv_identify - the steps of hybrid identification: the data, the clusters and the automaton
//
// The data: the runs at a uniform sampling time, the jumps (steps far longer than the steps around
// them) and the derivatives by central differences between them. The
// clusters [1]: an affine model dx = [A c B] [x; 1; u] fit to a window around every point (the
// window of least error that holds it), the models clustered by k-means [2], then every
// point reassigned to the cluster model that fits it best, a location left only after a dwell of q
// points (k-plane clustering [3]); C clusters also start from the C - 1 before with their worst
// points split off. More clusters while the error of the simulated runs improves by more than the
// threshold. The automaton: one location per cluster; an exit surface per
// observed switch or jump (the total least squares plane of its crossing points), moved out to
// hold the points of its location and the states it is entered with; its plane is the guard.
//
// Syntax:
//           HybridData d = priv_hybrid_data(T, 10);
//           HybridClusters c = priv_hybrid_clusters(d, alg);
//           HybridAutomaton HA = priv_hybrid_automaton(d, c);
//
// See also: hybrid_automaton/identify.cpp
//
// References:
//    [1] G. Ferrari-Trecate, M. Muselli, D. Liberati, M. Morari. "A clustering technique for the
//        identification of piecewise affine systems", Automatica 39(2), 2003, pp. 205-217.
//    [2] D. Arthur, S. Vassilvitskii. "k-means++: the advantages of careful seeding", SODA 2007,
//        pp. 1027-1035.
//    [3] P. S. Bradley, O. L. Mangasarian. "k-plane clustering", Journal of Global Optimization
//        16(1), 2000, pp. 23-32.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@hybridAutomaton/private/priv_identify_clustering.m
// CORA: hybridDynamics/@hybridAutomaton/private/priv_identify_decisionTree2automaton.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_identify.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "dynamics/hybrid_automaton/private/priv.h"

#include "cora/global/error.h"
#include "global/kmeans.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();


// The Data ----------------------------------------------------------------------------------------

/// The median of the values (0 for none).
double aux_median(std::vector<double> v) {
    if (v.empty()) {
        return 0;
    }
    std::nth_element(v.begin(), v.begin() + long(v.size() / 2), v.end());
    return v[v.size() / 2];
}

/// The stretches between jumps of every run: (run, first point, one past the last point).
std::vector<std::tuple<int64_t, int64_t, int64_t>> aux_stretches(const HybridData &d) {
    std::vector<std::tuple<int64_t, int64_t, int64_t>> out;
    for (int64_t r = 0; r < d.R; ++r) {
        int64_t start = 0;
        const int64_t L = d.length[std::size_t(r)];
        for (int64_t k = 0; k + 1 < L; ++k) {
            if (d.jump[std::size_t(r * (d.K - 1) + k)]) {
                out.emplace_back(r, start, k + 1);
                start = k + 1;
            }
        }
        if (L > start) {
            out.emplace_back(r, start, L);
        }
    }
    return out;
}

/// The regressors [x; 1; u] (R, K, q) of every point.
Tensor aux_regressors(const HybridData &d) {
    std::vector<Tensor> parts{d.x, d.x.ones_like(Shape{d.R, d.K, 1})};
    if (d.m > 0) {
        parts.push_back(d.u);
    }
    return Tensor::concat(parts, 2);
}


// The Local Models --------------------------------------------------------------------------------

/// The least-squares models (N, n, q) of the derivatives D (N, W, n) over the regressors
/// Z (N, W, q), with a ridge of 1e-10 of the scale, and their mean squared residuals (N).
std::pair<Tensor, Tensor> aux_fit(const Tensor &Z, const Tensor &D) {
    const int64_t q = Z.shape()[2];
    const Tensor ZT = Z.matrix_transpose();
    const Tensor G = ZT.matmul(Z);
    const double scale = numerics::kRidgeScale * std::max(1.0, G.abs().max().item());
    const Tensor theta = (G + G.eye_like(q) * scale).solve(ZT.matmul(D)); // (N, q, n)
    const Tensor residual = (Z.matmul(theta) - D).square().sum(2).mean(1);
    return {theta.matrix_transpose(), residual};
}

/// The local model of every point (P, n q) and the points that have one (indices into R K): of
/// the window of W points of the least error among those that hold the point (CORA).
std::pair<Tensor, std::vector<int64_t>> aux_local_models(const HybridData &d, const Tensor &Z,
                                                         int64_t W) {
    const int64_t q = Z.shape()[2];
    std::vector<int64_t> starts; // the first point (r K + k) of every window
    for (const auto &[r, s0, s1] : aux_stretches(d)) {
        for (int64_t k = s0; k + W <= s1; ++k) {
            starts.push_back(r * d.K + k);
        }
    }
    std::vector<int64_t> points;
    if (starts.empty()) {
        return {Tensor(), points};
    }
    // the windows as one batch: their regressors and derivatives
    std::vector<int64_t> idx;
    for (const int64_t s : starts) {
        for (int64_t j = 0; j < W; ++j) {
            idx.push_back(s + j);
        }
    }
    const int64_t N = int64_t(starts.size());
    const Tensor Zw = Z.reshape(Shape{d.R * d.K, q}).take(idx, 0).reshape(Shape{N, W, q});
    const Tensor Dw = d.dx.reshape(Shape{d.R * d.K, d.n}).take(idx, 0).reshape(Shape{N, W, d.n});
    const auto [theta, residual] = aux_fit(Zw, Dw);
    const std::vector<double> err = residual.data();
    // every point takes the window of the least error that holds it
    std::map<int64_t, std::pair<double, int64_t>> best;
    for (int64_t w = 0; w < N; ++w) {
        for (int64_t j = 0; j < W; ++j) {
            const int64_t pt = starts[std::size_t(w)] + j;
            const auto it = best.find(pt);
            if (it == best.end() || err[std::size_t(w)] < it->second.first) {
                best[pt] = {err[std::size_t(w)], w};
            }
        }
    }
    std::vector<int64_t> chosen;
    for (const auto &[pt, ew] : best) {
        points.push_back(pt);
        chosen.push_back(ew.second);
    }
    return {theta.reshape(Shape{N, d.n * q}).take(chosen, 0), points};
}

/// The features standardized column by column (constant columns zero).
Tensor aux_standardized(const Tensor &F) {
    const Tensor mean = F.mean(0, true);
    const Tensor sd = (F - mean).square().mean(0, true).sqrt();
    const double floor = numerics::kConstantFeature * std::max(1.0, F.abs().max().item());
    const Tensor safe = Tensor::where(sd.less(sd.full_like(sd.shape(), floor)), sd.ones_like(), sd);
    const Tensor keep = sd.greater_equal(sd.full_like(sd.shape(), floor));
    return (F - mean).divide(safe).multiply(keep);
}


// The Clusters ------------------------------------------------------------------------------------

/// The labels with every stretch of fewer than `dwell` equal labels inside a run given the label
/// before it (after it at the start of a run): a location is left only after a dwell time.
void aux_smooth(const HybridData &d, std::vector<int64_t> &labels, int64_t dwell) {
    for (int64_t r = 0; r < d.R; ++r) {
        const int64_t L = d.length[std::size_t(r)];
        int64_t *lab = labels.data() + r * d.K;
        for (bool again = true; again;) {
            again = false;
            for (int64_t k = 0; k < L;) {
                if (lab[k] < 0) {
                    ++k;
                    continue;
                }
                int64_t e = k;
                while (e < L && lab[e] == lab[k]) {
                    ++e;
                }
                const bool whole = k == 0 && e == L;
                if (e - k < dwell && !whole) {
                    // the label before (skipping unlabeled points), else the one after
                    int64_t before = -1;
                    for (int64_t j = k - 1; j >= 0 && before < 0; --j) {
                        before = lab[j];
                    }
                    const int64_t to = before >= 0 ? before : (e < L ? lab[e] : -1);
                    if (to >= 0 && to != lab[k]) {
                        for (int64_t j = k; j < e; ++j) {
                            lab[j] = to;
                        }
                        again = true;
                    }
                }
                k = e;
            }
        }
    }
}

/// The labels (R K) refined: the models of the clusters fit to their points, every point with a
/// derivative reassigned to the model that fits it best, until the labels settle.
Tensor aux_refine(const HybridData &d, const Tensor &Z, std::vector<int64_t> &labels, int64_t C) {
    const int64_t q = Z.shape()[2], P = d.R * d.K;
    const Tensor Zf = Z.reshape(Shape{P, q}), Df = d.dx.reshape(Shape{P, d.n});
    const std::vector<double> nan = Df.isnan().any(1).data();
    std::vector<int64_t> valid;
    for (int64_t i = 0; i < P; ++i) {
        if (nan[std::size_t(i)] == 0) {
            valid.push_back(i);
        }
    }
    const Tensor Zv = Zf.take(valid, 0), Dv = Df.take(valid, 0);
    Tensor models = Z.zeros_like(Shape{C, d.n, q});
    for (int it = 0; it < 20; ++it) {
        // the model of every cluster: a least-squares fit to its points (kept if too few)
        std::vector<Tensor> fits;
        for (int64_t c = 0; c < C; ++c) {
            std::vector<int64_t> mine;
            for (std::size_t i = 0; i < valid.size(); ++i) {
                if (labels[std::size_t(valid[i])] == c) {
                    mine.push_back(int64_t(i));
                }
            }
            if (int64_t(mine.size()) < q) {
                fits.push_back(models.slice(0, c, c + 1).squeeze(0));
                continue;
            }
            const int64_t N = int64_t(mine.size());
            fits.push_back(aux_fit(Zv.take(mine, 0).reshape(Shape{1, N, q}),
                                   Dv.take(mine, 0).reshape(Shape{1, N, d.n}))
                               .first.squeeze(0));
        }
        models = Tensor::stack(fits, 0);
        // the residual of every point under every model, and the best
        const Tensor pred =
            models.expand_dims(0).matmul(Zv.reshape(Shape{Zv.shape()[0], 1, q, 1})).squeeze(-1);
        const std::vector<double> best =
            (pred - Dv.expand_dims(1)).square().sum(2).argmin(1).data();
        std::vector<int64_t> next = labels;
        for (std::size_t i = 0; i < valid.size(); ++i) {
            next[std::size_t(valid[i])] = int64_t(best[i]);
        }
        aux_smooth(d, next, q);
        const bool changed = next != labels;
        labels = std::move(next);
        if (!changed) {
            break;
        }
    }
    return models;
}

/// The labels of the clusters c (C of them) with the points they fit worst (the largest residuals,
/// one in C + 1 of the points) as the new cluster C.
std::vector<int64_t> aux_split(const HybridData &d, const Tensor &Z, const HybridClusters &c,
                               int64_t C) {
    const int64_t q = Z.shape()[2], P = d.R * d.K;
    const Tensor Zf = Z.reshape(Shape{P, q, 1}), Df = d.dx.reshape(Shape{P, d.n});
    std::vector<int64_t> labels = c.labels, valid;
    for (int64_t i = 0; i < P; ++i) {
        if (labels[std::size_t(i)] >= 0) {
            valid.push_back(i);
        }
    }
    if (valid.empty()) {
        return labels;
    }
    // the residual of every point under its own model; the largest one in C + 1 split off
    std::vector<int64_t> own;
    own.reserve(valid.size());
    for (const int64_t i : valid) {
        own.push_back(labels[std::size_t(i)]);
    }
    const Tensor pred = c.models.take(own, 0).matmul(Zf.take(valid, 0)).squeeze(-1);
    const std::vector<double> res = (pred - Df.take(valid, 0)).square().sum(1).data();
    std::vector<double> sorted = res;
    const std::size_t cut = sorted.size() - sorted.size() / std::size_t(C + 1);
    std::nth_element(sorted.begin(), sorted.begin() + long(std::min(cut, sorted.size() - 1)),
                     sorted.end());
    const double threshold = sorted[std::min(cut, sorted.size() - 1)];
    for (std::size_t i = 0; i < valid.size(); ++i) {
        if (res[i] >= threshold && res[i] > 0) {
            labels[std::size_t(valid[i])] = C;
        }
    }
    return labels;
}

/// The labels where a point has none (no derivative): those of the nearest labeled point of its
/// run.
std::vector<int64_t> aux_filled(const HybridData &d, const std::vector<int64_t> &labels) {
    std::vector<int64_t> out = labels;
    for (int64_t r = 0; r < d.R; ++r) {
        for (int64_t k = 0; k < d.length[std::size_t(r)]; ++k) {
            if (out[std::size_t(r * d.K + k)] >= 0) {
                continue;
            }
            for (int64_t off = 1; off < d.K; ++off) {
                const int64_t a = k - off, b = k + off;
                if (a >= 0 && labels[std::size_t(r * d.K + a)] >= 0) {
                    out[std::size_t(r * d.K + k)] = labels[std::size_t(r * d.K + a)];
                    break;
                }
                if (b < d.length[std::size_t(r)] && labels[std::size_t(r * d.K + b)] >= 0) {
                    out[std::size_t(r * d.K + k)] = labels[std::size_t(r * d.K + b)];
                    break;
                }
            }
        }
    }
    return out;
}

/// The mean distance of the runs simulated with the model of every point's label (one RK4 step per
/// sample, all runs at once) to the data; at a jump the run restarts from the data (CORA).
double aux_error(const HybridData &d, const Tensor &models, const std::vector<int64_t> &labels) {
    const int64_t q = d.n + 1 + d.m;
    const std::vector<int64_t> filled = aux_filled(d, labels);
    Tensor x = d.x.slice(1, 0, 1).squeeze(1); // (R, n)
    double total = 0;
    int64_t count = 0;
    for (int64_t k = 0; k + 1 < d.K; ++k) {
        // the model of every run at step k, then one RK4 step
        std::vector<int64_t> lab(static_cast<std::size_t>(d.R));
        for (int64_t r = 0; r < d.R; ++r) {
            lab[std::size_t(r)] = std::max<int64_t>(0, filled[std::size_t(r * d.K + k)]);
        }
        const Tensor Th = models.take(lab, 0); // (R, n, q)
        const Tensor uk = d.m > 0 ? d.u.slice(1, k, k + 1).squeeze(1) : Tensor();
        const auto f = [&](const Tensor &z) {
            std::vector<Tensor> parts{z, z.ones_like(Shape{d.R, 1})};
            if (d.m > 0) {
                parts.push_back(uk);
            }
            return Th.matmul(Tensor::concat(parts, 1).reshape(Shape{d.R, q, 1})).squeeze(-1);
        };
        const double h = d.time_step;
        const Tensor k1 = f(x), k2 = f(x + k1 * (h / 2)), k3 = f(x + k2 * (h / 2));
        const Tensor k4 = f(x + k3 * h);
        x = x + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (h / 6);
        // the runs that jump restart from the data; the distance of the others
        const Tensor next = d.x.slice(1, k + 1, k + 2).squeeze(1);
        std::vector<double> restart(std::size_t(d.R), 0.0);
        for (int64_t r = 0; r < d.R; ++r) {
            restart[std::size_t(r)] =
                k + 1 >= d.length[std::size_t(r)] || d.jump[std::size_t(r * (d.K - 1) + k)];
        }
        const Tensor flag = Tensor::like(x, restart, {d.R, 1});
        x = Tensor::where(flag, Tensor::where(next.isnan(), x.zeros_like(), next), x);
        const std::vector<double> dist = (x - next).square().sum(1).sqrt().data();
        for (int64_t r = 0; r < d.R; ++r) {
            if (k + 1 < d.length[std::size_t(r)]) {
                total += dist[std::size_t(r)];
                ++count;
            }
        }
    }
    return count > 0 ? total / double(count) : 0.0;
}


// The Surfaces ------------------------------------------------------------------------------------

/// One observed switch or jump between two locations: its crossing points, the states before and
/// after.
struct Crossing {
    std::vector<std::vector<double>> before, after;
};

/// The rows of the points (N, n) as a tensor like `like`.
Tensor aux_rows(const Tensor &like, const std::vector<std::vector<double>> &pts, int64_t n) {
    std::vector<double> flat;
    for (const std::vector<double> &p : pts) {
        flat.insert(flat.end(), p.begin(), p.end());
    }
    return Tensor::like(like, flat, {int64_t(pts.size()), n});
}

/// The exit surface w' x <= d of a crossing: the total least squares plane of its points (fewer
/// than n: through their mean, normal to inside -> outside), oriented so most inside points hold
/// it.
std::pair<std::vector<double>, double> aux_surface(const Tensor &like,
                                                   const std::vector<std::vector<double>> &on,
                                                   const Tensor &inside, const Tensor &outside,
                                                   int64_t n) {
    const Tensor P = aux_rows(like, on, n);
    const Tensor mean = P.mean(0);
    Tensor w;
    if (int64_t(on.size()) >= n) {
        const auto usv = (P - mean).svd();
        w = usv[2].slice(0, n - 1, n).reshape(Shape{n}); // the last right singular vector
    } else {
        w = outside.mean(0) - inside.mean(0);
    }
    const double norm = std::sqrt(w.square().sum().item());
    w = w / std::max(norm, numerics::kTiny);
    double d = w.multiply(mean).sum().item();
    // the side of the inside points
    const std::vector<double> side = inside.matmul(w.reshape(Shape{n, 1})).squeeze(-1).data();
    int64_t below = 0;
    for (const double s : side) {
        below += s <= d ? 1 : 0;
    }
    std::vector<double> wv = w.data();
    if (2 * below < int64_t(side.size())) {
        for (double &x : wv) {
            x = -x;
        }
        d = -d;
    }
    return {wv, d};
}

/// The reset x+ = R x + r fit to the states before and after the jumps (minimum norm).
LinearReset aux_reset(const Tensor &like, const Crossing &c, int64_t n) {
    std::vector<std::vector<double>> before = c.before;
    for (std::vector<double> &b : before) {
        b.push_back(1.0);
    }
    const Tensor X1 = aux_rows(like, before, n + 1), X2 = aux_rows(like, c.after, n);
    const Tensor M = X1.pinv().matmul(X2).matrix_transpose(); // (n, n + 1)
    return LinearReset(M.slice(1, 0, n), std::nullopt, M.slice(1, n, n + 1).reshape(Shape{n}));
}


// The Steps of the Data ---------------------------------------------------------------------------

/// The host values of the states of the runs: x(r, k, j) is state j of point k of run r.
class Samples {
  public:
    explicit Samples(const HybridData &d) : x_(d.x.data()), K_(d.K), n_(d.n) {}

    double operator()(int64_t r, int64_t k, int64_t j) const {
        return x_[std::size_t((r * K_ + k) * n_ + j)];
    }

  private:
    std::vector<double> x_;
    int64_t K_, n_;
};

/// The runs of the trajectories: states x (R, K, n), inputs u (R, K, m) with the last repeated
/// where there is one fewer, the sampling time and the number of valid points of every run.
HybridData aux_runs(const Trajectory &T) {
    HybridData d;
    const int64_t M = T.num_trajectories(), S = T.num_samples();
    d.K = T.num_steps();
    d.n = T.x()->shape()[3];
    d.R = M * S;
    d.time_step = T.time_step();
    d.x = T.x()->reshape(Shape{d.R, d.K, d.n});
    // the inputs of every run and point: the last repeated where there is one fewer
    if (T.u()) {
        d.m = T.u()->shape()[2];
        Tensor u = T.u()->slice(1, 0, std::min(d.K, T.u()->shape()[1]));
        if (u.shape()[1] < d.K) {
            u = Tensor::concat({u, u.slice(1, u.shape()[1] - 1, u.shape()[1])}, 1);
        }
        d.u = u.expand_dims(1).broadcast_to(Shape{M, S, d.K, d.m}).reshape(Shape{d.R, d.K, d.m});
    }
    // the valid points of every run: those before the first NaN
    const Samples at(d);
    for (int64_t r = 0; r < d.R; ++r) {
        int64_t L = 0;
        while (L < d.K && !std::isnan(at(r, L, 0))) {
            ++L;
        }
        d.length.push_back(L);
    }
    return d;
}

/// The spread of every state over the valid points of all runs (1 where it is constant).
std::vector<double> aux_spread(const HybridData &d) {
    const Samples at(d);
    std::vector<double> sum(std::size_t(d.n), 0.0), sq(std::size_t(d.n), 0.0);
    int64_t count = 0;
    for (int64_t r = 0; r < d.R; ++r) {
        for (int64_t k = 0; k < d.length[std::size_t(r)]; ++k, ++count) {
            for (int64_t j = 0; j < d.n; ++j) {
                sum[std::size_t(j)] += at(r, k, j);
                sq[std::size_t(j)] += at(r, k, j) * at(r, k, j);
            }
        }
    }
    std::vector<double> sd(std::size_t(d.n), 1.0);
    for (int64_t j = 0; j < d.n && count > 0; ++j) {
        const double mu = sum[std::size_t(j)] / double(count);
        const double v = sq[std::size_t(j)] / double(count) - mu * mu;
        sd[std::size_t(j)] = v > numerics::kZeroVariance ? std::sqrt(v) : 1.0;
    }
    return sd;
}

/// The length of every step (R, K - 1) in units of the spread of each state.
std::vector<double> aux_step_lengths(const HybridData &d, const std::vector<double> &sd) {
    const Samples at(d);
    std::vector<double> steps(std::size_t(d.R * std::max<int64_t>(d.K - 1, 0)), 0.0);
    for (int64_t r = 0; r < d.R; ++r) {
        for (int64_t k = 0; k + 1 < d.length[std::size_t(r)]; ++k) {
            double s = 0;
            for (int64_t j = 0; j < d.n; ++j) {
                const double e = (at(r, k + 1, j) - at(r, k, j)) / sd[std::size_t(j)];
                s += e * e;
            }
            steps[std::size_t(r * (d.K - 1) + k)] = std::sqrt(s);
        }
    }
    return steps;
}

/// The jumps (R, K - 1): a step longer than jump_factor times the median of the four steps around
/// it (at least 1e-3 of the median of all nonzero steps).
std::vector<char> aux_jump_flags(const HybridData &d, const std::vector<double> &steps,
                                 double jump_factor) {
    std::vector<double> all;
    for (const double s : steps) {
        if (s > 0) {
            all.push_back(s);
        }
    }
    const double median = aux_median(all);
    std::vector<char> jump(steps.size(), 0);
    for (int64_t r = 0; r < d.R; ++r) {
        const int64_t last = d.length[std::size_t(r)] - 1; // the steps of the run: 0 .. last - 1
        for (int64_t k = 0; k < last; ++k) {
            std::vector<double> around;
            for (int64_t o = k - 2; o <= k + 2; ++o) {
                if (o != k && o >= 0 && o < last) {
                    around.push_back(steps[std::size_t(r * (d.K - 1) + o)]);
                }
            }
            const double local = std::max(aux_median(around), 1e-3 * median);
            jump[std::size_t(r * (d.K - 1) + k)] =
                median > 0 && steps[std::size_t(r * (d.K - 1) + k)] > jump_factor * local;
        }
    }
    return jump;
}

/// The derivatives dx (R, K, n) inside the stretches between jumps (NaN elsewhere): second order,
/// central inside, one-sided of three points at the ends; two points: first order.
Tensor aux_derivatives(const HybridData &d) {
    const Samples at(d);
    std::vector<double> dx(std::size_t(d.R * d.K * d.n), std::nan(""));
    for (const auto &[r, s0, s1] : aux_stretches(d)) {
        if (s1 - s0 < 2) {
            continue;
        }
        const double h = d.time_step;
        for (int64_t k = s0; k < s1; ++k) {
            for (int64_t j = 0; j < d.n; ++j) {
                double v;
                if (s1 - s0 == 2) {
                    v = (at(r, s0 + 1, j) - at(r, s0, j)) / h;
                } else if (k == s0) {
                    v = (-3 * at(r, k, j) + 4 * at(r, k + 1, j) - at(r, k + 2, j)) / (2 * h);
                } else if (k == s1 - 1) {
                    v = (3 * at(r, k, j) - 4 * at(r, k - 1, j) + at(r, k - 2, j)) / (2 * h);
                } else {
                    v = (at(r, k + 1, j) - at(r, k - 1, j)) / (2 * h);
                }
                dx[std::size_t((r * d.K + k) * d.n + j)] = v;
            }
        }
    }
    return Tensor::like(d.x, dx, {d.R, d.K, d.n});
}


// The Steps of the Clusters -----------------------------------------------------------------------

/// The window of points of a local model: the given one, or 2 q + 1 for the regressors of length q.
int64_t aux_window(const alg::HybridIdentify &alg, const Tensor &Z) {
    return alg.window > 0 ? alg.window : 2 * Z.shape()[2] + 1;
}

/// The clusters of the labels, with the models fit to them and their error: the labels refined by
/// the models of C clusters.
HybridClusters aux_refined(const HybridData &d, const Tensor &Z, std::vector<int64_t> labels,
                           int64_t C) {
    HybridClusters c;
    c.models = aux_refine(d, Z, labels, C);
    c.labels = std::move(labels);
    c.error = aux_error(d, c.models, c.labels);
    return c;
}

/// The labels of every point (R K) from k-means of the local models F of the points that have
/// one; -1 for the others.
std::vector<int64_t> aux_kmeans_labels(const HybridData &d, const Tensor &F,
                                       const std::vector<int64_t> &points, int64_t C,
                                       const alg::HybridIdentify &alg) {
    const KMeans km = kmeans(F, C, {.replicates = alg.replicates, .seed = uint64_t(alg.seed)});
    std::vector<int64_t> labels(std::size_t(d.R * d.K), -1);
    for (std::size_t i = 0; i < points.size(); ++i) {
        labels[std::size_t(points[i])] = km.labels[i];
    }
    return labels;
}

/// Whether the search ends: the error was zero, or it improved by at most the threshold
/// (relative to the mean of the two errors).
bool aux_converged(double previous, double error, double threshold) {
    const double gain = (previous - error) / std::max(0.5 * (previous + error), numerics::kTiny);
    return previous <= numerics::kZeroError || gain <= threshold;
}


// The Steps of the Automaton ----------------------------------------------------------------------

/// The observed switches and jumps, (from, to, jump) with their crossing points, and the points
/// of every cluster.
struct Crossings {
    std::map<std::tuple<int64_t, int64_t, bool>, Crossing> crossings;
    std::vector<std::vector<std::vector<double>>> members;
};

/// The crossings and the members of the C clusters from the labels of the points.
Crossings aux_crossings(const HybridData &d, const std::vector<int64_t> &labels, int64_t C) {
    const std::vector<double> x = d.x.data();
    const auto point = [&](int64_t r, int64_t k) {
        return std::vector<double>(x.begin() + long((r * d.K + k) * d.n),
                                   x.begin() + long((r * d.K + k + 1) * d.n));
    };
    Crossings out;
    out.members.resize(static_cast<std::size_t>(C));
    // every valid point belongs to its cluster; a change of cluster or a jump is a crossing
    for (int64_t r = 0; r < d.R; ++r) {
        for (int64_t k = 0; k < d.length[std::size_t(r)]; ++k) {
            const int64_t li = labels[std::size_t(r * d.K + k)];
            if (li < 0) {
                continue;
            }
            out.members[std::size_t(li)].push_back(point(r, k));
            if (k + 1 >= d.length[std::size_t(r)]) {
                continue;
            }
            // the next point decides whether the run crosses to another cluster
            const int64_t lj = labels[std::size_t(r * d.K + k + 1)];
            const bool jump = d.jump[std::size_t(r * (d.K - 1) + k)];
            if (lj < 0 || (lj == li && !jump)) {
                continue;
            }
            Crossing &cr = out.crossings[{li, lj, jump}];
            cr.before.push_back(point(r, k));
            cr.after.push_back(point(r, k + 1));
        }
    }
    return out;
}

/// The exit of a location: its surface w' x <= d to the location `to`, with the reset of a jump.
struct Exit {
    int64_t from, to;
    std::vector<double> w;
    double d;
    std::optional<LinearReset> reset;
};

/// The exit surface of every crossing: through the midpoints of a switch, the points before a jump.
std::vector<Exit> aux_exits(const HybridData &d, const Crossings &cs) {
    const int64_t n = d.n;
    std::vector<Exit> exits;
    for (const auto &[key, cr] : cs.crossings) {
        const auto [from, to, jump] = key;
        std::vector<std::vector<double>> on = cr.before;
        if (!jump) {
            for (std::size_t i = 0; i < on.size(); ++i) {
                for (int64_t j = 0; j < n; ++j) {
                    on[i][std::size_t(j)] =
                        0.5 * (on[i][std::size_t(j)] + cr.after[i][std::size_t(j)]);
                }
            }
        }
        // the plane of the points, oriented by those of the location and beyond it
        const Tensor inside = aux_rows(d.x, cs.members[std::size_t(from)], n);
        const Tensor outside = aux_rows(d.x, jump ? cr.after : cs.members[std::size_t(to)], n);
        auto [w, dd] = aux_surface(d.x, on, inside, outside, n);
        exits.push_back({from, to, w, dd,
                         jump ? std::optional<LinearReset>(aux_reset(d.x, cr, n)) : std::nullopt});
    }
    return exits;
}

/// Moves every exit out to hold the points of its location and the states it is entered with.
void aux_move_out(std::vector<Exit> &exits, const Crossings &cs, int64_t n) {
    std::vector<std::vector<std::vector<double>>> held = cs.members;
    for (const auto &[key, cr] : cs.crossings) {
        held[std::size_t(std::get<1>(key))].insert(held[std::size_t(std::get<1>(key))].end(),
                                                   cr.after.begin(), cr.after.end());
    }
    for (Exit &e : exits) {
        double most = -kInfinity;
        for (const std::vector<double> &pt : held[std::size_t(e.from)]) {
            double v = 0;
            for (int64_t j = 0; j < n; ++j) {
                v += e.w[std::size_t(j)] * pt[std::size_t(j)];
            }
            most = std::max(most, v);
        }
        e.d = std::max(e.d, most);
    }
}

/// The locations of the clusters: the invariant bounded by the exits, the guards on them, the
/// flow x' = A x + B u + c of the cluster model.
std::vector<Location> aux_locations(const HybridData &d, const HybridClusters &c,
                                    const std::vector<Exit> &exits) {
    const int64_t n = d.n, C = c.models.shape()[0];
    std::vector<Location> locations;
    for (int64_t l = 0; l < C; ++l) {
        std::vector<double> A, b;
        std::vector<std::size_t> mine;
        for (std::size_t e = 0; e < exits.size(); ++e) {
            if (exits[e].from == l) {
                mine.push_back(e);
                A.insert(A.end(), exits[e].w.begin(), exits[e].w.end());
                b.push_back(exits[e].d);
            }
        }
        const int64_t rows = int64_t(mine.size());
        const Polytope invariant(Tensor::like(d.x, A, {rows, n}), Tensor::like(d.x, b, {rows}));
        std::vector<Transition> transitions;
        for (const std::size_t at : mine) {
            // the guard: the surface, where the transition of the crossing observed there fires
            const Exit &e = exits[at];
            const Polytope guard(Tensor::like(d.x, std::vector<double>{}, {0, n}),
                                 Tensor::like(d.x, std::vector<double>{}, {0}),
                                 Tensor::like(d.x, e.w, {1, n}), Tensor::like(d.x, {e.d}, {1}));
            transitions.emplace_back(guard, e.reset ? *e.reset : LinearReset(d.x.eye_like(n)),
                                     e.to);
        }
        // the flow x' = A x + B u + c of the cluster model
        const Tensor theta = c.models.slice(0, l, l + 1).squeeze(0);
        const Tensor Al = theta.slice(1, 0, n), cl = theta.slice(1, n, n + 1).reshape(Shape{n});
        const LinearSys flow = d.m > 0 ? LinearSys(Al, theta.slice(1, n + 1, n + 1 + d.m))
                                       : LinearSys(Al, Al.zeros_like(Shape{n, 1}));
        locations.emplace_back("location " + std::to_string(l + 1), invariant, transitions, flow,
                               cl);
    }
    return locations;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The Data ----------------------------------------------------------------------------------------

/// The data of the trajectories: the runs of every sample, the jumps of steps longer than
/// jump_factor times the median step (in units of the spread of each state), and the derivatives
/// between the jumps.
HybridData priv_hybrid_data(const Trajectory &trajectories, double jump_factor) {
    // 1. the trajectories at a uniform sampling time
    const Trajectory T =
        trajectories.constant_time_step() ? trajectories : trajectories.uniform_time_step();
    // 2. refused without states
    if (!T.x()) {
        CORA_FAIL(Error::wrong_value, "the trajectories need the states");
    }
    // 3. the runs: states, inputs, sampling time and valid points
    HybridData d = aux_runs(T);
    // 4. the spread of every state
    const std::vector<double> sd = aux_spread(d);
    // 5. the length of every step, in units of that spread
    const std::vector<double> steps = aux_step_lengths(d, sd);
    // 6. the jumps: steps longer than jump_factor times the median of those around them
    d.jump = aux_jump_flags(d, steps, jump_factor);
    // 7. the derivatives inside the stretches between jumps
    d.dx = aux_derivatives(d);
    // 8. the data
    return d;
}


// The Clusters ------------------------------------------------------------------------------------

/// The clustering of the points by their local affine models (k-means, then k-plane), the number
/// of clusters the least one whose error the next does not improve by more than `threshold`.
// NOLINT(length): the search over the number of clusters, one statement per step
HybridClusters priv_hybrid_clusters(const HybridData &d, const alg::HybridIdentify &alg) {
    // 1. the regressors [x; 1; u] of every point
    const Tensor Z = aux_regressors(d);
    // 2. the window of points of a local model
    const int64_t W = aux_window(alg, Z);
    // 3. the local affine models and the points that have one
    const auto [local, points] = aux_local_models(d, Z, W);
    // 4. refused where no stretch between jumps holds a window
    if (points.empty()) {
        CORA_FAIL(Error::wrong_value,
                  "no stretch between jumps holds a window of " + std::to_string(W) + " points");
    }
    // 5. the models standardized, to cluster them
    const Tensor F = aux_standardized(local);
    // 6. the best clusters so far, and their error
    HybridClusters best;
    double previous = 0;
    // 7. more clusters until the error improves by less than the threshold
    for (int64_t C = 1; C <= std::min<int64_t>(alg.max_locations, int64_t(points.size())); ++C) {
        // 7.a the clusters of k-means on the local models, refined
        HybridClusters c = aux_refined(d, Z, aux_kmeans_labels(d, F, points, C, alg), C);
        // 7.b from the second count on, the better of them and the clusters before split
        if (C > 1) {
            HybridClusters split = aux_refined(d, Z, aux_split(d, Z, best, C - 1), C);
            if (split.error < c.error) {
                c = std::move(split);
            }
        }
        // 7.c the search ends where the error no longer improves enough
        if (C > 1 && aux_converged(previous, c.error, alg.threshold)) {
            break;
        }
        // 7.d these clusters are the best so far
        previous = c.error;
        best = std::move(c);
    }
    // 8. the best clusters
    return best;
}


// The Automaton -----------------------------------------------------------------------------------

std::vector<int64_t> priv_filled_labels(const HybridData &d, const std::vector<int64_t> &labels) {
    // 1. the nearest label of the run
    return aux_filled(d, labels);
}

/// The automaton of the clusters: one location per cluster with its affine flow; an exit surface
/// (a hyperplane) per observed switch or jump between two locations, which bounds the invariant of
/// the source and is the guard; the reset the identity, or for a jump the affine map fit to it.
HybridAutomaton priv_hybrid_automaton(const HybridData &d, const HybridClusters &c) {
    // 1. the cluster of every point, the gaps between valid points filled
    const std::vector<int64_t> labels = aux_filled(d, c.labels);
    // 2. the switches and jumps between clusters, and the points of every cluster
    const Crossings cs = aux_crossings(d, labels, c.models.shape()[0]);
    // 3. the exit surface of every crossing
    std::vector<Exit> exits = aux_exits(d, cs);
    // 4. every exit moved out to hold the points of its location and the states it is entered with
    aux_move_out(exits, cs, d.n);
    // 5. the locations: the invariant bounded by the exits, the guards on them
    const std::vector<Location> locations = aux_locations(d, c, exits);
    // 6. the automaton
    return HybridAutomaton("identified", locations);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
