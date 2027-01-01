// priv_identify_tree - hybrid identification with a decision tree of hyperplanes
//
// After the clustering the state space is divided by a tree of hyperplanes [1, Sec. 3.2]: a node
// with jumps takes the plane through the jump points that explains most of them; else every
// ordered pair of clusters gives a switching plane (least squares of the sigmoid of the side) and
// a bouncing plane (planes through crossing points, shifted), the cheaper one of the two, and the
// node takes the plane that ranks best by the jumps it fits and the Gini index of the segments on
// both sides. A leaf whose trajectory segments are pure (Gini index below min_gini) or that is
// depth planes deep grows no further unless it still holds jumps. The leaves become locations
// [1, Sec. 3.3]: a leaf where trajectories of several dynamics overlap and bounce gets one location
// per dynamics; guards are the facets shared by two leaves, a jump gets the affine reset fit to it.
//
// Syntax:
//           HybridAutomaton HA = priv_hybrid_tree_automaton(d, c, alg);
//
// Inputs:
//           d - the data of the runs
//           c - the clusters of the points
//           alg - min_gini and depth
//
// Outputs:
//           HA - the automaton, one location per leaf and dynamics
//
// See also: priv_identify.cpp
//
// References:
//    [1] N. Kochdumper et al. "Robust identification of hybrid automata from noisy data", HSCC
//        2025.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@hybridAutomaton/private/priv_identify_decisionTreeLearning.m
// CORA: hybridDynamics/@hybridAutomaton/private/priv_identify_decisionTree2automaton.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/hybrid_identify.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "dynamics/hybrid_automaton/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
/// What the facets of a leaf are moved out by, and the tolerance of containment of guards.
constexpr double kBloat = 1e-3, kContain = 1e-6; // NOLINT(tolerance): the constants of the method
/// The most point combinations and shifts that a plane search tries.
constexpr std::size_t kCombinations = 50, kShifts = 40;

using Vec = std::vector<double>;
using Ids = std::vector<int>;


// Linear algebra on the host ----------------------------------------------------------------------

double aux_dot(const Vec &a, const Vec &b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

double aux_norm(const Vec &a) { return std::sqrt(aux_dot(a, a)); }

/// The halfspace a x <= b.
struct Half {
    Vec a;
    double b = 0;
};

/// The unit eigenvector of the least eigenvalue of the scatter of the points about their mean.
CORA_FROM_NUMBERS Vec aux_normal_of(const std::vector<Vec> &points, std::size_t n) {
    Vec mean(n, 0.0), scatter(n * n, 0.0);
    for (const Vec &p : points) {
        for (std::size_t i = 0; i < n; ++i) {
            mean[i] += p[i] / double(points.size());
        }
    }
    for (const Vec &p : points) {
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                scatter[i * n + j] += (p[i] - mean[i]) * (p[j] - mean[j]);
            }
        }
    }
    // a symmetric matrix: the singular vectors are the eigenvectors, the last the least
    const auto m = int64_t(n);
    const Vec U = Tensor::from_data(scatter, {m, m}).svd()[0].data();
    Vec out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = U[i * n + n - 1];
    }
    return out;
}

/// The status and value of max c' x over the halfspaces and equalities (free variables).
std::pair<bool, double> aux_maximize(const Vec &c, const std::vector<Half> &ineq,
                                     const std::vector<Half> &eq) {
    LinProg lp;
    lp.n = int(c.size());
    lp.f = c;
    for (double &v : lp.f) {
        v = -v;
    }
    for (const Half &h : ineq) {
        lp.Aineq.insert(lp.Aineq.end(), h.a.begin(), h.a.end());
        lp.bineq.push_back(h.b);
    }
    for (const Half &h : eq) {
        lp.Aeq.insert(lp.Aeq.end(), h.a.begin(), h.a.end());
        lp.beq.push_back(h.b);
    }
    const LinProgResult res = linprog(lp);
    if (res.status == LinProgResult::Status::infeasible) {
        return {false, 0.0};
    }
    return {true, res.status == LinProgResult::Status::unbounded ? kInf : -res.fval};
}

bool aux_nonempty(const std::vector<Half> &ineq, const std::vector<Half> &eq, std::size_t n) {
    return aux_maximize(Vec(n, 0.0), ineq, eq).first;
}


// The data ----------------------------------------------------------------------------------------

/// The valid points of all runs in order.
struct Points {
    std::size_t n = 0;
    std::vector<Vec> x, dx, u;
    std::vector<int> clus, traj, step; ///< the cluster, run and sample of every point
};

/// A selection of points (indices into Points, increasing).
using Select = std::vector<std::size_t>;

/// The segments of a selection: consecutive points of one run.
std::vector<Select> aux_segments(const Points &P, const Select &s) {
    std::vector<Select> out;
    for (std::size_t k = 0; k < s.size(); ++k) {
        if (k == 0 || P.traj[s[k]] != P.traj[s[k - 1]] || s[k] != s[k - 1] + 1) {
            out.emplace_back();
        }
        out.back().push_back(s[k]);
    }
    return out;
}

/// The Gini index of the clusters of a selection.
double aux_gini(const Points &P, const Select &s, int clusters) {
    Vec count(std::size_t(clusters), 0.0);
    for (const std::size_t i : s) {
        count[std::size_t(P.clus[i])] += 1;
    }
    double sum = 0;
    for (const double c : count) {
        sum += (c / double(s.size())) * (c / double(s.size()));
    }
    return s.empty() ? kInf : 1 - sum;
}

/// The Gini index of the segments: their mean weighted by length, and the worst of those that
/// move further than ten times the noise.
struct TrajectoryGini {
    double mean = kInf, worst = kInf, weighted = 0, points = 0;
};

TrajectoryGini aux_trajectory_gini(const Points &P, const Select &s, int clusters,
                                   const Vec &noise) {
    TrajectoryGini out;
    if (s.empty()) {
        return out;
    }
    out.worst = 0;
    for (const Select &seg : aux_segments(P, s)) {
        const double g = aux_gini(P, seg, clusters);
        // its points, and how far it moves
        out.weighted += g * double(seg.size());
        out.points += double(seg.size());
        double length = 0;
        for (std::size_t k = 1; k < seg.size(); ++k) {
            Vec d = P.x[seg[k]];
            for (std::size_t i = 0; i < P.n; ++i) {
                d[i] -= P.x[seg[k - 1]][i];
            }
            length += aux_norm(d);
        }
        if (length > 10 * aux_norm(noise)) {
            out.worst = std::max(out.worst, g);
        }
    }
    out.mean = out.weighted / out.points;
    return out;
}


// The planes --------------------------------------------------------------------------------------

/// The jump that a plane explains: the points before it and after it.
struct Jumps {
    Select before, after;
};

double aux_side(const Half &h, const Vec &x) { return aux_dot(h.a, x) - h.b; }

double aux_slack(const Vec &a, const Vec &noise) { return std::abs(aux_dot(a, noise)); }

/// Per jump: the point of the jump and the run before it.
struct JumpData {
    std::vector<Vec> x;
    std::vector<std::vector<Vec>> before;
};

/// The jumps within the noise of the plane that mostly come from its side a x <= b.
std::vector<std::size_t> aux_fitted_jumps(const Half &w, const JumpData &J, const Vec &noise) {
    std::vector<std::size_t> out;
    for (std::size_t i = 0; i < J.x.size(); ++i) {
        if (std::abs(aux_side(w, J.x[i])) > aux_slack(w.a, noise)) {
            continue;
        }
        std::size_t in = 0;
        for (const Vec &x : J.before[i]) {
            in += aux_side(w, x) <= 0 ? 1 : 0;
        }
        if (2 * in > J.before[i].size()) {
            out.push_back(i);
        }
    }
    return out;
}

/// The trajectory segments of the two clusters of a bounce: their points, and 0 in the start
/// cluster, 1 in the destination.
struct Piece {
    std::vector<Vec> x;
    std::vector<int> side;
};


// The planes: bouncing and switching --------------------------------------------------------------

/// The points of the pieces on the wrong side of the plane, for the best crossing of each.
double aux_bounce_cost(const Half &w, const std::vector<Piece> &pieces) {
    double cost = 0;
    for (const Piece &p : pieces) {
        const std::size_t K = p.x.size();
        // the side of every point, and the samples after which the run leaves the side a x <= b
        std::vector<char> inside(K);
        for (std::size_t k = 0; k < K; ++k) {
            inside[k] = aux_side(w, p.x[k]) <= 0;
        }
        std::vector<std::size_t> cross;
        for (std::size_t k = 0; k + 1 < K; ++k) {
            if (inside[k] && !inside[k + 1]) {
                cross.push_back(k);
            }
        }
        if (cross.empty()) {
            const bool one = std::set<int>(p.side.begin(), p.side.end()).size() == 1;
            for (std::size_t k = 0; k < K; ++k) {
                cost += !inside[k] && p.side[k] == 0 ? 1 : 0;
                cost += !one && inside[k] && p.side[k] == 1 ? 1 : 0;
            }
            continue;
        }
        double best = kInf;
        for (const std::size_t c : cross) {
            double v = 0;
            for (std::size_t k = 0; k < K; ++k) {
                // before the crossing: start inside, destination outside; after: reversed
                const bool wrong = inside[k] == (p.side[k] == 1);
                v += (k <= c ? wrong : !wrong) ? 1 : 0;
            }
            best = std::min(best, v);
        }
        cost += best;
    }
    return cost;
}

/// The combinations of m of the count points: the first kCombinations in order if there are fewer
/// than 10000, else random ones.
std::vector<Select> aux_combinations(std::size_t count, std::size_t m, Rng &rng) {
    double total = 1;
    for (std::size_t i = 0; i < m; ++i) {
        total *= double(count - i) / double(i + 1);
    }
    // all combinations in order, or random ones
    std::vector<Select> out;
    if (total < 10000) {
        Select pick(m);
        std::iota(pick.begin(), pick.end(), std::size_t(0));
        while (out.size() < kCombinations) {
            out.push_back(pick);
            std::size_t i = m;
            while (i > 0 && pick[i - 1] == count - m + i - 1) {
                --i;
            }
            if (i == 0) {
                break;
            }
            ++pick[i - 1];
            for (std::size_t j = i; j < m; ++j) {
                pick[j] = pick[j - 1] + 1;
            }
        }
        return out;
    }
    for (std::size_t r = 0; r < kCombinations; ++r) {
        // random sets of m points
        std::set<std::size_t> pick;
        while (pick.size() < m) {
            pick.insert(std::min(count - 1, std::size_t(rng.uniform(0, double(count)))));
        }
        out.emplace_back(pick.begin(), pick.end());
    }
    return out;
}

/// The plane of least cost through combinations of the border points, shifted by other points.
template <class Cost>
std::pair<Half, double> aux_search_plane(const std::vector<Vec> &border, const Cost &cost,
                                         const Vec &noise, Rng &rng) {
    const std::size_t n = noise.size(), m = std::min(n, border.size());
    Half best;
    double least = kInf;
    for (const Select &pick : aux_combinations(border.size(), m, rng)) {
        std::vector<Vec> on;
        for (const std::size_t i : pick) {
            on.push_back(border[i]);
        }
        // the normal through the points, and the offsets of the other points close by
        const Vec c = aux_normal_of(on, n);
        const double first = aux_dot(c, border[pick.back()]);
        std::vector<double> shifts;
        for (std::size_t i = 0; i < border.size(); ++i) {
            const double d = aux_dot(c, border[i]);
            const bool picked = std::find(pick.begin(), pick.end(), i) != pick.end();
            if (!picked && std::abs(d - first) < 2 * aux_slack(c, noise)) {
                shifts.push_back(d);
            }
        }
        std::stable_sort(shifts.begin(), shifts.end(), [&](double a, double b) {
            return std::abs(a - first) < std::abs(b - first);
        });
        shifts.resize(std::min(shifts.size(), kShifts));
        shifts.insert(shifts.begin(), first);
        // the direction of the lower cost, then the best shift in it
        Vec minus = c;
        for (double &v : minus) {
            v = -v;
        }
        const double sign = cost(Half{c, first}) < cost(Half{minus, -first}) ? 1 : -1;
        for (const double d : shifts) {
            const Half w{sign > 0 ? c : minus, sign * d};
            const double v = cost(w);
            if (v < least) {
                least = v;
                best = w;
            }
        }
    }
    return {best, least};
}

/// The plane between the points `in` (side a x > b) and `out` through the equalities of `on`: the
/// least squares of the sigmoid of a x - b minus the side, by Levenberg-Marquardt.
CORA_FROM_NUMBERS Half aux_switching(const std::vector<Vec> &in, const std::vector<Vec> &out,
                                     const std::vector<Vec> &on, std::size_t n) {
    const std::size_t q = n + 1; // w = (a, b), s = sigmoid(a x - b)
    // the basis of w with a x = b on all of `on`: the null space of the rows (x, -1)
    std::vector<double> basis;
    std::size_t free = q;
    if (!on.empty()) {
        std::vector<double> M(q * q, 0.0);
        for (const Vec &x : on) {
            Vec row = x;
            row.push_back(-1);
            for (std::size_t i = 0; i < q; ++i) {
                for (std::size_t j = 0; j < q; ++j) {
                    M[i * q + j] += row[i] * row[j];
                }
            }
        }
        // the right null space from the singular vectors
        const auto usv = Tensor::from_data(M, {int64_t(q), int64_t(q)}).svd();
        const Vec U = usv[0].data(), S = usv[1].data();
        std::vector<std::size_t> null;
        for (std::size_t j = 0; j < q; ++j) {
            if (S[j] <= numerics::kIllConditioned * std::max(S[0], 1.0)) {
                null.push_back(j);
            }
        }
        if (null.empty()) {
            null = {q - 1};
        }
        free = null.size();
        for (std::size_t i = 0; i < q; ++i) {
            for (const std::size_t j : null) {
                basis.push_back(U[i * q + j]);
            }
        }
    } else {
        basis.assign(q * q, 0.0);
        for (std::size_t i = 0; i < q; ++i) {
            basis[i * q + i] = 1;
        }
    }
    // the weights of the free coordinates
    const auto weights = [&](const Vec &z) {
        Vec w(q, 0.0);
        for (std::size_t i = 0; i < q; ++i) {
            for (std::size_t j = 0; j < free; ++j) {
                w[i] += basis[i * free + j] * z[j];
            }
        }
        return w;
    };
    Vec z(free, 0.0);
    // the first guess between the means
    if (on.empty() && !in.empty() && !out.empty()) {
        Vec a(n, 0.0), mid(n, 0.0);
        for (const Vec &x : in) {
            for (std::size_t i = 0; i < n; ++i) {
                a[i] += x[i] / double(in.size());
                mid[i] += x[i] / double(2 * in.size());
            }
        }
        for (const Vec &x : out) {
            for (std::size_t i = 0; i < n; ++i) {
                a[i] -= x[i] / double(out.size());
                mid[i] += x[i] / double(2 * out.size());
            }
        }
        const double norm = aux_norm(a);
        if (norm > 0) {
            for (std::size_t i = 0; i < n; ++i) {
                z[i] = a[i] / norm;
            }
            z[n] = aux_dot(Vec(z.begin(), z.begin() + std::ptrdiff_t(n)), mid);
        }
    }
    // the residuals and their Jacobian
    const std::size_t count = in.size() + out.size();
    const auto residuals = [&](const Vec &y, std::vector<double> *J) {
        const Vec w = weights(y);
        Vec r(count);
        if (J != nullptr) {
            J->assign(count * free, 0.0);
        }
        for (std::size_t k = 0; k < count; ++k) {
            const Vec &x = k < in.size() ? in[k] : out[k - in.size()];
            Vec row = x;
            row.push_back(-1);
            const double s = 1 / (1 + std::exp(-aux_dot(w, row)));
            r[k] = (k < in.size() ? 1.0 : 0.0) - s;
            for (std::size_t j = 0; J != nullptr && j < free; ++j) {
                double v = 0;
                for (std::size_t i = 0; i < q; ++i) {
                    v += row[i] * basis[i * free + j];
                }
                (*J)[k * free + j] = -s * (1 - s) * v;
            }
        }
        return r;
    };
    // Levenberg-Marquardt: a step is taken if it lowers the cost, and the damping follows
    double lambda = 1e-3; // NOLINT(tolerance): the first damping
    std::vector<double> J;
    Vec r = residuals(z, &J);
    for (int it = 0; it < 200 && lambda < 1e12; ++it) { // NOLINT(tolerance): gives up
        const auto m = int64_t(count), f = int64_t(free);
        const Tensor Jt = Tensor::from_data(J, {m, f});
        const Tensor rt = Tensor::from_data(r, {m, 1});
        const Tensor G = Jt.matrix_transpose().matmul(Jt);
        const Vec step =
            (G + G.eye_like(f) * lambda).solve(Jt.matrix_transpose().matmul(rt)).data();
        Vec y = z;
        for (std::size_t j = 0; j < free; ++j) {
            y[j] -= step[j];
        }
        std::vector<double> Jy;
        const Vec ry = residuals(y, &Jy);
        if (aux_dot(ry, ry) < aux_dot(r, r)) {
            const bool done = aux_dot(r, r) - aux_dot(ry, ry) < 1e-12; // NOLINT(tolerance): ends
            z = y, r = ry, J = Jy;
            lambda /= 4;
            if (done) {
                break;
            }
        } else {
            lambda *= 8;
        }
    }
    const Vec w = weights(z);
    Half h{Vec(w.begin(), w.begin() + std::ptrdiff_t(n)), w[n]};
    const double norm = aux_norm(h.a);
    if (norm > 0) {
        for (double &v : h.a) {
            v /= norm;
        }
        h.b /= norm;
    }
    return h;
}


// The tree ----------------------------------------------------------------------------------------

/// The kind of the plane of a node.
enum class Surface { jump, switching, bounce };

/// One facet of a leaf: its halfspace, the plane it comes from, the side taken.
struct Facet {
    Half h;
    int surface = 0;
    Surface type = Surface::switching;
    bool left = true; ///< the side before a jump
    Jumps jumps;
};

/// A leaf: its facets and its points.
struct Leaf {
    std::vector<Facet> facets;
    Select data;
    double gini = 0, gini_trajectory = 0;
};


// The growth of the tree --------------------------------------------------------------------------

/// The growth of the tree.
class Tree {
  public:
    Tree(const Points &P, const Vec &noise, int clusters, const alg::HybridIdentify &alg)
        : P_(P), noise_(noise), clusters_(clusters), alg_(alg), rng_(std::uint64_t(alg.seed) + 1) {}

    /// The leaves below a node of the points `data` in the polytope of `path`.
    void grow(const Select &data, const std::vector<Facet> &path, int depth) {
        // the points away from the facets
        Select clear;
        for (const std::size_t i : data) {
            const bool near = std::any_of(path.begin(), path.end(), [&](const Facet &f) {
                return std::abs(aux_side(f.h, P_.x[i])) < aux_slack(f.h.a, noise_);
            });
            if (!near) {
                clear.push_back(i);
            }
        }
        Leaf leaf{path, data, aux_gini(P_, data, clusters_), 0};
        // a leaf if it is pure or too deep and no run jumps in it
        const TrajectoryGini g = aux_trajectory_gini(P_, clear, clusters_, noise_);
        leaf.gini_trajectory = g.mean;
        const Select jumps = jumps_in(data, path);
        const bool pure = leaf.gini < alg_.min_gini ||
                          (g.mean < alg_.min_gini && g.worst < alg_.min_gini) || depth <= 0 ||
                          clear.empty();
        if (pure && jumps.empty()) {
            leaves.push_back(std::move(leaf));
            return;
        }
        Facet best;
        if (!jumps.empty() ? !jump_plane(data, jumps, best) : !other_plane(clear, best)) {
            leaves.push_back(std::move(leaf));
            return;
        }
        best.surface = ++surfaces_;
        // split the points, and recurse on the two sides
        Select below, above;
        for (const std::size_t i : data) {
            (aux_side(best.h, P_.x[i]) <= 0 ? below : above).push_back(i);
        }
        if (below.empty() || above.empty()) {
            leaves.push_back(std::move(leaf));
            return;
        }
        std::vector<Facet> left = path, right = path;
        left.push_back(best);
        Facet other = best;
        for (double &v : other.h.a) {
            v = -v;
        }
        other.h.b = -other.h.b;
        other.left = false;
        right.push_back(other);
        grow(below, left, depth - 1);
        grow(above, right, depth - 1);
    }

    std::vector<Leaf> leaves;

  private:
    /// The points of the selection after which the run jumps, away from the facets so far.
    Select jumps_in(const Select &data, const std::vector<Facet> &path) const {
        Select out;
        for (const Select &seg : aux_segments(P_, data)) {
            for (std::size_t k = 0; k + 1 < seg.size(); ++k) {
                Vec d = P_.x[seg[k + 1]];
                for (std::size_t i = 0; i < P_.n; ++i) {
                    d[i] -= P_.x[seg[k]][i];
                }
                const bool covered = std::any_of(path.begin(), path.end(), [&](const Facet &f) {
                    return std::abs(aux_side(f.h, P_.x[seg[k]])) < 2 * aux_slack(f.h.a, noise_);
                });
                if (aux_norm(d) > 2 * aux_norm(noise_) && !covered) {
                    out.push_back(seg[k]);
                }
            }
        }
        return out;
    }

    /// The plane of the jumps between two clusters that explains the most of them.
    bool jump_plane(const Select &data, const Select &jumps, Facet &best) {
        const std::size_t n = P_.n;
        const std::set<std::size_t> jumping(jumps.begin(), jumps.end());
        double most = -kInf;
        for (int from = 0; from < clusters_; ++from) {
            for (int to = 0; to < clusters_; ++to) {
                JumpData J;
                Select before;
                // the jumps from one cluster into the other, each with the run since the last
                std::vector<Vec> run;
                for (std::size_t k = 0; k + 1 < data.size(); ++k) {
                    const std::size_t i = data[k];
                    if (k == 0 || data[k - 1] + 1 != i || P_.traj[data[k - 1]] != P_.traj[i]) {
                        run.clear();
                    }
                    run.push_back(P_.x[i]);
                    if (data[k + 1] != i + 1 || !jumping.count(i)) {
                        continue;
                    }
                    if (P_.clus[i] == from && P_.clus[i + 1] == to) {
                        J.x.push_back(P_.x[i]);
                        J.before.push_back(run);
                        before.push_back(i);
                    }
                    run.clear();
                }
                if (J.x.empty()) {
                    continue;
                }
                // the plane through the jump points, the runs on its side x <= b
                Half w;
                std::vector<Vec> runs;
                for (const auto &r : J.before) {
                    runs.insert(runs.end(), r.begin(), r.end());
                }
                if (J.x.size() < n) {
                    // through the jumps, the runs on its side x <= b
                    const Half s = aux_switching(runs, {}, J.x, n);
                    w = s;
                    for (double &v : w.a) {
                        v = -v;
                    }
                    w.b = -w.b;
                } else {
                    w.a = aux_normal_of(J.x, n);
                    for (const Vec &x : J.x) {
                        w.b += aux_dot(w.a, x) / double(J.x.size());
                    }
                    std::size_t in = 0;
                    for (const Vec &x : runs) {
                        in += aux_side(w, x) <= 0 ? 1 : 0;
                    }
                    if (2 * in <= runs.size()) {
                        for (double &v : w.a) {
                            v = -v;
                        }
                        w.b = -w.b;
                    }
                    // a plane that misses a jump is searched anew
                    const bool off = std::any_of(J.x.begin(), J.x.end(), [&](const Vec &x) {
                        return std::abs(aux_side(w, x)) > 2 * aux_slack(w.a, noise_);
                    });
                    if (off) {
                        w = aux_search_plane(
                                J.x,
                                [&](const Half &h) {
                                    return -double(aux_fitted_jumps(h, J, noise_).size());
                                },
                                noise_, rng_)
                                .first;
                    }
                }
                // the plane that explains the most jumps stays
                const std::vector<std::size_t> fitted = aux_fitted_jumps(w, J, noise_);
                if (double(fitted.size()) > most) {
                    most = double(fitted.size());
                    best = {};
                    best.h = w;
                    best.type = Surface::jump;
                    for (const std::size_t f : fitted) {
                        best.jumps.before.push_back(before[f]);
                        best.jumps.after.push_back(before[f] + 1);
                    }
                }
            }
        }
        return most > -kInf;
    }

    /// The switching or bouncing plane of a transition between two clusters that ranks best by the
    /// switches it fits and the Gini index of the two sides.
    bool other_plane(const Select &data, Facet &best) {
        std::vector<Facet> planes;
        std::vector<double> fitted, gini;
        for (int from = 0; from < clusters_; ++from) {
            for (int to = 0; to < clusters_; ++to) {
                Select switches;
                for (std::size_t k = 0; from != to && k + 1 < data.size(); ++k) {
                    if (P_.clus[data[k]] == from && P_.clus[data[k + 1]] == to) {
                        switches.push_back(data[k]);
                    }
                }
                if (switches.empty()) {
                    continue;
                }
                std::vector<Vec> in, out;
                for (const std::size_t i : data) {
                    if (P_.clus[i] == from) {
                        in.push_back(P_.x[i]);
                    } else if (P_.clus[i] == to) {
                        out.push_back(P_.x[i]);
                    }
                }
                // the sigmoid is 1 on `in`: a x > b there, so the plane is turned
                Facet f;
                f.h = aux_switching(in, out, {}, P_.n);
                double cost = 0;
                for (const Vec &x : out) {
                    cost += aux_side(f.h, x) > 0 ? 1 : 0;
                }
                for (const Vec &x : in) {
                    cost += aux_side(f.h, x) < 0 ? 1 : 0;
                }
                // the cheaper one of the switching and the bouncing plane
                Half bounce;
                const double bounce_cost = bouncing(data, from, to, bounce);
                if (!(cost < bounce_cost)) {
                    f.h = bounce;
                    f.type = Surface::bounce;
                }
                if (f.h.a.empty() || aux_norm(f.h.a) == 0) {
                    continue;
                }
                // the switches that it fits, and the Gini index of the two sides
                double fits = 0;
                for (const std::size_t i : switches) {
                    fits += std::abs(aux_side(f.h, P_.x[i])) < aux_slack(f.h.a, noise_) ? 1 : 0;
                }
                Select below, above;
                for (const std::size_t i : data) {
                    (aux_side(f.h, P_.x[i]) <= 0 ? below : above).push_back(i);
                }
                if (below.empty() || above.empty()) {
                    continue;
                }
                const TrajectoryGini g1 = aux_trajectory_gini(P_, below, clusters_, noise_);
                const TrajectoryGini g2 = aux_trajectory_gini(P_, above, clusters_, noise_);
                planes.push_back(f);
                fitted.push_back(fits);
                gini.push_back((g1.weighted + g2.weighted) / (g1.points + g2.points));
            }
        }
        if (planes.empty()) {
            return false;
        }
        // the ranks by the fitted switches and by the Gini index, the least sum
        const auto rank = [&](const std::vector<double> &v, bool descending) {
            std::vector<std::size_t> order(v.size()), r(v.size());
            std::iota(order.begin(), order.end(), std::size_t(0));
            std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                return descending ? v[a] > v[b] : v[a] < v[b];
            });
            for (std::size_t i = 0; i < order.size(); ++i) {
                r[order[i]] = i;
            }
            return r;
        };
        const auto by_fit = rank(fitted, true), by_gini = rank(gini, false);
        std::size_t pick = 0;
        for (std::size_t i = 1; i < planes.size(); ++i) {
            if (by_fit[i] + by_gini[i] < by_fit[pick] + by_gini[pick]) {
                pick = i;
            }
        }
        best = planes[pick];
        return true;
    }

    /// The plane from which the runs of cluster `from` that reach `to` bounce, and its cost
    /// (infinite: none).
    double bouncing(const Select &data, int from, int to, Half &plane) {
        const std::size_t n = P_.n;
        Select in, out;
        for (const std::size_t i : data) {
            if (P_.clus[i] == from) {
                in.push_back(i);
            } else if (P_.clus[i] == to) {
                out.push_back(i);
            }
        }
        // the segments of both clusters
        const std::vector<Select> segments_in = aux_segments(P_, in),
                                  segments_out = aux_segments(P_, out);
        std::vector<Piece> pieces;
        std::vector<Vec> border;
        std::vector<char> used_in(segments_in.size(), 0), used_out(segments_out.size(), 0);
        const auto add = [&](Piece &p, const Select &s, int side) {
            for (const std::size_t i : s) {
                p.x.push_back(P_.x[i]);
                p.side.push_back(side);
            }
        };
        for (std::size_t i = 0; i < segments_in.size(); ++i) {
            for (std::size_t j = 0; j < segments_out.size(); ++j) {
                const std::size_t end = segments_in[i].back(), start = segments_out[j].front();
                if (P_.traj[segments_in[i].front()] == P_.traj[start] && end + 1 == start) {
                    Piece p;
                    add(p, segments_in[i], 0);
                    add(p, segments_out[j], 1);
                    pieces.push_back(std::move(p));
                    border.push_back(P_.x[end]);
                    used_in[i] = used_out[j] = 1;
                }
            }
        }
        // the segments that no bounce joins
        std::size_t alone = 0;
        std::vector<Vec> outside;
        for (std::size_t i = 0; i < segments_in.size(); ++i) {
            if (!used_in[i]) {
                Piece p;
                add(p, segments_in[i], 0);
                pieces.push_back(std::move(p));
                ++alone;
            }
        }
        for (std::size_t j = 0; j < segments_out.size(); ++j) {
            if (!used_out[j]) {
                Piece p;
                add(p, segments_out[j], 1);
                outside.insert(outside.end(), p.x.begin(), p.x.end());
                pieces.push_back(std::move(p));
                ++alone;
            }
        }
        if (border.empty() || alone == 0) {
            return kInf;
        }
        if (border.size() < n) {
            // through the border points, every other point of the two on one side
            for (const std::size_t i : in) {
                outside.push_back(P_.x[i]);
            }
            const Half s = aux_switching(outside, {}, border, n);
            plane = s;
            for (double &v : plane.a) {
                v = -v;
            }
            plane.b = -(s.b + numerics::kBoxMargin);
            return aux_bounce_cost(plane, pieces);
        }
        const auto found = aux_search_plane(
            border, [&](const Half &h) { return aux_bounce_cost(h, pieces); }, noise_, rng_);
        plane = found.first;
        return found.second;
    }

    const Points &P_;
    const Vec &noise_;
    int clusters_;
    const alg::HybridIdentify &alg_;
    Rng rng_;
    int surfaces_ = 0;
};


// The automaton -----------------------------------------------------------------------------------

/// A guard: halfspaces and equalities, and the leaf it leads into.
struct Guard {
    std::vector<Half> ineq, eq;
    std::size_t target = 0;
};

/// A leaf with its segments, its modes and the guards per facet.
struct Node {
    Leaf leaf;
    std::vector<Half> poly;
    std::vector<Select> segments;
    std::vector<std::size_t> modes;
    std::vector<std::vector<Guard>> out;
};

/// A transition of a mode.
struct Jump {
    Guard guard;
    std::size_t target = 0;
    std::optional<std::pair<Tensor, Tensor>> reset; ///< x+ = A x + c; none: the identity
    std::size_t facet = 0;                          ///< the facet of a bounce, from 1; else 0
    double points = 0;
};

/// A location to be: its leaf, its dynamics and the segments of it.
struct Mode {
    std::size_t node = 0;
    int dynamics = 0;
    std::vector<Select> segments;
    std::vector<Jump> out;
};


// The leaves --------------------------------------------------------------------------------------

/// The facets of a leaf with the aligned ones removed (the tighter of two stays).
void aux_remove_aligned(std::vector<Facet> &facets) {
    std::vector<Facet> out;
    for (const Facet &f : facets) {
        bool merged = false;
        for (Facet &g : out) {
            const double nf = aux_norm(f.h.a), ng = aux_norm(g.h.a);
            if (aux_dot(f.h.a, g.h.a) >= (1 - 1e-12) * nf * ng) { // NOLINT(tolerance): parallel
                if (f.h.b / nf < g.h.b / ng) {
                    g = f;
                }
                merged = true;
                break;
            }
        }
        if (!merged) {
            out.push_back(f);
        }
    }
    facets = std::move(out);
}

/// The dynamics of the segments of a leaf: the segments that move more than the noise, grouped by
/// the cluster of most of their points.
std::vector<std::pair<int, std::vector<Select>>> aux_dynamics(const Points &P, const Select &data,
                                                              const Vec &noise, int clusters,
                                                              std::vector<Select> &all) {
    all = aux_segments(P, data);
    // the moving segments by the cluster of most of their points
    std::vector<std::vector<Select>> by(static_cast<std::size_t>(clusters));
    std::vector<double> points(static_cast<std::size_t>(clusters), 0.0);
    std::vector<Select> moving;
    for (const Select &seg : all) {
        Vec mean(P.n, 0.0);
        std::vector<double> count(static_cast<std::size_t>(clusters), 0.0);
        for (const std::size_t i : seg) {
            for (std::size_t j = 0; j < P.n; ++j) {
                mean[j] += P.x[i][j] / double(seg.size());
            }
            count[std::size_t(P.clus[i])] += 1;
            points[std::size_t(P.clus[i])] += 1;
        }
        // a segment within the noise has no dynamics
        bool small = true;
        for (const std::size_t i : seg) {
            for (std::size_t j = 0; j < P.n; ++j) {
                small = small && std::abs(P.x[i][j] - mean[j]) <= noise[j];
            }
        }
        if (!small) {
            const auto most = std::max_element(count.begin(), count.end()) - count.begin();
            by[std::size_t(most)].push_back(seg);
            moving.push_back(seg);
        }
    }
    std::vector<std::pair<int, std::vector<Select>>> out;
    if (moving.empty()) {
        const auto most = std::max_element(points.begin(), points.end()) - points.begin();
        out.emplace_back(int(most), all);
        return out;
    }
    all = moving;
    for (int c = 0; c < clusters; ++c) {
        if (!by[std::size_t(c)].empty()) {
            out.emplace_back(c, by[std::size_t(c)]);
        }
    }
    return out;
}

/// The points of cluster `dynamics` in the segment.
double aux_count(const Points &P, const Select &seg, int dynamics) {
    return double(std::count_if(seg.begin(), seg.end(),
                                [&](std::size_t i) { return P.clus[i] == dynamics; }));
}

/// The candidate of the most points, the first of equal ones; whether any has one.
std::pair<std::size_t, bool> aux_most(const std::vector<double> &points) {
    const auto at = std::max_element(points.begin(), points.end());
    return {std::size_t(at - points.begin()), at != points.end() && *at > 0};
}

/// The mode of the node that the run takes after the jump points.
std::size_t aux_after_jump(const Points &P, const Select &after, const Node &node,
                           const std::vector<Mode> &modes) {
    std::vector<double> points(node.modes.size(), 0.0);
    const std::set<std::size_t> jumped(after.begin(), after.end());
    for (const Select &seg : node.segments) {
        for (std::size_t k = 0; jumped.count(seg.front()) && k < points.size(); ++k) {
            points[k] = aux_count(P, seg, modes[node.modes[k]].dynamics);
        }
    }
    if (!aux_most(points).second) {
        // the next segment of the run after each jump
        for (const std::size_t j : after) {
            const Select *next = nullptr;
            for (const Select &seg : node.segments) {
                if (P.traj[seg.front()] == P.traj[j] && seg.front() > j &&
                    (next == nullptr || seg.front() < next->front())) {
                    next = &seg;
                }
            }
            for (std::size_t k = 0; next != nullptr && k < points.size(); ++k) {
                points[k] = aux_count(P, *next, modes[node.modes[k]].dynamics);
            }
        }
    }
    return node.modes[aux_most(points).first];
}

/// The mode of `to` that the runs leaving `from` for it enter: the dynamics of those before.
std::size_t aux_after_crossing(const Points &P, const Node &from, const Node &to,
                               const std::vector<Mode> &modes) {
    std::vector<double> points(to.modes.size(), 0.0);
    for (const Select &a : from.segments) {
        for (const Select &b : to.segments) {
            if (P.traj[a.front()] == P.traj[b.front()] && a.back() + 1 == b.front()) {
                for (std::size_t k = 0; k < points.size(); ++k) {
                    points[k] = aux_count(P, a, modes[to.modes[k]].dynamics);
                }
            }
        }
    }
    return to.modes[aux_most(points).first];
}


// The successors ----------------------------------------------------------------------------------

/// The facet of the polytope that the point is closest to.
std::size_t aux_closest(const std::vector<Half> &poly, const Vec &x) {
    std::size_t best = 0;
    double least = kInf;
    for (std::size_t j = 0; j < poly.size(); ++j) {
        const double d = std::abs(aux_side(poly[j], x));
        if (d < least) {
            least = d;
            best = j;
        }
    }
    return best;
}

/// The other mode of a bounce at the facet: the one whose segments start there after those of
/// `mode` end there, by the points of its dynamics beyond the samples in between.
std::pair<std::size_t, double> aux_after_bounce(const Points &P, const Node &node, const Mode &mode,
                                                std::size_t facet,
                                                const std::vector<std::size_t> &targets,
                                                const std::vector<Mode> &modes) {
    std::vector<Select> starts;
    for (const Select &seg : node.segments) {
        if (aux_closest(node.poly, P.x[seg.front()]) == facet && P.step[seg.front()] > 0) {
            starts.push_back(seg);
        }
    }
    // per target the points of the segments that start there after one ends
    std::vector<double> points(targets.size(), 0.0);
    for (const Select &a : mode.segments) {
        const std::size_t end = a.back();
        if (aux_closest(node.poly, P.x[end]) != facet || end + 1 >= P.x.size() ||
            P.traj[end + 1] != P.traj[end]) {
            continue;
        }
        for (const Select &b : starts) {
            if (P.traj[a.front()] != P.traj[b.front()] || P.step[b.front()] <= P.step[a.front()]) {
                continue;
            }
            const double outside = double(P.step[b.front()] - P.step[end]);
            for (std::size_t k = 0; k < points.size(); ++k) {
                const double inside = aux_count(P, b, modes[targets[k]].dynamics);
                points[k] += std::max(inside - outside, 0.0);
            }
        }
    }
    const auto [at, any] = aux_most(points);
    return {targets.empty() ? 0 : targets[at], any ? points[at] : -1.0};
}


// The guards --------------------------------------------------------------------------------------

/// Whether every point of the guard h meets the halfspaces of the guard k.
bool aux_covers(const Guard &k, const Guard &h) {
    return std::all_of(k.ineq.begin(), k.ineq.end(), [&](const Half &row) {
        const auto [any, value] = aux_maximize(row.a, h.ineq, h.eq);
        return !any || value <= row.b + kContain;
    });
}

/// The tensors A (m, n) and b (m) of halfspaces.
std::pair<Tensor, Tensor> aux_rows_of(const Tensor &like, const std::vector<Half> &rows,
                                      std::size_t n) {
    Vec A, b;
    for (const Half &h : rows) {
        A.insert(A.end(), h.a.begin(), h.a.end());
        b.push_back(h.b);
    }
    const auto m = int64_t(rows.size()), dim = int64_t(n);
    return {Tensor::like(like, A, {m, dim}), Tensor::like(like, b, {m})};
}

Polytope aux_polytope(const Tensor &like, const std::vector<Half> &ineq,
                      const std::vector<Half> &eq, std::size_t n) {
    const auto [A, b] = aux_rows_of(like, ineq, n);
    const auto [Ae, be] = aux_rows_of(like, eq, n);
    return Polytope(A, b, Ae, be);
}

/// The affine map fit to the jumps (minimum norm).
std::pair<Tensor, Tensor> aux_reset_of(const Tensor &like, const Points &P, const Jumps &j) {
    Vec before, after;
    for (std::size_t k = 0; k < j.before.size(); ++k) {
        before.insert(before.end(), P.x[j.before[k]].begin(), P.x[j.before[k]].end());
        before.push_back(1);
        after.insert(after.end(), P.x[j.after[k]].begin(), P.x[j.after[k]].end());
    }
    const auto m = int64_t(j.before.size()), n = int64_t(P.n);
    const Tensor M = Tensor::like(like, before, {m, n + 1})
                         .pinv()
                         .matmul(Tensor::like(like, after, {m, n}))
                         .matrix_transpose();
    return {M.slice(1, 0, n), M.slice(1, n, n + 1).reshape(Shape{n})};
}


// The nodes ---------------------------------------------------------------------------------------

/// The nodes of the leaves with the guards on the facets that two of them share.
std::vector<Node> aux_nodes(std::vector<Leaf> leaves, std::size_t n) {
    std::vector<Node> nodes;
    for (Leaf &leaf : leaves) {
        Node node;
        aux_remove_aligned(leaf.facets);
        for (const Facet &f : leaf.facets) {
            node.poly.push_back({f.h.a, f.h.b + kBloat});
        }
        node.out.resize(leaf.facets.size());
        node.leaf = std::move(leaf);
        nodes.push_back(std::move(node));
    }
    // a guard on every facet that two leaves share, seen from both sides
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        for (std::size_t j = 0; j < nodes.size(); ++j) {
            for (std::size_t a = 0; i != j && a < nodes[i].leaf.facets.size(); ++a) {
                for (std::size_t b = 0; b < nodes[j].leaf.facets.size(); ++b) {
                    const Facet &fi = nodes[i].leaf.facets[a], &fj = nodes[j].leaf.facets[b];
                    Vec sum = nodes[i].poly[a].a;
                    for (std::size_t k = 0; k < n; ++k) {
                        sum[k] += nodes[j].poly[b].a[k];
                    }
                    if (fi.surface != fj.surface || aux_norm(sum) > numerics::kPointShape) {
                        continue;
                    }
                    Guard g{{}, {nodes[i].poly[a]}, j};
                    for (std::size_t k = 0; k < nodes[i].poly.size(); ++k) {
                        if (k != a) {
                            g.ineq.push_back(nodes[i].poly[k]);
                        }
                    }
                    for (std::size_t k = 0; k < nodes[j].poly.size(); ++k) {
                        if (k != b) {
                            g.ineq.push_back(nodes[j].poly[k]);
                        }
                    }
                    if (aux_nonempty(g.ineq, g.eq, n)) {
                        nodes[i].out[a].push_back(std::move(g));
                    }
                }
            }
        }
    }
    // a guard inside another one of the same facet goes
    for (Node &node : nodes) {
        for (std::vector<Guard> &list : node.out) {
            std::vector<char> gone(list.size(), 0);
            for (std::size_t k = 0; k < list.size(); ++k) {
                for (std::size_t h = 0; !gone[k] && h < list.size(); ++h) {
                    if (k != h && !gone[h] && aux_covers(list[k], list[h])) {
                        gone[h] = 1;
                    }
                }
            }
            std::vector<Guard> kept;
            for (std::size_t k = 0; k < list.size(); ++k) {
                if (!gone[k]) {
                    kept.push_back(std::move(list[k]));
                }
            }
            list = std::move(kept);
        }
    }
    return nodes;
}

/// The modes of the leaves.
std::vector<Mode> aux_modes(std::vector<Node> &nodes, const Points &P, const Vec &noise,
                            int clusters) {
    std::vector<Mode> modes;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        Node &node = nodes[i];
        // one mode per dynamics where they overlap and bounce, else one for the leaf
        std::vector<Select> all;
        const auto dyn = aux_dynamics(P, node.leaf.data, noise, clusters, all);
        const bool bounces = std::any_of(node.leaf.facets.begin(), node.leaf.facets.end(),
                                         [](const Facet &f) { return f.type == Surface::bounce; });
        node.segments = all;
        if (node.leaf.gini_trajectory < node.leaf.gini && dyn.size() > 1 && bounces) {
            for (const auto &[c, segments] : dyn) {
                node.modes.push_back(modes.size());
                modes.push_back({i, c, segments, {}});
            }
        } else {
            std::size_t most = 0;
            for (std::size_t k = 1; k < dyn.size(); ++k) {
                most = dyn[k].second.size() > dyn[most].second.size() ? k : most;
            }
            node.modes = {modes.size()};
            modes.push_back({i, dyn[most].first, all, {}});
        }
    }
    return modes;
}


// The transitions ---------------------------------------------------------------------------------

/// The transitions of every mode.
void aux_transitions(std::vector<Mode> &modes, const std::vector<Node> &nodes, const Points &P,
                     const Tensor &like) {
    const std::size_t n = P.n;
    for (std::size_t i = 0; i < modes.size(); ++i) {
        Mode &mode = modes[i];
        const Node &node = nodes[mode.node];
        for (std::size_t j = 0; j < node.poly.size(); ++j) {
            const Facet &f = node.leaf.facets[j];
            // the facet itself, before it was moved out
            Guard facet{{}, {{node.poly[j].a, node.poly[j].b - kBloat}}, 0};
            for (std::size_t k = 0; k < node.poly.size(); ++k) {
                if (k != j) {
                    facet.ineq.push_back(node.poly[k]);
                }
            }
            // a jump with its reset, or the bounce to the other mode of the leaf
            const bool jump = f.type == Surface::jump && f.left && !f.jumps.before.empty();
            if (jump) {
                const auto [A, c] = aux_reset_of(like, P, f.jumps);
                const Vec a = A.data(), off = c.data();
                for (const Node &to : nodes) {
                    // the guard: on the facet, the reset inside the target
                    Guard g{facet.ineq, {node.poly[j]}, 0};
                    for (const Half &h : to.poly) {
                        Half row{Vec(n, 0.0), h.b - aux_dot(h.a, off)};
                        for (std::size_t k = 0; k < n; ++k) {
                            for (std::size_t r = 0; r < n; ++r) {
                                row.a[k] += h.a[r] * a[r * n + k];
                            }
                        }
                        g.ineq.push_back(std::move(row));
                    }
                    if (!to.modes.empty() && aux_nonempty(g.ineq, g.eq, n)) {
                        const std::size_t target = aux_after_jump(P, f.jumps.after, to, modes);
                        mode.out.push_back({std::move(g), target, std::pair{A, c}, 0, 0});
                    }
                }
            } else if (f.type == Surface::bounce && f.left && node.modes.size() > 1) {
                std::vector<std::size_t> others;
                for (const std::size_t m : node.modes) {
                    if (m != i) {
                        others.push_back(m);
                    }
                }
                const auto [target, points] = aux_after_bounce(P, node, mode, j, others, modes);
                if (points > 0) {
                    mode.out.push_back({facet, target, std::nullopt, j + 1, points});
                }
            }
            if (jump) {
                continue;
            }
            // the neighbours
            for (const Guard &g : node.out[j]) {
                const Node &to = nodes[g.target];
                const std::size_t target =
                    to.modes.size() > 1 ? aux_after_crossing(P, node, to, modes) : to.modes.front();
                mode.out.push_back({g, target, std::nullopt, 0, 0});
            }
        }
    }
    // of two modes of a leaf that send each other off the same facet, one bounce stays
    for (std::size_t i = 0; i < modes.size(); ++i) {
        for (std::size_t j = i + 1; j < modes.size(); ++j) {
            for (std::size_t a = 0; modes[i].node == modes[j].node && a < modes[i].out.size();
                 ++a) {
                for (std::size_t b = 0; b < modes[j].out.size(); ++b) {
                    Jump &x = modes[i].out[a], &y = modes[j].out[b];
                    if (x.facet == 0 || x.facet != y.facet || !(x.target == j || y.target == i)) {
                        continue;
                    }
                    (x.points < y.points ? x : y).points = -1;
                }
            }
        }
    }
    for (Mode &m : modes) {
        m.out.erase(
            std::remove_if(m.out.begin(), m.out.end(), [](const Jump &t) { return t.points < 0; }),
            m.out.end());
    }
}


// The data of the automaton -----------------------------------------------------------------------

/// The noise of every state: the largest change of one step of the runs outside jumps, and the
/// largest error of one step of the cluster models, without outliers.
Vec aux_noise(const HybridData &d, const Points &P, const Tensor &models) {
    const std::size_t n = P.n;
    const auto q = n + 1 + std::size_t(d.m);
    // per state the largest change or model error of one step
    const Vec M = models.data();
    std::vector<Vec> values(n);
    const double h = d.time_step;
    for (std::size_t i = 0; i + 1 < P.x.size(); ++i) {
        if (P.traj[i] != P.traj[i + 1] ||
            d.jump[std::size_t(int64_t(P.traj[i]) * (d.K - 1) + P.step[i])]) {
            continue;
        }
        // one Runge-Kutta step of the model of its cluster
        const double *W = M.data() + std::size_t(P.clus[i]) * n * q;
        const auto f = [&](const Vec &x) {
            Vec out(n, 0.0);
            for (std::size_t r = 0; r < n; ++r) {
                for (std::size_t c = 0; c < q; ++c) {
                    const double v = c < n ? x[c] : (c == n ? 1.0 : P.u[i][c - n - 1]);
                    out[r] += W[r * q + c] * v;
                }
            }
            return out;
        };
        const Vec &x = P.x[i];
        const auto at = [&](const Vec &k, double s) {
            Vec y = x;
            for (std::size_t r = 0; r < n; ++r) {
                y[r] += s * k[r];
            }
            return y;
        };
        const Vec k1 = f(x), k2 = f(at(k1, h / 2)), k3 = f(at(k2, h / 2)), k4 = f(at(k3, h));
        for (std::size_t r = 0; r < n; ++r) {
            const double next = x[r] + h / 6 * (k1[r] + 2 * k2[r] + 2 * k3[r] + k4[r]);
            values[r].push_back(
                std::max(std::abs(P.x[i + 1][r] - x[r]), std::abs(next - P.x[i + 1][r])));
        }
    }
    // without the outliers at the top
    Vec out(n, 0.0);
    for (std::size_t r = 0; r < n; ++r) {
        std::sort(values[r].begin(), values[r].end(), std::greater<>());
        // an outlier is more than twice the next one, in the upper half
        std::size_t first = 0;
        for (std::size_t k = 0; k + 1 < values[r].size() / 2; ++k) {
            first = values[r][k] > 2 * values[r][k + 1] ? k + 1 : first;
        }
        out[r] = values[r].empty() ? 0.0 : values[r][first];
    }
    return out;
}

/// The valid points of all runs with their labels.
Points aux_points(const HybridData &d, const std::vector<int64_t> &labels) {
    Points P;
    P.n = std::size_t(d.n);
    const Vec x = d.x.data(), u = d.m > 0 ? d.u.data() : Vec();
    // run by run, sample by sample
    for (int64_t r = 0; r < d.R; ++r) {
        for (int64_t k = 0; k < d.length[std::size_t(r)]; ++k) {
            const auto at = std::size_t(r * d.K + k);
            const auto *row = x.data() + at * P.n;
            P.x.emplace_back(row, row + P.n);
            if (d.m > 0) {
                const auto *in = u.data() + at * std::size_t(d.m);
                P.u.emplace_back(in, in + d.m);
            } else {
                P.u.emplace_back();
            }
            P.clus.push_back(int(std::max<int64_t>(labels[at], 0)));
            P.traj.push_back(int(r));
            P.step.push_back(int(k));
        }
    }
    return P;
}

/// The flow [A c B] of a cluster as a system and its constant.
Location aux_location(const HybridData &d, const Tensor &models, int c, const std::string &name,
                      Polytope invariant, std::vector<Transition> out) {
    const Tensor M = models.slice(0, c, c + 1).squeeze(0);
    const int64_t n = d.n, m = d.m;
    const Tensor A = M.slice(1, 0, n);
    const Tensor offset = M.slice(1, n, n + 1).reshape(Shape{n});
    const LinearSys flow = m > 0 ? LinearSys(A, M.slice(1, n + 1, n + 1 + m)) : LinearSys(A);
    return Location(name, std::move(invariant), std::move(out), flow, offset);
}

/// The leaves of the tree over all points.
std::vector<Leaf> aux_leaves(const Points &P, const Vec &noise, const HybridClusters &c,
                             const alg::HybridIdentify &alg) {
    Tree tree(P, noise, int(c.models.shape()[0]), alg);
    Select all(P.x.size());
    std::iota(all.begin(), all.end(), std::size_t(0));
    tree.grow(all, {}, alg.depth);
    return std::move(tree.leaves);
}

/// The location of every mode with its transitions.
std::vector<Location> aux_locations(const HybridData &d, const Tensor &models,
                                    const std::vector<Mode> &modes, const std::vector<Node> &nodes,
                                    const Points &P) {
    std::vector<Location> locations;
    for (std::size_t i = 0; i < modes.size(); ++i) {
        const Mode &mode = modes[i];
        std::vector<Transition> out;
        for (const Jump &t : mode.out) {
            const LinearReset reset =
                t.reset ? LinearReset(t.reset->first, std::nullopt, t.reset->second)
                        : LinearReset(models.eye_like(d.n));
            out.emplace_back(aux_polytope(models, t.guard.ineq, t.guard.eq, P.n), reset,
                             int64_t(t.target));
        }
        locations.push_back(aux_location(d, models, mode.dynamics, "loc" + std::to_string(i + 1),
                                         aux_polytope(models, nodes[mode.node].poly, {}, P.n),
                                         std::move(out)));
    }
    return locations;
}

} // namespace


// ===========================================  MAIN  =========================================== //

HybridAutomaton priv_hybrid_tree_automaton(const HybridData &d, const HybridClusters &c,
                                           const alg::HybridIdentify &alg) {
    // 1. the points with their clusters, and the noise of the data
    const Points P = aux_points(d, priv_filled_labels(d, c.labels));
    const Vec noise = aux_noise(d, P, c.models);

    // 2. the tree of hyperplanes
    std::vector<Leaf> leaves = aux_leaves(P, noise, c, alg);

    // 3. the leaves, their modes and transitions
    std::vector<Node> nodes = aux_nodes(std::move(leaves), P.n);
    std::vector<Mode> modes = aux_modes(nodes, P, noise, int(c.models.shape()[0]));
    aux_transitions(modes, nodes, P, c.models);

    // 4. the locations
    return {"identified", aux_locations(d, c.models, modes, nodes, P)};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
