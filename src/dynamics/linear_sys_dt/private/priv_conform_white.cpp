// priv_conform_white - one program of conformance synthesis: a linear or a quadratic program
//
// The generators of R0 and U' are scaled by alpha >= 0 and their centers moved by dc, so that the
// deviation of every measurement y(k) from the nominal output lies in the reachable output set
// Q_k dc + G_k diag(alpha) [-1, 1]^g (task "reg"), or so that the set holds a point whose entry of
// the true class is the largest (task "class"). Two encodings of the containment: "gen" writes
// every point as G_k beta with |beta| <= alpha; "half" bounds the support of the set along the
// facet normals of G_k [2]; "auto" takes "half" when every set is full-dimensional. The cost is
// the interval norm sum_k w_k sum |G_k| alpha [1], with random rotations, or half the Frobenius
// norm sum_k w_k sum_l |P^(1/2) G_k e_l|^2 alpha_l^2, exactly by the primal active-set method [3].
// Many rows: row generation. On torch the cost carries the gradient of the optimal value
// (envelope theorem: that of the Lagrangian).
//
// Syntax:
//           ConformSolved r = priv_conform_solve(data, alg, run, gradient);
//
// Inputs:
//           data - the generators of the output sets and the deviations of the test cases
//           alg - the options: task, constraints, cost, weights, P, robustness
//           run - the rows that stay, the earlier cost and the test cases that are constrained
//           gradient - whether the cost carries the gradient of the optimal value
//
// Outputs:
//           r - the factors alpha and center moves dc of the conformant sets, their cost, and the
//               test cases on the boundary
//
// See also: conform, priv_conform_setup, priv_conform_strategies
//
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.
//    [2] S. B. Liu, M. Althoff. "Reachset conformance of forward dynamic models for the formal
//        analysis of robots", IROS 2018, pp. 370-376.
//    [3] J. Nocedal, S. J. Wright. "Numerical Optimization", 2nd ed., Springer, 2006.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Laura Luetzow, Matthias Althoff
// CORA: contDynamics/@contDynamics/private/priv_conform_white.m
// CORA: contDynamics/@contDynamics/private/priv_conform_whiteCon.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/conform_white.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/milinprog.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/linear_sys_dt/private/priv.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();


// Sizes and Normals -------------------------------------------------------------------------------

/// The sizes of the program and its data on the host: M test cases of S samples, K time points,
/// p outputs, g generator columns of Mg groups, n_a factors alpha and n_c center moves.
struct Sizes {
    int64_t M, S, K, p, g, Mg, eta_x, eta_u, n_a, n_c;
    std::vector<double> G, Q, dev, nom;
    /// The factor alpha that scales generator column l of G_k.
    int64_t alpha(int64_t l) const { return l < eta_x ? l : eta_x + (l - eta_x) % eta_u; }
    /// The columns of G_k: those of R0 and of the inputs up to step k.
    int64_t columns(int64_t k) const { return eta_x + (k + 1) * eta_u; }
    int64_t group(int64_t m) const { return Mg == 1 ? 0 : m; }
    double G_at(int64_t mg, int64_t k, int64_t i, int64_t l) const {
        return G[std::size_t(((mg * K + k) * p + i) * g + l)];
    }
    double Q_at(int64_t mg, int64_t k, int64_t i, int64_t c) const {
        return Q[std::size_t(((mg * K + k) * p + i) * n_c + c)];
    }
    // the deviations and the nominal outputs
    double dev_at(int64_t m, int64_t s, int64_t k, int64_t i) const {
        return dev[std::size_t(((m * S + s) * K + k) * p + i)];
    }
    double nom_at(int64_t m, int64_t k, int64_t i) const {
        return nom[std::size_t((m * K + k) * p + i)];
    }
};

Sizes aux_sizes(const ConformData &d) {
    Sizes z{};
    z.M = d.deviations.shape()[0];
    z.S = d.deviations.shape()[1];
    z.K = d.G.shape()[1];
    z.p = d.G.shape()[2];
    z.g = d.G.shape()[3];
    z.Mg = d.G.shape()[0];
    // the factors and the moves, then the data on the host
    z.eta_x = d.eta_x;
    z.eta_u = d.eta_u;
    z.n_a = z.eta_x + z.eta_u;
    z.n_c = d.Q ? d.Q->shape()[3] : 0;
    z.G = d.G.data();
    if (d.Q) {
        z.Q = d.Q->data();
    }
    z.dev = d.deviations.data();
    z.nom = d.nominal.data();
    return z;
}

/// The normals of the facets of the output set of group mg at time point k, both signs, as rows
/// (h, p); none if the set is not full-dimensional.
std::optional<Tensor> aux_normals(const ConformData &d, int64_t mg, int64_t k) {
    const Tensor Gk = d.G.slice(0, mg, mg + 1).slice(1, k, k + 1).squeeze(0).squeeze(0); // (p, g)
    const int64_t p = Gk.shape()[0];
    if (p == 1) {
        return Gk.like(Gk, {1.0, -1.0}, {2, 1});
    }
    // the nonzero generators as rows of a zonotope at the origin
    const std::vector<double> host = Gk.data();
    std::vector<int64_t> keep;
    for (int64_t l = 0; l < Gk.shape()[1]; ++l) {
        bool zero = true;
        for (int64_t i = 0; i < p; ++i) {
            zero = zero && host[std::size_t(i * Gk.shape()[1] + l)] == 0;
        }
        if (!zero) {
            keep.push_back(l);
        }
    }
    if (int64_t(keep.size()) < p) {
        return std::nullopt;
    }
    const Tensor rows = Gk.take(keep, 1).matrix_transpose();
    if (rows.detach().matrix_rank() < p) {
        return std::nullopt;
    }
    const Tensor N = priv_zonotope_facet_normals(Zonotope(Gk.zeros_like(Shape{p}), rows));
    return Tensor::concat({N, N.negative()}, 0);
}

/// The true classes of a measurement: the outputs whose label y = deviation + nominal is 1.
std::vector<int64_t> aux_classes(const Sizes &z, int64_t m, int64_t s, int64_t k) {
    std::vector<int64_t> classes;
    for (int64_t i = 0; i < z.p; ++i) {
        const double y = z.dev_at(m, s, k, i) + z.nom_at(m, k, i);
        if (!std::isnan(y) && y > 0.5) {
            classes.push_back(i);
        }
    }
    return classes;
}


// The Programs ------------------------------------------------------------------------------------

/// The layout of a program: its kind, the next free variable, the first variable of every block of
/// beta, the rows of "half" (group, time point, normal), the test case behind every row of the
/// encoding, and the facet normals [mg][k].
struct Layout {
    std::string kind;
    int64_t next = 0;
    std::vector<int64_t> beta_start;
    std::vector<std::array<int64_t, 3>> half_rows;
    std::vector<int64_t> owner;
    std::vector<int64_t> eq_owner; ///< the test case of every equality of "gen"
    std::vector<std::vector<Tensor>> normals;
    std::vector<std::size_t> measured; ///< the rows of "class" that read a measurement
};

/// A new block of `size` variables; returns its first variable.
int64_t aux_block(Layout &L, int64_t size) {
    const int64_t first = L.next;
    L.next += size;
    return first;
}

/// The rows of a program and their bounds; the rows are padded to the variables at the end.
struct Rows {
    std::vector<std::vector<double>> A;
    std::vector<double> b;
    void add(std::vector<double> row, double bound) {
        A.push_back(std::move(row));
        b.push_back(bound);
    }
};

/// The "gen" program: a block beta per measurement (and true class), |beta| <= alpha, and the
/// measurement written by it ("reg": equal; "class": the class entry the largest).
void aux_generator_program(const Sizes &z, const ConformRun &run, const std::string &task,
                           Layout &L, Rows &ineq, Rows &eq, double rob) {
    std::vector<std::array<int64_t, 5>> blocks; // m, s, k, class, first variable
    for (int64_t m = 0; m < z.M; ++m) {
        for (int64_t s = 0; s < z.S && run.constrained[std::size_t(m)]; ++s) {
            for (int64_t k = 0; k < z.K; ++k) {
                if (task == "reg") {
                    blocks.push_back({m, s, k, -1, aux_block(L, z.columns(k))});
                } else {
                    for (const int64_t i : aux_classes(z, m, s, k)) {
                        blocks.push_back({m, s, k, i, aux_block(L, z.columns(k))});
                    }
                }
            }
        }
    }
    for (const auto &blk : blocks) {
        L.beta_start.push_back(blk[4]);
    }
    // |beta_l| <= alpha of its generator: beta - alpha <= -rob, -beta - alpha <= -rob
    for (const auto &[m, s, k, cls, first] : blocks) {
        for (int64_t l = 0; l < z.columns(k); ++l) {
            for (const double sign : {1.0, -1.0}) {
                std::vector<double> row(std::size_t(first + z.columns(k)), 0.0);
                row[std::size_t(first + l)] = sign;
                row[std::size_t(z.alpha(l))] = -1.0;
                ineq.add(std::move(row), -rob);
                L.owner.push_back(m);
            }
        }
    }
    // the measurements: G_k beta + Q_k dc = y - y_nom, or the rows of the classes
    for (const auto &[m, s, k, cls, first] : blocks) {
        const int64_t mg = z.group(m);
        const auto lin = [&](int64_t i, std::vector<double> &row, double sign) {
            for (int64_t l = 0; l < z.columns(k); ++l) {
                row[std::size_t(first + l)] += sign * z.G_at(mg, k, i, l);
            }
            for (int64_t c = 0; c < z.n_c; ++c) {
                row[std::size_t(z.n_a + c)] += sign * z.Q_at(mg, k, i, c);
            }
        };
        for (int64_t i = 0; i < z.p; ++i) {
            std::vector<double> row(std::size_t(first + z.columns(k)), 0.0);
            if (task == "reg") {
                const double d = z.dev_at(m, s, k, i);
                if (std::isnan(d)) {
                    continue;
                }
                lin(i, row, 1.0);
                eq.add(std::move(row), d);
                L.eq_owner.push_back(m);
                continue;
            }
            // class: (y_nom + Q dc + G beta) of the class >= that of i
            if (i == cls) {
                continue;
            }
            lin(cls, row, -1.0);
            lin(i, row, 1.0);
            ineq.add(std::move(row), z.nom_at(m, k, cls) - z.nom_at(m, k, i) - rob);
            L.owner.push_back(m);
            L.measured.push_back(L.owner.size() - 1);
        }
    }
}

/// The support of the set of group mg at time point k along the normal r of N, minus nu Q_k at
/// the centers, as the coefficients of a row on [alpha, dc].
std::vector<double> aux_support(const Sizes &z, const std::vector<double> &N, int64_t r, int64_t mg,
                                int64_t k) {
    std::vector<double> row(std::size_t(z.n_a + z.n_c), 0.0);
    for (int64_t l = 0; l < z.columns(k); ++l) {
        double proj = 0;
        for (int64_t i = 0; i < z.p; ++i) {
            proj += N[std::size_t(r * z.p + i)] * z.G_at(mg, k, i, l);
        }
        row[std::size_t(z.alpha(l))] -= std::abs(proj);
    }
    for (int64_t c = 0; c < z.n_c; ++c) {
        for (int64_t i = 0; i < z.p; ++i) {
            row[std::size_t(z.n_a + c)] -= N[std::size_t(r * z.p + i)] * z.Q_at(mg, k, i, c);
        }
    }
    return row;
}


// The Classes -------------------------------------------------------------------------------------

/// The "half" rows of a class: a point z of the measurement inside the set (one row per normal)
/// whose entry of the class cls is the largest.
void aux_class_rows(const Sizes &z, const std::vector<double> &N, int64_t h, int64_t m, int64_t k,
                    int64_t cls, Layout &L, Rows &ineq, double rob) {
    const int64_t mg = z.group(m), first = aux_block(L, z.p);
    for (int64_t r = 0; r < h; ++r) {
        std::vector<double> row = aux_support(z, N, r, mg, k);
        row.resize(std::size_t(first + z.p), 0.0);
        double rhs = -rob;
        for (int64_t i = 0; i < z.p; ++i) {
            row[std::size_t(first + i)] = N[std::size_t(r * z.p + i)];
            rhs += N[std::size_t(r * z.p + i)] * z.nom_at(m, k, i);
        }
        ineq.add(std::move(row), rhs);
        L.owner.push_back(m);
    }
    // the class cls leads every other entry of z by the robustness
    for (int64_t i = 0; i < z.p; ++i) {
        if (i == cls) {
            continue;
        }
        std::vector<double> row(std::size_t(first + z.p), 0.0);
        row[std::size_t(first + i)] = 1.0;
        row[std::size_t(first + cls)] = -1.0;
        ineq.add(std::move(row), -rob);
        L.owner.push_back(m);
    }
}


// The Facets --------------------------------------------------------------------------------------

/// The "half" program: one row per facet normal nu and time point, -sum |nu G_k| alpha - nu Q_k dc
/// <= -max nu (y - y_nom) - rob ("reg"), or the rows of every true class ("class").
void aux_halfspace_program(const Sizes &z, const ConformRun &run, const std::string &task,
                           Layout &L, Rows &ineq, double rob) {
    for (int64_t mg = 0; mg < z.Mg; ++mg) {
        for (int64_t k = 0; k < z.K; ++k) {
            const Tensor &normals = L.normals[std::size_t(mg)][std::size_t(k)];
            const std::vector<double> N = normals.data();
            const int64_t h = normals.shape()[0];
            for (int64_t m = 0; m < z.M && task == "class"; ++m) {
                if (z.group(m) != mg || !run.constrained[std::size_t(m)]) {
                    continue;
                }
                for (int64_t s = 0; s < z.S; ++s) {
                    for (const int64_t cls : aux_classes(z, m, s, k)) {
                        aux_class_rows(z, N, h, m, k, cls, L, ineq, rob);
                    }
                }
            }
            for (int64_t r = 0; r < h && task == "reg"; ++r) {
                // the largest projection of the measured deviations onto nu, and its test case
                double most = -kInf;
                int64_t who = -1;
                for (int64_t m = 0; m < z.M; ++m) {
                    if (z.group(m) != mg || !run.constrained[std::size_t(m)]) {
                        continue;
                    }
                    for (int64_t s = 0; s < z.S; ++s) {
                        double proj = 0;
                        for (int64_t i = 0; i < z.p; ++i) {
                            proj += N[std::size_t(r * z.p + i)] * z.dev_at(m, s, k, i);
                        }
                        if (!std::isnan(proj) && proj > most) {
                            most = proj;
                            who = m;
                        }
                    }
                }
                // the row of the facet, owned by that test case
                if (who < 0) {
                    continue;
                }
                ineq.add(aux_support(z, N, r, mg, k), -most - rob);
                L.half_rows.push_back({mg, k, r});
                L.owner.push_back(who);
            }
        }
    }
}


// The Costs ---------------------------------------------------------------------------------------

/// The columns (g) summed into their factors (n_a): those of the inputs over the time points.
Tensor aux_fold(const Tensor &per_column, const Sizes &z) {
    Tensor cost = per_column.slice(0, 0, z.eta_x);
    if (z.eta_u > 0) {
        cost = Tensor::concat(
            {cost, per_column.slice(0, z.eta_x, z.g).reshape(Shape{z.K, z.eta_u}).sum(0)}, 0);
    }
    return cost;
}

/// `count` random orthonormal bases stacked (count p, p), by Gram-Schmidt on normal vectors, from
/// the seed.
Tensor aux_rotations(const Tensor &like, int64_t p, int count, int seed) {
    Rng rng(static_cast<uint64_t>(seed));
    std::vector<double> R;
    for (int r = 0; r < count; ++r) {
        std::vector<std::vector<double>> basis;
        while (int64_t(basis.size()) < p) {
            // a normal vector, orthogonalized against the basis so far
            std::vector<double> v(static_cast<std::size_t>(p));
            rng.normal(v.data(), v.size(), 1.0);
            for (const std::vector<double> &b : basis) {
                double dot = 0;
                for (int64_t i = 0; i < p; ++i) {
                    dot += b[std::size_t(i)] * v[std::size_t(i)];
                }
                for (int64_t i = 0; i < p; ++i) {
                    v[std::size_t(i)] -= dot * b[std::size_t(i)];
                }
            }
            double norm = 0;
            for (const double x : v) {
                norm += x * x;
            }
            if (std::sqrt(norm) < numerics::kFacetNormal) {
                continue;
            }
            for (double &x : v) {
                x /= std::sqrt(norm);
            }
            basis.push_back(v);
        }
        // the rows of the block: the basis vectors as columns, as CORA's M
        for (int64_t i = 0; i < p; ++i) {
            for (int64_t j = 0; j < p; ++j) {
                R.push_back(basis[std::size_t(j)][std::size_t(i)]);
            }
        }
    }
    return Tensor::like(like, R, {int64_t(count) * p, p});
}

/// The cost of every factor (n_a) over the groups that `costed` marks: the weighted interval norm
/// with its rotations, or the coefficients h of the "frob" cost sum h alpha^2.
Tensor aux_cost(const ConformData &d, const Sizes &z, const alg::ConformWhite &alg,
                const ConformRun &run) {
    std::vector<double> w(std::size_t(z.K), 1.0);
    if (!alg.weights.empty()) {
        std::copy_n(alg.weights.begin(), z.K, w.begin());
    }
    std::vector<int64_t> groups;
    for (int64_t mg = 0; mg < z.Mg; ++mg) {
        if (z.Mg == 1 || run.costed[std::size_t(mg)]) {
            groups.push_back(mg);
        }
    }
    const Tensor G = d.G.take(groups, 0); // (groups, K, p, g)
    const Tensor weights = Tensor::like(d.G, w, {1, z.K, 1, 1});
    Tensor per_column;
    if (alg.cost == "frob") {
        // the columns weighted by P: g' P g / 2 (CORA's quadprog minimizes x' H x / 2)
        const Tensor P = alg.P.empty() ? d.G.eye_like(z.p) : Tensor::like(d.G, alg.P, {z.p, z.p});
        per_column = G.multiply(P.matmul(G)).multiply(weights).sum(2).sum(1).sum(0) * 0.5;
    } else {
        per_column = G.abs().multiply(weights).sum(2).sum(1).sum(0);
        if (alg.num_rotations > 0) {
            const Tensor R = aux_rotations(d.G, z.p, alg.num_rotations, alg.seed);
            per_column = per_column + R.matmul(G).abs().multiply(weights).sum(2).sum(1).sum(0);
        }
    }
    return aux_fold(per_column, z);
}


// The Gradient ------------------------------------------------------------------------------------

/// The equality rows of "gen" in the Lagrangian: mu' (G_k beta + Q_k dc - deviation), mu zero
/// where nothing is measured.
Tensor aux_lagrangian_gen(const ConformData &d, const Sizes &z, const ConformRun &run,
                          const Layout &L, const LinProgResult &res, const Tensor &dev,
                          const Tensor &shift) {
    std::vector<double> beta(std::size_t(z.M * z.S * z.K * z.g), 0.0);
    std::vector<double> mu(std::size_t(z.M * z.S * z.K * z.p), 0.0);
    std::size_t block = 0, eq = 0;
    for (int64_t m = 0; m < z.M; ++m) {
        for (int64_t s = 0; s < z.S && run.constrained[std::size_t(m)]; ++s) {
            for (int64_t k = 0; k < z.K; ++k, ++block) {
                const std::size_t base = std::size_t(((m * z.S + s) * z.K + k));
                for (int64_t l = 0; l < z.columns(k); ++l) {
                    beta[base * z.g + l] = res.x[std::size_t(L.beta_start[block] + l)];
                }
                for (int64_t i = 0; i < z.p; ++i) {
                    if (!std::isnan(z.dev_at(m, s, k, i))) {
                        mu[base * z.p + i] = res.dual_eq[eq++];
                    }
                }
            }
        }
    }
    // mu'(G beta + Q dc - (y - y_nom)) on the device
    const Tensor B = Tensor::like(d.G, beta, {z.M, z.S, z.K, z.g, 1});
    const Tensor Mu = Tensor::like(d.G, mu, {z.M, z.S, z.K, z.p});
    Tensor residual = d.G.expand_dims(1).matmul(B).squeeze(-1) - dev;
    if (z.n_c > 0) {
        residual = residual + shift.expand_dims(1);
    }
    return Mu.multiply(residual).sum();
}

/// The part of the Lagrangian at the optimum that depends on the data (CORA.cpp only: the
/// gradient of the optimal cost); the constant bounds of the variables drop out.
Tensor aux_lagrangian(const ConformData &d, const Sizes &z, const ConformRun &run, const Layout &L,
                      const LinProgResult &res, const Tensor &alpha, const Tensor &dc, double rob) {
    const Tensor dev =
        Tensor::where(d.deviations.detach().isnan(), d.deviations.zeros_like(), d.deviations);
    Tensor shift; // the moves of the nominal outputs (Mg, K, p)
    if (z.n_c > 0) {
        shift = d.Q->matmul(dc.reshape(Shape{z.n_c, 1})).squeeze(-1);
    }
    if (L.kind == "gen") {
        return aux_lagrangian_gen(d, z, run, L, res, dev, shift);
    }
    // the rows of the facets: lambda' (-|N G_k| alpha - N Q_k dc + max N deviation + rob)
    std::vector<int64_t> cols;
    cols.reserve(std::size_t(z.g));
    for (int64_t l = 0; l < z.g; ++l) {
        cols.push_back(z.alpha(l));
    }
    const Tensor scale = alpha.take(cols, 0);
    Tensor value = d.G.zeros_like(Shape{});
    for (std::size_t row = 0; row < L.half_rows.size(); ++row) {
        const auto [mg, k, r] = L.half_rows[row];
        const double lambda = res.dual_ineq[row];
        if (lambda == 0) {
            continue;
        }
        const Tensor nu = L.normals[std::size_t(mg)][std::size_t(k)].slice(0, r, r + 1); // (1,p)
        const Tensor Gk = d.G.slice(0, mg, mg + 1).slice(1, k, k + 1).squeeze(0).squeeze(0);
        // the measurement that sets the row: its largest projection over the samples
        const int64_t m = L.owner[row];
        const Tensor devm = dev.slice(0, m, m + 1).slice(2, k, k + 1).reshape(Shape{z.S, z.p});
        const Tensor nan = d.deviations.detach()
                               .slice(0, m, m + 1)
                               .slice(2, k, k + 1)
                               .reshape(Shape{z.S, z.p})
                               .isnan()
                               .any(1, true);
        const Tensor proj = Tensor::where(nan, nan.full_like(nan.shape(), -kInf),
                                          devm.matmul(nu.matrix_transpose()));
        Tensor term = proj.max() - nu.matmul(Gk).abs().squeeze(0).multiply(scale).sum() + rob;
        if (z.n_c > 0) {
            term = term -
                   nu.matmul(shift.slice(0, mg, mg + 1).slice(1, k, k + 1).reshape(Shape{z.p, 1}))
                       .sum();
        }
        value = value + term * lambda;
    }
    return value;
}


// Row Generation ----------------------------------------------------------------------------------

/// linprog of lp by row generation: a working set of the inequalities, the most violated added
/// (4 n + 20 at a time) until none is; the rows left out have zero multipliers. Few rows, or a
/// relaxation not bounded (a variable without lower bound, a negative cost): linprog whole.
LinProgResult aux_linprog(const LinProg &lp) {
    const std::size_t n = std::size_t(lp.n), mi = lp.bineq.size();
    bool bounded = !lp.lb.empty();
    for (std::size_t j = 0; j < n && bounded; ++j) {
        bounded = std::isfinite(lp.lb[j]) && lp.f[j] >= 0;
    }
    const std::size_t batch = 4 * n + 20;
    if (!bounded || mi <= 2 * batch) {
        return linprog(lp, false);
    }
    std::vector<char> in(mi, 0);
    LinProg sub = lp;
    std::vector<std::size_t> rows;
    for (int it = 0; it < 1000; ++it) {
        sub.Aineq.clear();
        sub.bineq.clear();
        for (const std::size_t r : rows) {
            sub.Aineq.insert(sub.Aineq.end(), lp.Aineq.begin() + long(r * n),
                             lp.Aineq.begin() + long((r + 1) * n));
            sub.bineq.push_back(lp.bineq[r]);
        }
        LinProgResult res = linprog(sub, false);
        if (res.status != LinProgResult::Status::optimal) {
            // infeasible already on the working set; anything else: the whole program
            if (res.status == LinProgResult::Status::infeasible) {
                return res;
            }
            return linprog(lp, false);
        }
        // the violated rows, most violated first
        std::vector<std::pair<double, std::size_t>> violated;
        for (std::size_t r = 0; r < mi; ++r) {
            if (in[r]) {
                continue;
            }
            double v = -lp.bineq[r];
            for (std::size_t j = 0; j < n; ++j) {
                v += lp.Aineq[r * n + j] * res.x[j];
            }
            if (v > numerics::kRowViolation * (1.0 + std::abs(lp.bineq[r]))) {
                violated.emplace_back(-v, r);
            }
        }
        if (violated.empty()) {
            // the multipliers of the whole program
            std::vector<double> dual(mi, 0.0);
            for (std::size_t i = 0; i < rows.size(); ++i) {
                dual[rows[i]] = res.dual_ineq[i];
            }
            res.dual_ineq = std::move(dual);
            return res;
        }
        const std::size_t take = std::min(batch, violated.size());
        std::partial_sort(violated.begin(), violated.begin() + long(take), violated.end());
        for (std::size_t i = 0; i < take; ++i) {
            in[violated[i].second] = 1;
            rows.push_back(violated[i].second);
        }
    }
    return linprog(lp, false);
}


// The Active Set ----------------------------------------------------------------------------------

/// A constraint a' x <= b (or = b), from the inequality ineq of the program (or mi), the equality
/// eq (or me), or a bound (both mi and me).
struct Constraint {
    std::vector<double> a;
    double b;
    std::size_t ineq, eq;
};

/// Every constraint of lp: the inequalities, the equalities, then the finite bounds.
std::vector<Constraint> aux_constraints(const LinProg &lp) {
    const std::size_t n = std::size_t(lp.n), mi = lp.bineq.size(), me = lp.beq.size();
    std::vector<Constraint> all;
    all.reserve(mi + me + 2 * n);
    for (std::size_t r = 0; r < mi; ++r) {
        all.push_back({std::vector<double>(lp.Aineq.begin() + long(r * n),
                                           lp.Aineq.begin() + long((r + 1) * n)),
                       lp.bineq[r], r, me});
    }
    for (std::size_t r = 0; r < me; ++r) {
        all.push_back(
            {std::vector<double>(lp.Aeq.begin() + long(r * n), lp.Aeq.begin() + long((r + 1) * n)),
             lp.beq[r], mi, r});
    }
    // the bounds, a row each
    for (std::size_t j = 0; j < n; ++j) {
        for (const double sign : {-1.0, 1.0}) {
            const double bound =
                sign < 0 ? (lp.lb.empty() ? -kInf : -lp.lb[j]) : (lp.ub.empty() ? kInf : lp.ub[j]);
            if (!std::isfinite(bound)) {
                continue;
            }
            std::vector<double> e(n, 0.0);
            e[j] = sign;
            all.push_back({std::move(e), bound, mi, me});
        }
    }
    return all;
}

/// Whether the row a is independent of the orthonormal rows Q (then appended to them).
bool aux_independent(std::vector<std::vector<double>> &Q, std::vector<double> a) {
    double norm0 = 0;
    for (const double v : a) {
        norm0 += v * v;
    }
    // Gram-Schmidt, twice for accuracy
    for (int pass = 0; pass < 2; ++pass) {
        for (const std::vector<double> &q : Q) {
            double dot = 0;
            for (std::size_t j = 0; j < a.size(); ++j) {
                dot += q[j] * a[j];
            }
            for (std::size_t j = 0; j < a.size(); ++j) {
                a[j] -= dot * q[j];
            }
        }
    }
    double norm = 0;
    for (const double v : a) {
        norm += v * v;
    }
    if (norm <= numerics::kIndependentRow * numerics::kIndependentRow * norm0 || norm == 0) {
        return false;
    }
    for (double &v : a) {
        v /= std::sqrt(norm);
    }
    Q.push_back(std::move(a));
    return true;
}

/// min sum h alpha^2 over lp exactly by the primal active-set method [3, Alg. 16.3] from the
/// feasible x of res; on success res holds the solution and the multipliers of the working set
/// (its rows independent: the nearest blocking row enters, the most negative multiplier leaves).
bool aux_active_set(const Tensor &like, const LinProg &lp, const std::vector<double> &h,
                    int64_t n_a, LinProgResult &res) {
    const int64_t n = lp.n;
    const std::size_t mi = lp.bineq.size(), me = lp.beq.size();
    const std::vector<Constraint> all = aux_constraints(lp);
    std::vector<double> x = res.x;
    const auto slack = [&](const Constraint &c) {
        double v = c.b;
        for (int64_t j = 0; j < n; ++j) {
            v -= c.a[std::size_t(j)] * x[std::size_t(j)];
        }
        return v;
    };
    // the first working set: the equalities, then the rows met, larger multipliers first
    std::vector<std::size_t> order, W;
    for (std::size_t r = 0; r < all.size(); ++r) {
        if (all[r].eq < me || slack(all[r]) <= numerics::kActiveRow * (1.0 + std::abs(all[r].b))) {
            order.push_back(r);
        }
    }
    const auto dual = [&](std::size_t r) {
        if (all[r].eq < me) {
            return kInf;
        }
        return all[r].ineq < mi && !res.dual_ineq.empty() ? res.dual_ineq[all[r].ineq] : 0.0;
    };
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) { return dual(a) > dual(b); });
    // its independent rows, by Gram-Schmidt
    std::vector<std::vector<double>> Q;
    for (const std::size_t r : order) {
        if (aux_independent(Q, all[r].a)) {
            W.push_back(r);
        }
    }
    std::vector<char> in(all.size(), 0);
    for (const std::size_t r : W) {
        in[r] = 1;
    }
    const int iterations = int(10 * (all.size() + std::size_t(n)) + 100);
    for (int it = 0; it < iterations; ++it) {
        // the step p of the KKT system [2H A'; A 0] [p; mu] = [-2 H x; b - A x] of the working set
        const int64_t k = int64_t(W.size()), N = n + k;
        std::vector<double> K(std::size_t(N * N), 0.0), rhs(std::size_t(N), 0.0);
        for (int64_t a = 0; a < n_a; ++a) {
            K[std::size_t(a * N + a)] = 2 * h[std::size_t(a)];
            rhs[std::size_t(a)] = -2 * h[std::size_t(a)] * x[std::size_t(a)];
        }
        for (int64_t r = 0; r < k; ++r) {
            const Constraint &c = all[W[std::size_t(r)]];
            for (int64_t j = 0; j < n; ++j) {
                K[std::size_t((n + r) * N + j)] = c.a[std::size_t(j)];
                K[std::size_t(j * N + n + r)] = c.a[std::size_t(j)];
            }
            rhs[std::size_t(n + r)] = slack(c);
        }
        // the minimum-norm solution: the curvature is zero beyond the factors
        const Tensor T = Tensor::like(like, K, {N, N});
        const std::vector<double> z = T.pinv().matmul(Tensor::like(like, rhs, {N, 1})).data();
        double step = 0, size = 1;
        for (int64_t j = 0; j < n; ++j) {
            step = std::max(step, std::abs(z[std::size_t(j)]));
            size = std::max(size, std::abs(x[std::size_t(j)]));
        }
        if (step <= numerics::kActiveStep * size) {
            // the optimum on the working set (the step corrects rounding); a negative multiplier?
            for (int64_t j = 0; j < n; ++j) {
                x[std::size_t(j)] += z[std::size_t(j)];
            }
            double worst = -numerics::kActiveMultiplier;
            std::ptrdiff_t leave = -1;
            for (int64_t r = 0; r < k; ++r) {
                if (all[W[std::size_t(r)]].eq >= me && z[std::size_t(n + r)] < worst) {
                    worst = z[std::size_t(n + r)];
                    leave = std::ptrdiff_t(r);
                }
            }
            if (leave < 0) {
                // the solution and the multipliers of the rows of the program
                res.x = x;
                res.dual_ineq.assign(mi, 0.0);
                res.dual_eq.assign(me, 0.0);
                for (int64_t r = 0; r < k; ++r) {
                    const Constraint &c = all[W[std::size_t(r)]];
                    if (c.ineq < mi) {
                        res.dual_ineq[c.ineq] = z[std::size_t(n + r)];
                    }
                    if (c.eq < me) {
                        res.dual_eq[c.eq] = z[std::size_t(n + r)];
                    }
                }
                return true;
            }
            // that row leaves
            in[W[std::size_t(leave)]] = 0;
            W.erase(W.begin() + leave);
            continue;
        }
        // the rows the step heads into, with the fraction of the step that reaches them
        std::vector<std::pair<double, std::size_t>> blocking;
        for (std::size_t r = 0; r < all.size(); ++r) {
            if (in[r] || all[r].eq < me) {
                continue;
            }
            double ap = 0, norm = 0;
            for (int64_t j = 0; j < n; ++j) {
                ap += all[r].a[std::size_t(j)] * z[std::size_t(j)];
                norm += std::abs(all[r].a[std::size_t(j)]);
            }
            if (ap <= numerics::kActiveStep * norm * step) {
                continue;
            }
            const double reach = std::max(slack(all[r]), 0.0) / ap;
            if (reach < 1) {
                blocking.emplace_back(reach, r);
            }
        }
        // the nearest independent of the working set enters; the step stops there
        std::sort(blocking.begin(), blocking.end());
        Q.clear();
        for (const std::size_t r : W) {
            aux_independent(Q, all[r].a);
        }
        double t = 1;
        for (const auto &[reach, r] : blocking) {
            if (aux_independent(Q, all[r].a)) {
                t = reach;
                in[r] = 1;
                W.push_back(r);
                break;
            }
        }
        for (int64_t j = 0; j < n; ++j) {
            x[std::size_t(j)] += t * z[std::size_t(j)];
        }
    }
    return false;
}


// The Quadratic Program ---------------------------------------------------------------------------

/// The "frob" program: from a vertex of the cost linearized at alpha = 1, the active-set method to
/// the optimum; fval the cost at the result.
LinProgResult aux_quadratic(const Tensor &like, LinProg lp, const std::vector<double> &h,
                            int64_t n_a, double &fval) {
    // the start: a vertex of the cost linearized at alpha = 1
    lp.f.assign(std::size_t(lp.n), 0.0);
    for (int64_t a = 0; a < n_a; ++a) {
        lp.f[std::size_t(a)] = 2 * h[std::size_t(a)];
    }
    LinProgResult res = aux_linprog(lp);
    if (res.status != LinProgResult::Status::optimal) {
        return res;
    }
    if (!aux_active_set(like, lp, h, n_a, res)) {
        CORA_FAIL(Error::not_converged,
                  "the active-set method of the \"frob\" cost did not converge");
    }
    fval = 0;
    for (int64_t a = 0; a < n_a; ++a) {
        fval += h[std::size_t(a)] * res.x[std::size_t(a)] * res.x[std::size_t(a)];
    }
    res.fval = fval;
    return res;
}


// The Encoding ------------------------------------------------------------------------------------

/// The encoding of the program: "auto" takes the facets if every output set is full-dimensional.
Layout aux_layout(const ConformData &d, const Sizes &z, const std::string &constraints) {
    Layout L;
    L.kind = constraints;
    L.next = z.n_a + z.n_c;
    if (L.kind == "gen") {
        return L;
    }
    // the facet normals of every output set; none ends at "gen"
    L.normals.assign(std::size_t(z.Mg), {});
    for (int64_t mg = 0; mg < z.Mg; ++mg) {
        for (int64_t k = 0; k < z.K; ++k) {
            std::optional<Tensor> N = aux_normals(d, mg, k);
            if (!N && L.kind == "half") {
                CORA_FAIL(Error::not_supported,
                          "the output set at step " + std::to_string(k) +
                              " is not full-dimensional; use constraints = 'gen'");
            }
            if (!N) {
                L.kind = "gen";
                L.normals.clear();
                return L;
            }
            L.normals[std::size_t(mg)].push_back(*N);
        }
    }
    L.kind = "half";
    return L;
}

/// The rows into the dense program (padded to its variables), and the bounds of the variables:
/// alpha in [lb or a_min, a_max], dc in [-cp_lim, cp_lim], the rest free.
LinProg aux_program(const Sizes &z, const ConformRun &run, const alg::ConformWhite &alg,
                    const Layout &L, Rows &ineq, Rows &eq) {
    LinProg lp;
    lp.n = int(L.next);
    for (std::vector<double> &row : ineq.A) {
        row.resize(std::size_t(lp.n), 0.0);
        lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
    }
    for (std::vector<double> &row : eq.A) {
        row.resize(std::size_t(lp.n), 0.0);
        lp.Aeq.insert(lp.Aeq.end(), row.begin(), row.end());
    }
    // the bounds: alpha in [lb or a_min, a_max], dc in [-cp_lim, cp_lim]
    lp.bineq = ineq.b;
    lp.beq = eq.b;
    lp.lb.assign(std::size_t(lp.n), -kInf);
    lp.ub.assign(std::size_t(lp.n), kInf);
    for (int64_t a = 0; a < z.n_a; ++a) {
        lp.lb[std::size_t(a)] = run.lb ? (*run.lb)[std::size_t(a)] : alg.a_min;
        lp.ub[std::size_t(a)] = alg.a_max;
    }
    for (int64_t c = 0; c < z.n_c; ++c) {
        lp.lb[std::size_t(z.n_a + c)] = -alg.cp_lim;
        lp.ub[std::size_t(z.n_a + c)] = alg.cp_lim;
    }
    return lp;
}

/// The extra rows of the run on alpha (the recursion), with the robustness.
void aux_extra_rows(const Sizes &z, const ConformRun &run, Rows &ineq, double rob) {
    for (std::size_t r = 0; r < run.b.size(); ++r) {
        ineq.add(std::vector<double>(run.A.begin() + long(r * std::size_t(z.n_a)),
                                     run.A.begin() + long((r + 1) * std::size_t(z.n_a))),
                 run.b[r] - rob);
    }
}


// The program ------------------------------------------------------------------------------------

/// The program of a problem: the layout of its rows, the rows, the program, and the rows on alpha
/// of "half" without center moves (the recursion keeps them).
struct Built {
    Layout L;
    Rows ineq, eq;
    std::size_t model_rows = 0;
    LinProg lp;
    std::vector<double> A, b;
};

/// Refuses weights that miss a time point, and a P that is not (p, p).
void aux_check_options(const Sizes &z, const alg::ConformWhite &alg) {
    if (!alg.weights.empty() && int64_t(alg.weights.size()) < z.K) {
        CORA_FAIL(Error::wrong_value,
                  "weights needs one entry per time point (" + std::to_string(z.K) + ")");
    }
    if (!alg.P.empty() && int64_t(alg.P.size()) != z.p * z.p) {
        CORA_FAIL(Error::dimension_mismatch, "P must be (p, p), row-major");
    }
}

/// The rows of the encoding, then the extra rows; "frob" takes the facets where it can.
Built aux_build(const ConformData &d, const Sizes &z, const ConformRun &run,
                const alg::ConformWhite &alg) {
    Built B;
    B.L = aux_layout(d, z, alg.constraints);
    if (alg.cost == "frob" && B.L.kind == "gen" && alg.task == "reg") {
        Layout H = aux_layout(d, z, "auto");
        if (H.kind == "half") {
            B.L = std::move(H);
        }
    }
    if (B.L.kind == "gen") {
        aux_generator_program(z, run, alg.task, B.L, B.ineq, B.eq, alg.robustness);
    } else {
        aux_halfspace_program(z, run, alg.task, B.L, B.ineq, alg.robustness);
    }
    B.model_rows = B.ineq.b.size();
    aux_extra_rows(z, run, B.ineq, alg.robustness);
    // the rows on alpha of "half" without center moves (the recursion keeps them)
    if (B.L.kind == "half" && z.n_c == 0 && alg.task == "reg") {
        for (std::size_t r = 0; r < B.model_rows; ++r) {
            B.A.insert(B.A.end(), B.ineq.A[r].begin(), B.ineq.A[r].begin() + long(z.n_a));
            B.b.push_back(B.ineq.b[r] + alg.robustness);
        }
    }
    B.lp = aux_program(z, run, alg, B.L, B.ineq, B.eq);
    return B;
}

/// The cost: the cost of the data, plus the cost of the earlier batches.
Tensor aux_total_cost(const ConformData &d, const Sizes &z, const alg::ConformWhite &alg,
                      const ConformRun &run) {
    Tensor cost = aux_cost(d, z, alg, run);
    if (run.earlier_cost) {
        cost = cost + *run.earlier_cost;
    }
    return cost;
}

/// Solves the program with the cost: a linear program, or the quadratic program of "frob"; fval is
/// the optimal value.
LinProgResult aux_solve(const ConformData &d, const Sizes &z, const alg::ConformWhite &alg,
                        LinProg &lp, const Tensor &cost, double &fval) {
    const std::vector<double> c = cost.data();
    LinProgResult res;
    if (alg.cost == "frob") {
        res = aux_quadratic(d.G, lp, c, z.n_a, fval);
    } else {
        lp.f.assign(std::size_t(lp.n), 0.0);
        std::copy(c.begin(), c.end(), lp.f.begin());
        res = aux_linprog(lp);
        fval = res.fval;
    }
    return res;
}

/// The solution of the program: the factors, the center moves and the value (with the gradient of
/// the Lagrangian where asked); infinite factors and cost if there are no conformant sets. The
/// test cases on the boundary are those of the tight rows of the facets, all for "gen".
ConformSolved aux_solution(const ConformData &d, const Sizes &z, const ConformRun &run,
                           const alg::ConformWhite &alg, const Built &B, const Tensor &cost,
                           const LinProgResult &res, double fval, bool gradient) {
    ConformSolved out;
    out.A = B.A;
    out.b = B.b;
    out.fval = fval;
    out.cost = cost;
    ConformSolution &sol = out.solution;
    if (res.status != LinProgResult::Status::optimal) {
        // no conformant sets: infinite cost and factors
        sol.cost = d.G.full_like(Shape{}, kInf);
        sol.alpha = d.G.full_like(Shape{z.n_a}, kInf);
        sol.dc = d.G.zeros_like(Shape{z.n_c});
        out.fval = kInf;
        return out;
    }
    sol.feasible = true;
    sol.alpha = Tensor::like(d.G, {res.x.begin(), res.x.begin() + z.n_a}, {z.n_a});
    sol.dc = Tensor::like(d.G, {res.x.begin() + z.n_a, res.x.begin() + z.n_a + z.n_c}, {z.n_c});
    // the value, with the gradient of the Lagrangian where asked
    if (gradient && alg.task == "reg") {
        const Tensor objective = alg.cost == "frob" ? cost.multiply(sol.alpha.square()).sum()
                                                    : cost.multiply(sol.alpha).sum();
        const Tensor lagrangian =
            objective + aux_lagrangian(d, z, run, B.L, res, sol.alpha, sol.dc, alg.robustness);
        sol.cost = (lagrangian - lagrangian.detach()).reshape(Shape{}) + out.fval;
    } else {
        sol.cost = d.G.full_like(Shape{}, out.fval);
    }
    // the test cases on the boundary: those of the tight rows of the facets; all for "gen"
    const LinProg &lp = B.lp;
    std::vector<char> active(std::size_t(z.M), 0);
    for (std::size_t r = 0; r < B.model_rows && B.L.kind == "half"; ++r) {
        double slack = lp.bineq[r];
        for (int j = 0; j < lp.n; ++j) {
            slack -= lp.Aineq[r * std::size_t(lp.n) + std::size_t(j)] * res.x[std::size_t(j)];
        }
        if (slack <= numerics::kTightRow * std::max(1.0, std::abs(lp.bineq[r]))) {
            active[std::size_t(B.L.owner[r])] = 1;
        }
    }
    for (int64_t m = 0; m < z.M; ++m) {
        if (run.constrained[std::size_t(m)] && (B.L.kind == "gen" || active[std::size_t(m)])) {
            out.active.push_back(m);
        }
    }
    return out;
}


// The Outliers as Integers ------------------------------------------------------------------------

/// The program with a binary s per test case on its measurements, at most num_outliers of them 0.
MiLinProg aux_outlier_program(const Sizes &z, const Built &B, const std::vector<double> &cost,
                              int num_outliers) {
    const std::size_t n = std::size_t(B.lp.n), N = n + std::size_t(z.M);
    MiLinProg out;
    LinProg &lp = out.lp;
    lp.n = int(N);
    lp.f = cost;
    lp.f.resize(N, 0.0);
    lp.lb = B.lp.lb;
    lp.lb.resize(N, 0.0);
    lp.ub = B.lp.ub;
    lp.ub.resize(N, 1.0);
    const auto widen = [n, N](const std::vector<double> &A, std::size_t rows) {
        std::vector<double> wide(rows * N, 0.0);
        for (std::size_t i = 0; i < rows; ++i) {
            std::copy_n(A.begin() + long(i * n), n, wide.begin() + long(i * N));
        }
        return wide;
    };
    // the rows of all test cases over the wider set of variables
    lp.bineq = B.lp.bineq;
    lp.beq = B.lp.beq;
    lp.Aineq = widen(B.lp.Aineq, lp.bineq.size());
    lp.Aeq = widen(B.lp.Aeq, lp.beq.size());
    // a x (<= or =) b s for the measurements
    for (std::size_t i = 0; i < lp.beq.size(); ++i) {
        lp.Aeq[i * N + n + std::size_t(B.L.eq_owner[i])] = -lp.beq[i];
        lp.beq[i] = 0;
    }
    for (const std::size_t i : B.L.measured) {
        lp.Aineq[i * N + n + std::size_t(B.L.owner[i])] = -lp.bineq[i];
        lp.bineq[i] = 0;
    }
    // at least M - num_outliers test cases stay
    lp.Aineq.resize(lp.Aineq.size() + N, 0.0);
    for (std::size_t m = 0; m < std::size_t(z.M); ++m) {
        lp.Aineq[lp.bineq.size() * N + n + m] = -1.0;
        out.intcon.push_back(int(n + m));
    }
    lp.bineq.push_back(-double(z.M - num_outliers));
    return out;
}

/// Raises unless the program is the linear program of the generators.
void aux_check_milp(const Built &B, const alg::ConformWhite &alg) {
    if (B.L.kind != "gen" || alg.cost != "interval") {
        CORA_FAIL(Error::not_supported,
                  std::string("outlier_method 'MILP' needs constraints 'gen' and cost "
                              "'interval'"));
    }
}

/// The test cases whose binary, from the variable `first` on, is 0.
std::vector<int64_t> aux_left_out(const MiLinProgResult &result, std::size_t first, int64_t M) {
    if (result.status != MiLinProgResult::Status::optimal) {
        CORA_FAIL(Error::solver_issue, std::string("the mixed-integer program of the outliers was "
                                                   "not solved (") +
                                           to_string(result.status) +
                                           "); use the outlier method 'greedy' or 'search'");
    }
    std::vector<int64_t> dropped;
    for (int64_t m = 0; m < M; ++m) {
        if (result.x[first + std::size_t(m)] < 0.5) {
            dropped.push_back(m);
        }
    }
    return dropped;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<int64_t> priv_conform_milp_outliers(const ConformData &d, const alg::ConformWhite &alg,
                                                const ConformRun &run) {
    // 1. the generator program of all test cases
    const Sizes z = aux_sizes(d);
    aux_check_options(z, alg);
    const Built B = aux_build(d, z, run, alg);
    // 2. the choice by branch and bound
    aux_check_milp(B, alg);
    const MiLinProg program = aux_outlier_program(z, B, aux_total_cost(d, z, alg, run).data(),
                                                  std::min<int>(alg.num_outliers, int(z.M)));
    // 3. the test cases whose measurements are left out, of a proven optimum only
    return aux_left_out(milinprog(program), std::size_t(B.lp.n), z.M);
}

ConformSolved priv_conform_solve(const ConformData &d, const alg::ConformWhite &alg,
                                 const ConformRun &run, bool gradient) {
    // 1. the sizes of the problem, and the options fit them
    const Sizes z = aux_sizes(d);
    aux_check_options(z, alg);
    // 2. the program: the rows of the encoding, then the extra rows
    Built B = aux_build(d, z, run, alg);
    // 3. the cost: of the data, plus that of the earlier batches
    const Tensor cost = aux_total_cost(d, z, alg, run);
    // 4. the optimum: a linear program, or the quadratic program of "frob"
    double fval = 0;
    const LinProgResult res = aux_solve(d, z, alg, B.lp, cost, fval);
    // 5. the factors, the center moves, the value, and the test cases on the boundary
    return aux_solution(d, z, run, alg, B, cost, res, fval, gradient);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
