// priv_conform_white - one program of conformance synthesis: a linear or a quadratic program
//
// The generators of R0 and U' are scaled by alpha >= 0 and their centers moved by dc, so that the
// deviation of every measurement y(k) from the nominal output lies in the reachable output set
// Q_k dc + G_k diag(alpha) [-1, 1]^g (task "reg"), or so that the set holds a point whose entry of
// the true class is the largest (task "class"). Two encodings of the containment (CORA's
// priv_conform_whiteCon): "gen" writes every point as G_k beta with |beta| <= alpha; "half" bounds
// the support of the set along the facet normals of G_k [2]; "auto" takes "half" when every set is
// full-dimensional. The cost is the interval norm sum_k w_k sum |G_k| alpha [1], with random
// rotations, or half the Frobenius norm sum_k w_k sum_l |P^(1/2) G_k e_l|^2 alpha_l^2: Kelley's
// cuts [3] near its optimum, then active sets exactly. Many rows: row generation. On torch the
// cost carries the gradient of the optimal value (envelope theorem: that of the Lagrangian).
//
// Syntax:   ConformSolved r = priv_conform_solve(data, alg, run, true);
// See also: conform, priv_conform_setup, priv_conform_strategies
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.
//    [2] S. B. Liu, M. Althoff. "Reachset conformance of forward dynamic models for the formal
//        analysis of robots", IROS 2018, pp. 370-376.
//    [3] J. E. Kelley. "The cutting-plane method for solving convex programs", Journal of the SIAM
//        8(4), 1960, pp. 703-712.
//
// CORA: contDynamics/@contDynamics/private/priv_conform_white.m
// CORA: contDynamics/@contDynamics/private/priv_conform_whiteCon.m
// CORA authors: Laura Luetzow, Matthias Althoff
// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cont_set/zonotope/private/priv.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/rng.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora {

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
    if (d.Q) z.Q = d.Q->data();
    z.dev = d.deviations.data();
    z.nom = d.nominal.data();
    return z;
}

/// The normals of the facets of the output set of group mg at time point k, both signs, as rows
/// (h, p); none if the set is not full-dimensional.
std::optional<Tensor> aux_normals(const ConformData &d, int64_t mg, int64_t k) {
    const Tensor Gk = d.G.slice(0, mg, mg + 1).slice(1, k, k + 1).squeeze(0).squeeze(0); // (p, g)
    const int64_t p = Gk.shape()[0];
    if (p == 1) return Gk.like(Gk, {1.0, -1.0}, {2, 1});
    // the nonzero generators as rows of a zonotope at the origin
    const std::vector<double> host = Gk.data();
    std::vector<int64_t> keep;
    for (int64_t l = 0; l < Gk.shape()[1]; ++l) {
        bool zero = true;
        for (int64_t i = 0; i < p; ++i)
            zero = zero && host[std::size_t(i * Gk.shape()[1] + l)] == 0;
        if (!zero) keep.push_back(l);
    }
    if (int64_t(keep.size()) < p) return std::nullopt;
    const Tensor rows = Gk.take(keep, 1).matrix_transpose();
    if (rows.detach().matrix_rank() < p) return std::nullopt;
    const Tensor N = priv_zonotope_facet_normals(Zonotope(Gk.zeros_like(Shape{p}), rows));
    return Tensor::concat({N, N.negative()}, 0);
}

/// The true classes of a measurement: the outputs whose label y = deviation + nominal is 1.
std::vector<int64_t> aux_classes(const Sizes &z, int64_t m, int64_t s, int64_t k) {
    std::vector<int64_t> classes;
    for (int64_t i = 0; i < z.p; ++i) {
        const double y = z.dev_at(m, s, k, i) + z.nom_at(m, k, i);
        if (!std::isnan(y) && y > 0.5) classes.push_back(i);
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
    std::vector<std::vector<Tensor>> normals;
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
    for (int64_t m = 0; m < z.M; ++m)
        for (int64_t s = 0; s < z.S && run.constrained[std::size_t(m)]; ++s)
            for (int64_t k = 0; k < z.K; ++k) {
                if (task == "reg")
                    blocks.push_back({m, s, k, -1, aux_block(L, z.columns(k))});
                else
                    for (const int64_t i : aux_classes(z, m, s, k))
                        blocks.push_back({m, s, k, i, aux_block(L, z.columns(k))});
            }
    for (const auto &blk : blocks) L.beta_start.push_back(blk[4]);
    // |beta_l| <= alpha of its generator: beta - alpha <= -rob, -beta - alpha <= -rob
    for (const auto &[m, s, k, cls, first] : blocks)
        for (int64_t l = 0; l < z.columns(k); ++l)
            for (const double sign : {1.0, -1.0}) {
                std::vector<double> row(std::size_t(first + z.columns(k)), 0.0);
                row[std::size_t(first + l)] = sign;
                row[std::size_t(z.alpha(l))] = -1.0;
                ineq.add(std::move(row), -rob);
                L.owner.push_back(m);
            }
    // the measurements: G_k beta + Q_k dc = y - y_nom, or the rows of the classes
    for (const auto &[m, s, k, cls, first] : blocks) {
        const int64_t mg = z.group(m);
        const auto lin = [&](int64_t i, std::vector<double> &row, double sign) {
            for (int64_t l = 0; l < z.columns(k); ++l)
                row[std::size_t(first + l)] += sign * z.G_at(mg, k, i, l);
            for (int64_t c = 0; c < z.n_c; ++c)
                row[std::size_t(z.n_a + c)] += sign * z.Q_at(mg, k, i, c);
        };
        for (int64_t i = 0; i < z.p; ++i) {
            std::vector<double> row(std::size_t(first + z.columns(k)), 0.0);
            if (task == "reg") {
                const double d = z.dev_at(m, s, k, i);
                if (std::isnan(d)) continue;
                lin(i, row, 1.0);
                eq.add(std::move(row), d);
                continue;
            }
            // class: (y_nom + Q dc + G beta) of the class >= that of i
            if (i == cls) continue;
            lin(cls, row, -1.0);
            lin(i, row, 1.0);
            ineq.add(std::move(row), z.nom_at(m, k, cls) - z.nom_at(m, k, i) - rob);
            L.owner.push_back(m);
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
        for (int64_t i = 0; i < z.p; ++i) proj += N[std::size_t(r * z.p + i)] * z.G_at(mg, k, i, l);
        row[std::size_t(z.alpha(l))] -= std::abs(proj);
    }
    for (int64_t c = 0; c < z.n_c; ++c)
        for (int64_t i = 0; i < z.p; ++i)
            row[std::size_t(z.n_a + c)] -= N[std::size_t(r * z.p + i)] * z.Q_at(mg, k, i, c);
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
        if (i == cls) continue;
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
    for (int64_t mg = 0; mg < z.Mg; ++mg)
        for (int64_t k = 0; k < z.K; ++k) {
            const Tensor &normals = L.normals[std::size_t(mg)][std::size_t(k)];
            const std::vector<double> N = normals.data();
            const int64_t h = normals.shape()[0];
            for (int64_t m = 0; m < z.M && task == "class"; ++m) {
                if (z.group(m) != mg || !run.constrained[std::size_t(m)]) continue;
                for (int64_t s = 0; s < z.S; ++s)
                    for (const int64_t cls : aux_classes(z, m, s, k))
                        aux_class_rows(z, N, h, m, k, cls, L, ineq, rob);
            }
            for (int64_t r = 0; r < h && task == "reg"; ++r) {
                // the largest projection of the measured deviations onto nu, and its test case
                double most = -kInf;
                int64_t who = -1;
                for (int64_t m = 0; m < z.M; ++m) {
                    if (z.group(m) != mg || !run.constrained[std::size_t(m)]) continue;
                    for (int64_t s = 0; s < z.S; ++s) {
                        double proj = 0;
                        for (int64_t i = 0; i < z.p; ++i)
                            proj += N[std::size_t(r * z.p + i)] * z.dev_at(m, s, k, i);
                        if (!std::isnan(proj) && proj > most) {
                            most = proj;
                            who = m;
                        }
                    }
                }
                // the row of the facet, owned by that test case
                if (who < 0) continue;
                ineq.add(aux_support(z, N, r, mg, k), -most - rob);
                L.half_rows.push_back({mg, k, r});
                L.owner.push_back(who);
            }
        }
}

// The Costs ---------------------------------------------------------------------------------------

/// The columns (g) summed into their factors (n_a): those of the inputs over the time points.
Tensor aux_fold(const Tensor &per_column, const Sizes &z) {
    Tensor cost = per_column.slice(0, 0, z.eta_x);
    if (z.eta_u > 0)
        cost = Tensor::concat(
            {cost, per_column.slice(0, z.eta_x, z.g).reshape(Shape{z.K, z.eta_u}).sum(0)}, 0);
    return cost;
}

/// `count` random orthonormal bases stacked (count p, p), by Gram-Schmidt on normal vectors as
/// CORA's, from the seed.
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
                for (int64_t i = 0; i < p; ++i) dot += b[std::size_t(i)] * v[std::size_t(i)];
                for (int64_t i = 0; i < p; ++i) v[std::size_t(i)] -= dot * b[std::size_t(i)];
            }
            double norm = 0;
            for (const double x : v) norm += x * x;
            if (std::sqrt(norm) < numerics::kFacetNormal) continue;
            for (double &x : v) x /= std::sqrt(norm);
            basis.push_back(v);
        }
        // the rows of the block: the basis vectors as columns, as CORA's M
        for (int64_t i = 0; i < p; ++i)
            for (int64_t j = 0; j < p; ++j) R.push_back(basis[std::size_t(j)][std::size_t(i)]);
    }
    return Tensor::like(like, R, {int64_t(count) * p, p});
}

/// The cost of every factor (n_a) over the groups that `costed` marks: the weighted interval norm
/// with its rotations, or the coefficients h of the "frob" cost sum h alpha^2.
Tensor aux_cost(const ConformData &d, const Sizes &z, const alg::ConformWhite &alg,
                const ConformRun &run) {
    std::vector<double> w(std::size_t(z.K), 1.0);
    if (!alg.weights.empty()) std::copy_n(alg.weights.begin(), z.K, w.begin());
    std::vector<int64_t> groups;
    for (int64_t mg = 0; mg < z.Mg; ++mg)
        if (z.Mg == 1 || run.costed[std::size_t(mg)]) groups.push_back(mg);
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
    for (int64_t m = 0; m < z.M; ++m)
        for (int64_t s = 0; s < z.S && run.constrained[std::size_t(m)]; ++s)
            for (int64_t k = 0; k < z.K; ++k, ++block) {
                const std::size_t base = std::size_t(((m * z.S + s) * z.K + k));
                for (int64_t l = 0; l < z.columns(k); ++l)
                    beta[base * z.g + l] = res.x[std::size_t(L.beta_start[block] + l)];
                for (int64_t i = 0; i < z.p; ++i)
                    if (!std::isnan(z.dev_at(m, s, k, i))) mu[base * z.p + i] = res.dual_eq[eq++];
            }
    // mu'(G beta + Q dc - (y - y_nom)) on the device
    const Tensor B = Tensor::like(d.G, beta, {z.M, z.S, z.K, z.g, 1});
    const Tensor Mu = Tensor::like(d.G, mu, {z.M, z.S, z.K, z.p});
    Tensor residual = d.G.expand_dims(1).matmul(B).squeeze(-1) - dev;
    if (z.n_c > 0) residual = residual + shift.expand_dims(1);
    return Mu.multiply(residual).sum();
}

/// The part of the Lagrangian at the optimum that depends on the data (CORA.cpp only: the
/// gradient of the optimal cost); the constant bounds of the variables drop out.
Tensor aux_lagrangian(const ConformData &d, const Sizes &z, const ConformRun &run, const Layout &L,
                      const LinProgResult &res, const Tensor &alpha, const Tensor &dc, double rob) {
    const Tensor dev =
        Tensor::where(d.deviations.detach().isnan(), d.deviations.zeros_like(), d.deviations);
    Tensor shift; // the moves of the nominal outputs (Mg, K, p)
    if (z.n_c > 0) shift = d.Q->matmul(dc.reshape(Shape{z.n_c, 1})).squeeze(-1);
    if (L.kind == "gen") return aux_lagrangian_gen(d, z, run, L, res, dev, shift);
    // the rows of the facets: lambda' (-|N G_k| alpha - N Q_k dc + max N deviation + rob)
    std::vector<int64_t> cols;
    cols.reserve(std::size_t(z.g));
    for (int64_t l = 0; l < z.g; ++l) cols.push_back(z.alpha(l));
    const Tensor scale = alpha.take(cols, 0);
    Tensor value = d.G.zeros_like(Shape{});
    for (std::size_t row = 0; row < L.half_rows.size(); ++row) {
        const auto [mg, k, r] = L.half_rows[row];
        const double lambda = res.dual_ineq[row];
        if (lambda == 0) continue;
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
        if (z.n_c > 0)
            term = term -
                   nu.matmul(shift.slice(0, mg, mg + 1).slice(1, k, k + 1).reshape(Shape{z.p, 1}))
                       .sum();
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
    for (std::size_t j = 0; j < n && bounded; ++j)
        bounded = std::isfinite(lp.lb[j]) && lp.f[j] >= 0;
    const std::size_t batch = 4 * n + 20;
    if (!bounded || mi <= 2 * batch) return linprog(lp);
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
        LinProgResult res = linprog(sub);
        if (res.status != LinProgResult::Status::optimal) {
            // infeasible already on the working set; anything else: the whole program
            if (res.status == LinProgResult::Status::infeasible) return res;
            return linprog(lp);
        }
        // the violated rows, most violated first
        std::vector<std::pair<double, std::size_t>> violated;
        for (std::size_t r = 0; r < mi; ++r) {
            if (in[r]) continue;
            double v = -lp.bineq[r];
            for (std::size_t j = 0; j < n; ++j) v += lp.Aineq[r * n + j] * res.x[j];
            if (v > numerics::kRowViolation * (1.0 + std::abs(lp.bineq[r])))
                violated.emplace_back(-v, r);
        }
        if (violated.empty()) {
            // the multipliers of the whole program
            std::vector<double> dual(mi, 0.0);
            for (std::size_t i = 0; i < rows.size(); ++i) dual[rows[i]] = res.dual_ineq[i];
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
    return linprog(lp);
}

// Kelley's Cutting Planes -------------------------------------------------------------------------

/// The program lp widened by one variable t_a >= 0 per factor (alpha are its first n_a), whose
/// cost is sum t.
LinProg aux_epigraph(LinProg lp, int64_t n_a) {
    const int n0 = lp.n;
    lp.n = n0 + int(n_a);
    const auto widen = [&](const std::vector<double> &A) {
        std::vector<double> out;
        for (std::size_t r = 0; r < A.size() / std::size_t(n0); ++r) {
            out.insert(out.end(), A.begin() + long(r * std::size_t(n0)),
                       A.begin() + long((r + 1) * std::size_t(n0)));
            out.insert(out.end(), std::size_t(n_a), 0.0);
        }
        return out;
    };
    lp.Aineq = widen(lp.Aineq);
    lp.Aeq = widen(lp.Aeq);
    lp.f.assign(std::size_t(lp.n), 0.0);
    for (int64_t a = 0; a < n_a; ++a) lp.f[std::size_t(n0 + a)] = 1.0;
    lp.lb.resize(std::size_t(lp.n), 0.0);
    lp.ub.resize(std::size_t(lp.n), kInf);
    return lp;
}

/// The solution (all variables of the program) of min sum h alpha^2 over it: t_a >= h_a alpha_a^2
/// by tangent cuts at the iterates, until the model of the cuts meets the cost (to 1e-8 of it).
std::vector<double> aux_kelley(const LinProg &program, const std::vector<double> &h, int64_t n_a) {
    LinProg lp = aux_epigraph(program, n_a);
    const int n0 = program.n;
    // a tangent cut at x: 2 h x alpha - t <= h x^2, scaled to a largest coefficient of one
    const auto cut = [&](int64_t a, double x) {
        const double s = std::max(1.0, std::abs(2 * h[std::size_t(a)] * x));
        std::vector<double> row(std::size_t(lp.n), 0.0);
        row[std::size_t(a)] = 2 * h[std::size_t(a)] * x / s;
        row[std::size_t(n0 + a)] = -1.0 / s;
        lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
        lp.bineq.push_back(h[std::size_t(a)] * x * x / s);
    };
    // the violation of the rows of the program at x
    const auto violation = [&](const std::vector<double> &x) {
        double v = 0;
        for (std::size_t r = 0; r < program.bineq.size(); ++r) {
            double e = -program.bineq[r];
            for (int j = 0; j < n0; ++j)
                e += program.Aineq[r * std::size_t(n0) + std::size_t(j)] * x[std::size_t(j)];
            v = std::max(v, e / (1.0 + std::abs(program.bineq[r])));
        }
        for (std::size_t r = 0; r < program.beq.size(); ++r) {
            double e = -program.beq[r];
            for (int j = 0; j < n0; ++j)
                e += program.Aeq[r * std::size_t(n0) + std::size_t(j)] * x[std::size_t(j)];
            v = std::max(v, std::abs(e) / (1.0 + std::abs(program.beq[r])));
        }
        return v;
    };
    for (int64_t a = 0; a < n_a; ++a) cut(a, 1.0);
    // the best feasible iterate (the simplex loses accuracy as the cuts pile up)
    std::vector<double> best;
    double best_cost = kInf;
    for (int it = 0; it < 100; ++it) {
        const LinProgResult res = aux_linprog(lp);
        if (res.status != LinProgResult::Status::optimal) break;
        // the cost at the iterate against the model of the cuts
        double cost = 0, model = 0;
        for (int64_t a = 0; a < n_a; ++a) {
            cost += h[std::size_t(a)] * res.x[std::size_t(a)] * res.x[std::size_t(a)];
            model += res.x[std::size_t(n0 + a)];
        }
        if (cost < best_cost && violation(res.x) <= numerics::kKelleyFeasible) {
            best_cost = cost;
            best.assign(res.x.begin(), res.x.begin() + n0);
        }
        if (cost - model <= numerics::kKelleyGap * cost) break;
        for (int64_t a = 0; a < n_a; ++a) {
            const double x = res.x[std::size_t(a)];
            if (h[std::size_t(a)] * x * x - res.x[std::size_t(n0 + a)] >
                numerics::kKelleyCut * cost)
                cut(a, x);
        }
    }
    return best;
}

// The Active Set ----------------------------------------------------------------------------------

/// The quadratic optimum exactly by active sets (KKT systems by the pseudoinverse), from the rows
/// of positive duals in res and the bounds res.x meets; on success res holds the solution and the
/// multipliers of the rows, else it stays.
void aux_exact_quadratic(const Tensor &like, const LinProg &lp, const std::vector<double> &ub,
                         const std::vector<double> &h, int64_t n_a, LinProgResult &res) {
    const int n = lp.n;
    const std::size_t mi = lp.bineq.size(), me = lp.beq.size();
    // every constraint a row a' x <= b (or = b): inequalities, equalities, then the bounds
    struct Row {
        std::vector<double> a;
        double b;
        bool eq;
        std::size_t ineq; // the inequality of the program, or mi for none
    };
    std::vector<Row> all;
    all.reserve(mi + me + 2 * std::size_t(n));
    for (std::size_t r = 0; r < mi; ++r)
        all.push_back({std::vector<double>(lp.Aineq.begin() + long(r * std::size_t(n)),
                                           lp.Aineq.begin() + long((r + 1) * std::size_t(n))),
                       lp.bineq[r], false, r});
    std::vector<std::size_t> eqs;
    for (std::size_t r = 0; r < me; ++r) {
        eqs.push_back(all.size());
        all.push_back({std::vector<double>(lp.Aeq.begin() + long(r * std::size_t(n)),
                                           lp.Aeq.begin() + long((r + 1) * std::size_t(n))),
                       lp.beq[r], true, mi});
    }
    // the working set: the rows of positive duals, the equalities, the bounds met
    std::vector<char> in(all.size(), 0);
    for (std::size_t r = 0; r < mi; ++r) in[r] = res.dual_ineq[r] > 0;
    for (const std::size_t e : eqs) in[e] = 1;
    for (int j = 0; j < n; ++j) {
        const double lo = lp.lb.empty() ? -kInf : lp.lb[std::size_t(j)];
        const double hi = ub.empty() ? kInf : ub[std::size_t(j)];
        std::vector<double> e(std::size_t(n), 0.0);
        if (std::isfinite(lo)) {
            e[std::size_t(j)] = -1.0;
            in.push_back(std::abs(res.x[std::size_t(j)] - lo) <=
                         numerics::kActiveBound * std::max(1.0, std::abs(lo)));
            all.push_back({e, -lo, false, mi});
        }
        // the upper bound, a row of its own
        if (std::isfinite(hi)) {
            e[std::size_t(j)] = 1.0;
            in.push_back(std::abs(res.x[std::size_t(j)] - hi) <=
                         numerics::kActiveBound * std::max(1.0, std::abs(hi)));
            all.push_back({e, hi, false, mi});
        }
    }
    for (int it = 0; it < 100; ++it) {
        // the KKT system [2H A'; A 0] [x; mu] = [0; b] of the working set
        std::vector<std::size_t> W;
        for (std::size_t r = 0; r < all.size(); ++r)
            if (in[r]) W.push_back(r);
        const int64_t k = int64_t(W.size()), N = n + k;
        std::vector<double> K(std::size_t(N * N), 0.0), rhs(std::size_t(N), 0.0);
        for (int64_t a = 0; a < n_a; ++a) K[std::size_t(a * N + a)] = 2 * h[std::size_t(a)];
        for (int64_t r = 0; r < k; ++r) {
            const Row &row = all[W[std::size_t(r)]];
            for (int j = 0; j < n; ++j) {
                K[std::size_t((n + r) * N + j)] = row.a[std::size_t(j)];
                K[std::size_t(j * N + n + r)] = row.a[std::size_t(j)];
            }
            rhs[std::size_t(n + r)] = row.b;
        }
        const Tensor T = Tensor::like(like, K, {N, N});
        const std::vector<double> z = T.pinv().matmul(Tensor::like(like, rhs, {N, 1})).data();
        const std::vector<double> back = T.matmul(Tensor::like(like, z, {N, 1})).data();
        for (int64_t i = 0; i < N; ++i)
            if (std::abs(back[std::size_t(i)] - rhs[std::size_t(i)]) >
                numerics::kKktResidual * (1.0 + std::abs(rhs[std::size_t(i)])))
                return; // an inconsistent working set
        // the most negative multiplier of an inequality leaves
        double worst = -numerics::kActiveMultiplier;
        std::ptrdiff_t leave = -1;
        for (int64_t r = 0; r < k; ++r)
            if (!all[W[std::size_t(r)]].eq && z[std::size_t(n + r)] < worst) {
                worst = z[std::size_t(n + r)];
                leave = std::ptrdiff_t(W[std::size_t(r)]);
            }
        if (leave >= 0) {
            in[std::size_t(leave)] = 0;
            continue;
        }
        // the most violated inequality enters
        double most = 0;
        std::ptrdiff_t enter = -1;
        for (std::size_t r = 0; r < all.size(); ++r) {
            if (in[r] || all[r].eq) continue;
            double v = -all[r].b;
            for (int j = 0; j < n; ++j) v += all[r].a[std::size_t(j)] * z[std::size_t(j)];
            v /= 1.0 + std::abs(all[r].b);
            if (v > std::max(most, numerics::kActiveViolation)) {
                most = v;
                enter = std::ptrdiff_t(r);
            }
        }
        if (enter >= 0) {
            in[std::size_t(enter)] = 1;
            continue;
        }
        // the optimum: the solution and the multipliers of the rows of the program
        res.x.assign(z.begin(), z.begin() + n);
        res.dual_ineq.assign(mi, 0.0);
        res.dual_eq.assign(me, 0.0);
        for (int64_t r = 0; r < k; ++r) {
            const Row &row = all[W[std::size_t(r)]];
            if (row.ineq < mi) res.dual_ineq[row.ineq] = z[std::size_t(n + r)];
        }
        for (std::size_t e = 0; e < me; ++e)
            for (int64_t r = 0; r < k; ++r)
                if (W[std::size_t(r)] == eqs[e]) res.dual_eq[e] = z[std::size_t(n + r)];
        return;
    }
}

// The Quadratic Program ---------------------------------------------------------------------------

/// The "frob" program: Kelley's factors, then one clean linear program of the cost linearized at
/// them with the factors at most a little above (the simplex loses accuracy as the cuts pile up;
/// this solution holds the constraints exactly); fval the cost at the result.
LinProgResult aux_quadratic(const Tensor &like, LinProg lp, const std::vector<double> &h,
                            int64_t n_a, double rob, double &fval) {
    const std::vector<double> star = aux_kelley(lp, h, n_a);
    LinProgResult res;
    if (star.empty()) return res;
    const auto quadratic = [&](const std::vector<double> &x) {
        double q = 0;
        for (int64_t a = 0; a < n_a; ++a)
            q += h[std::size_t(a)] * x[std::size_t(a)] * x[std::size_t(a)];
        return q;
    };
    const double target = quadratic(star);
    lp.f.assign(std::size_t(lp.n), 0.0);
    for (int64_t a = 0; a < n_a; ++a)
        lp.f[std::size_t(a)] = 2 * h[std::size_t(a)] * star[std::size_t(a)];
    // first without bounds: its duals are the quadratic program's (complementary slackness)
    const LinProgResult unbounded = aux_linprog(lp);
    const auto optimal = [](const LinProgResult &r) {
        return r.status == LinProgResult::Status::optimal;
    };
    res = unbounded;
    const std::vector<double> ub = lp.ub;
    for (double eps = numerics::kPolishSlack; eps <= numerics::kPolishSlackMax; eps *= 100) {
        if (optimal(res) && quadratic(res.x) <= target * (1 + numerics::kPolishCost)) break;
        for (int64_t a = 0; a < n_a; ++a)
            lp.ub[std::size_t(a)] = std::min(ub[std::size_t(a)], star[std::size_t(a)] * (1 + eps) +
                                                                     (eps * 1e-3 + 1e3 * rob));
        const LinProgResult bounded = aux_linprog(lp);
        if (optimal(bounded) && (!optimal(res) || quadratic(bounded.x) < quadratic(res.x)))
            res = bounded;
    }
    if (!optimal(res) || quadratic(res.x) > target * (1 + numerics::kPolishCost)) {
        // Kelley's feasible point itself (no multipliers without the linearized program)
        res.status = LinProgResult::Status::optimal;
        res.x = star;
        res.dual_ineq.assign(lp.bineq.size(), 0.0);
        res.dual_eq.assign(lp.beq.size(), 0.0);
    }
    if (optimal(unbounded)) {
        res.fval = target;
        res.dual_ineq = unbounded.dual_ineq;
        res.dual_eq = unbounded.dual_eq;
        aux_exact_quadratic(like, lp, ub, h, n_a, res);
    }
    fval = quadratic(res.x);
    return res;
}

// The Encoding ------------------------------------------------------------------------------------

/// The encoding of the program: "auto" takes the facets if every output set is full-dimensional.
Layout aux_layout(const ConformData &d, const Sizes &z, const std::string &constraints) {
    Layout L;
    L.kind = constraints;
    L.next = z.n_a + z.n_c;
    if (L.kind == "gen") return L;
    // the facet normals of every output set; none ends at "gen"
    L.normals.assign(std::size_t(z.Mg), {});
    for (int64_t mg = 0; mg < z.Mg; ++mg)
        for (int64_t k = 0; k < z.K; ++k) {
            std::optional<Tensor> N = aux_normals(d, mg, k);
            if (!N && L.kind == "half")
                CORA_FAIL(Error::not_supported,
                          "conform: the output set at step " + std::to_string(k) +
                              " is not full-dimensional; use constraints = 'gen'");
            if (!N) {
                L.kind = "gen";
                L.normals.clear();
                return L;
            }
            L.normals[std::size_t(mg)].push_back(*N);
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
    for (std::size_t r = 0; r < run.b.size(); ++r)
        ineq.add(std::vector<double>(run.A.begin() + long(r * std::size_t(z.n_a)),
                                     run.A.begin() + long((r + 1) * std::size_t(z.n_a))),
                 run.b[r] - rob);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConformSolved priv_conform_solve(const ConformData &d, const alg::ConformWhite &alg,
                                 const ConformRun &run, bool gradient) {
    const Sizes z = aux_sizes(d);
    if (!alg.weights.empty() && int64_t(alg.weights.size()) < z.K)
        CORA_FAIL(Error::wrong_value,
                  "conform: weights needs one entry per time point (" + std::to_string(z.K) + ")");
    if (!alg.P.empty() && int64_t(alg.P.size()) != z.p * z.p)
        CORA_FAIL(Error::dimension_mismatch, "conform: P must be (p, p), row-major");
    // the rows of the encoding, then the extra rows; "frob" takes the facets where it can
    Layout L = aux_layout(d, z, alg.constraints);
    if (alg.cost == "frob" && L.kind == "gen" && alg.task == "reg") {
        Layout H = aux_layout(d, z, "auto");
        if (H.kind == "half") L = std::move(H);
    }
    Rows ineq, eq;
    if (L.kind == "gen")
        aux_generator_program(z, run, alg.task, L, ineq, eq, alg.robustness);
    else
        aux_halfspace_program(z, run, alg.task, L, ineq, alg.robustness);
    const std::size_t model_rows = ineq.b.size();
    aux_extra_rows(z, run, ineq, alg.robustness);
    // the rows on alpha of "half" without center moves (the recursion keeps them)
    ConformSolved out;
    if (L.kind == "half" && z.n_c == 0 && alg.task == "reg")
        for (std::size_t r = 0; r < model_rows; ++r) {
            out.A.insert(out.A.end(), ineq.A[r].begin(), ineq.A[r].begin() + long(z.n_a));
            out.b.push_back(ineq.b[r] + alg.robustness);
        }
    LinProg lp = aux_program(z, run, alg, L, ineq, eq);
    // the cost: a linear program, or Kelley's cuts for "frob"
    Tensor cost = aux_cost(d, z, alg, run);
    if (run.earlier_cost) cost = cost + *run.earlier_cost;
    const std::vector<double> c = cost.data();
    LinProgResult res;
    if (alg.cost == "frob") {
        res = aux_quadratic(d.G, lp, c, z.n_a, alg.robustness, out.fval);
    } else {
        lp.f.assign(std::size_t(lp.n), 0.0);
        std::copy(c.begin(), c.end(), lp.f.begin());
        res = aux_linprog(lp);
        out.fval = res.fval;
    }
    out.cost = cost;
    ConformSolution &sol = out.solution;
    if (res.status != LinProgResult::Status::optimal) {
        // no conformant sets: CORA's infinite cost and factors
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
            objective + aux_lagrangian(d, z, run, L, res, sol.alpha, sol.dc, alg.robustness);
        sol.cost = (lagrangian - lagrangian.detach()).reshape(Shape{}) + out.fval;
    } else {
        sol.cost = d.G.full_like(Shape{}, out.fval);
    }
    // the test cases on the boundary: those of the tight rows of the facets; all for "gen"
    std::vector<char> active(std::size_t(z.M), 0);
    for (std::size_t r = 0; r < model_rows && L.kind == "half"; ++r) {
        double slack = lp.bineq[r];
        for (int j = 0; j < lp.n; ++j)
            slack -= lp.Aineq[r * std::size_t(lp.n) + std::size_t(j)] * res.x[std::size_t(j)];
        if (slack <= numerics::kTightRow * std::max(1.0, std::abs(lp.bineq[r])))
            active[std::size_t(L.owner[r])] = 1;
    }
    for (int64_t m = 0; m < z.M; ++m)
        if (run.constrained[std::size_t(m)] && (L.kind == "gen" || active[std::size_t(m)]))
            out.active.push_back(m);
    return out;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
