// priv_conform_white - conformance synthesis of a linear system by one linear program
//
// The generators of R0 and U' are scaled by alpha >= 0 and their centers moved by dc, so that the
// deviation of every measurement y(k) from the nominal output lies in the reachable output set
// Q_k dc + G_k diag(alpha) [-1, 1]^g, at the least interval norm sum_k w_k sum |G_k| alpha [1]. Two
// encodings of the containment (CORA's priv_conform_whiteCon): "gen" writes every deviation as
// G_k beta with |beta| <= alpha (the factors beta are variables); "half" bounds the support of the
// set along the facet normals of G_k [2], which are those of every positive scaling; "auto" (the
// default) takes "half" when every output set is full-dimensional, as its program does not grow
// with the measurements, else "gen". The cost
// carries, on torch, the gradient of the optimal value: by the envelope theorem it is that of the
// Lagrangian at the optimum, whose multipliers the simplex method returns.
//
// Syntax:   ConformResult r = priv_conform_white(sys, setup, problem, alg);
// Inputs:   sys - the system, setup - priv_conform_setup, problem - the sets, alg - the options
// Outputs:  r - the conformant sets, the cost, alpha, the deviations, feasibility
// See also: conform, priv_conform_setup
// References:
//    [1] L. Luetzow, M. Althoff. "Reachset-conformant system identification", IEEE TAC 71(5),
//        2026.
//    [2] S. B. Liu, M. Althoff. "Reachset conformance of forward dynamic models for the formal
//        analysis of robots", IROS 2018, pp. 370-376.
//
// CORA: contDynamics/@contDynamics/private/priv_conform_white.m
// CORA authors: Laura Luetzow, Matthias Althoff
// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#include "cont_dynamics/linear_sys_dt/private/priv.h"
#include "cont_set/zonotope/private/priv.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// Sizes and Normals -------------------------------------------------------------------------------

/// The sizes of the program: K time points, p outputs, g generator columns, the factors alpha of
/// eta_x + eta_u generators, the n_c center moves, and the deviations (M, S, K, p) on the host.
struct Sizes {
    int64_t M, S, K, p, g, eta_x, eta_u, n_a, n_c;
    std::vector<double> G, Q, dev;
    /// The factor alpha that scales generator column l of G_k.
    int64_t alpha(int64_t l) const { return l < eta_x ? l : eta_x + (l - eta_x) % eta_u; }
    /// The columns of G_k: those of R0 and of the inputs up to step k.
    int64_t columns(int64_t k) const { return eta_x + (k + 1) * eta_u; }
    double dev_at(int64_t m, int64_t s, int64_t k, int64_t i) const {
        return dev[std::size_t(((m * S + s) * K + k) * p + i)];
    }
};

/// The normals of the facets of the output set at time point k, both signs, as rows (h, p); none
/// if the set is not full-dimensional.
std::optional<Tensor> aux_normals(const OutputGenerators &out, int64_t k) {
    const Tensor Gk = out.G.slice(0, k, k + 1).squeeze(0); // (p, g)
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
    if (int64_t(keep.size()) < p || rows.detach().matrix_rank() < p) return std::nullopt;
    const Tensor N = priv_zonotope_facet_normals(Zonotope(Gk.zeros_like(Shape{p}), rows));
    return Tensor::concat({N, N.negative()}, 0);
}

// The Programs ------------------------------------------------------------------------------------

/// The program with the "gen" constraints: variables [alpha, dc, beta of every measurement].
void aux_generator_program(const Sizes &z, double robustness, LinProg &lp,
                           std::vector<int64_t> &beta_start) {
    // the variables beta: one block per test case, realization and time point
    int64_t next = z.n_a + z.n_c;
    for (int64_t m = 0; m < z.M; ++m)
        for (int64_t s = 0; s < z.S; ++s)
            for (int64_t k = 0; k < z.K; ++k) {
                beta_start.push_back(next);
                next += z.columns(k);
            }
    lp.n = int(next);
    const int64_t n_b = next - z.n_a - z.n_c;
    lp.Aineq.assign(std::size_t(2 * n_b * next), 0.0);
    lp.bineq.assign(std::size_t(2 * n_b), -robustness);
    // |beta_l| <= alpha of its generator: beta - alpha <= -rob, -beta - alpha <= -rob
    std::size_t row = 0, block = 0;
    for (int64_t m = 0; m < z.M; ++m)
        for (int64_t s = 0; s < z.S; ++s)
            for (int64_t k = 0; k < z.K; ++k, ++block)
                for (int64_t l = 0; l < z.columns(k); ++l)
                    for (const double sign : {1.0, -1.0}) {
                        lp.Aineq[row * next + std::size_t(beta_start[block] + l)] = sign;
                        lp.Aineq[row * next + std::size_t(z.alpha(l))] = -1.0;
                        ++row;
                    }
    // every measured deviation: G_k beta + Q_k dc = y - y_nom
    block = 0;
    for (int64_t m = 0; m < z.M; ++m)
        for (int64_t s = 0; s < z.S; ++s)
            for (int64_t k = 0; k < z.K; ++k, ++block)
                for (int64_t i = 0; i < z.p; ++i) {
                    const double d = z.dev_at(m, s, k, i);
                    if (std::isnan(d)) continue;
                    std::vector<double> r(std::size_t(next), 0.0);
                    for (int64_t l = 0; l < z.columns(k); ++l)
                        r[std::size_t(beta_start[block] + l)] =
                            z.G[std::size_t((k * z.p + i) * z.g + l)];
                    for (int64_t c = 0; c < z.n_c; ++c)
                        r[std::size_t(z.n_a + c)] = z.Q[std::size_t((k * z.p + i) * z.n_c + c)];
                    lp.Aeq.insert(lp.Aeq.end(), r.begin(), r.end());
                    lp.beq.push_back(d);
                }
}

/// The program with the "half" constraints: variables [alpha, dc]; one row per facet normal nu
/// and time point: -sum |nu G_k| alpha - nu Q_k dc <= -max nu (y - y_nom) - rob.
void aux_halfspace_program(const Sizes &z, const std::vector<Tensor> &normals, double robustness,
                           LinProg &lp) {
    lp.n = int(z.n_a + z.n_c);
    for (int64_t k = 0; k < z.K; ++k) {
        const std::vector<double> N = normals[std::size_t(k)].data();
        const int64_t h = normals[std::size_t(k)].shape()[0];
        for (int64_t r = 0; r < h; ++r) {
            // the largest projection of the measured deviations onto nu
            double most = -kInf;
            for (int64_t m = 0; m < z.M; ++m)
                for (int64_t s = 0; s < z.S; ++s) {
                    double proj = 0;
                    for (int64_t i = 0; i < z.p; ++i)
                        proj += N[std::size_t(r * z.p + i)] * z.dev_at(m, s, k, i);
                    if (!std::isnan(proj)) most = std::max(most, proj);
                }
            if (most == -kInf) continue;
            // the row: minus the support along nu of every factor, minus nu Q_k at the centers
            std::vector<double> row(std::size_t(lp.n), 0.0);
            for (int64_t l = 0; l < z.columns(k); ++l) {
                double proj = 0;
                for (int64_t i = 0; i < z.p; ++i)
                    proj += N[std::size_t(r * z.p + i)] * z.G[std::size_t((k * z.p + i) * z.g + l)];
                row[std::size_t(z.alpha(l))] -= std::abs(proj);
            }
            for (int64_t c = 0; c < z.n_c; ++c)
                for (int64_t i = 0; i < z.p; ++i)
                    row[std::size_t(z.n_a + c)] -=
                        N[std::size_t(r * z.p + i)] * z.Q[std::size_t((k * z.p + i) * z.n_c + c)];
            lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
            lp.bineq.push_back(-most - robustness);
        }
    }
}

// The Gradient ------------------------------------------------------------------------------------

/// The scaling factors of every generator column (g), from those of the generators (n_a).
Tensor aux_alpha_columns(const Tensor &alpha, const Sizes &z) {
    std::vector<int64_t> idx;
    idx.reserve(std::size_t(z.g));
    for (int64_t l = 0; l < z.g; ++l) idx.push_back(z.alpha(l));
    return alpha.take(idx, 0);
}

/// The part of the Lagrangian at the optimum that depends on the data (CORA.cpp only: the
/// gradient of the optimal cost); the constant bounds of the variables drop out.
Tensor aux_lagrangian(const OutputGenerators &out, const Sizes &z, const std::string &kind,
                      const LinProgResult &res, const std::vector<int64_t> &beta_start,
                      const std::vector<Tensor> &normals, const Tensor &alpha, const Tensor &dc,
                      double robustness) {
    const Tensor &like = out.G;
    const Tensor dev =
        Tensor::where(out.deviations.detach().isnan(), out.deviations.zeros_like(), out.deviations);
    Tensor value = like.zeros_like(Shape{});
    // the rows of the chosen encoding, then the cost of the factors
    if (kind == "gen") {
        // the equality rows: mu' (G_k beta + Q_k dc - deviation), mu zero where nothing is measured
        std::vector<double> beta(std::size_t(z.M * z.S * z.K * z.g), 0.0);
        std::vector<double> mu(std::size_t(z.M * z.S * z.K * z.p), 0.0);
        std::size_t block = 0, eq = 0;
        for (int64_t m = 0; m < z.M; ++m)
            for (int64_t s = 0; s < z.S; ++s)
                for (int64_t k = 0; k < z.K; ++k, ++block) {
                    const std::size_t base = std::size_t(((m * z.S + s) * z.K + k));
                    for (int64_t l = 0; l < z.columns(k); ++l)
                        beta[base * z.g + l] = res.x[std::size_t(beta_start[block] + l)];
                    for (int64_t i = 0; i < z.p; ++i)
                        if (!std::isnan(z.dev_at(m, s, k, i)))
                            mu[base * z.p + i] = res.dual_eq[eq++];
                }
        const Tensor B = Tensor::like(like, beta, {z.M, z.S, z.K, z.g, 1});
        const Tensor Mu = Tensor::like(like, mu, {z.M, z.S, z.K, z.p});
        const Tensor residual = like.matmul(B).squeeze(-1) +
                                out.Q.matmul(dc.reshape(Shape{z.n_c, 1})).squeeze(-1) - dev;
        return Mu.multiply(residual).sum();
    }
    // the rows of the facets: lambda' (-|N G_k| alpha - N Q_k dc + max N deviation + rob)
    const Tensor scale = aux_alpha_columns(alpha, z);
    std::size_t row = 0;
    for (int64_t k = 0; k < z.K; ++k) {
        const Tensor &N = normals[std::size_t(k)];
        const Tensor Gk = out.G.slice(0, k, k + 1).squeeze(0),
                     Qk = out.Q.slice(0, k, k + 1).squeeze(0);
        const Tensor devk = out.deviations.slice(2, k, k + 1).reshape(Shape{z.M * z.S, z.p});
        const Tensor proj = devk.matmul(N.matrix_transpose()); // (M S, h)
        const Tensor most =
            Tensor::where(proj.detach().isnan(), proj.full_like(proj.shape(), -kInf), proj).max(0);
        const std::vector<double> top = most.data();
        std::vector<double> lam(top.size(), 0.0);
        std::vector<double> mask(top.size(), 0.0);
        for (std::size_t r = 0; r < top.size(); ++r)
            if (top[r] != -kInf) {
                lam[r] = res.dual_ineq[row++];
                mask[r] = 1.0;
            }
        const Tensor Lam = Tensor::like(like, lam, {int64_t(lam.size())});
        const Tensor safe = Tensor::where(Tensor::like(like, mask, {int64_t(mask.size())}), most,
                                          most.zeros_like());
        const Tensor support = N.matmul(Gk).abs().multiply(scale).sum(1);
        const Tensor shift = N.matmul(Qk).matmul(dc.reshape(Shape{z.n_c, 1})).squeeze(-1);
        value = value + Lam.multiply(safe - support - shift + robustness).sum();
    }
    return value;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The Synthesis -----------------------------------------------------------------------------------

ConformResult priv_conform_white(const LinearSysDT &sys, const ConformSetup &setup,
                                 const DiscreteProblem &problem, const alg::ConformWhite &alg) {
    const OutputGenerators out = priv_output_generators(setup);
    Sizes z{};
    z.M = out.deviations.shape()[0];
    z.S = out.deviations.shape()[1];
    z.K = setup.K;
    z.p = out.G.shape()[1];
    z.g = out.G.shape()[2];
    z.eta_x = out.eta_x;
    z.eta_u = out.eta_u;
    z.n_a = z.eta_x + z.eta_u;
    z.n_c = out.Q.shape()[2];
    z.G = out.G.data();
    z.Q = out.Q.data();
    z.dev = out.deviations.data();
    if (!alg.weights.empty() && int64_t(alg.weights.size()) < z.K)
        CORA_FAIL(Error::wrong_value,
                  "conform: weights needs one entry per time point (" + std::to_string(z.K) + ")");
    // the cost: the interval norm of the output sets, weighted per step
    std::vector<double> w(std::size_t(z.K), 1.0);
    if (!alg.weights.empty()) std::copy_n(alg.weights.begin(), z.K, w.begin());
    const Tensor weights = Tensor::like(out.G, w, {z.K, 1});
    const Tensor per_column = out.G.abs().sum(1).multiply(weights).sum(0); // (g)
    Tensor cost = per_column.slice(0, 0, z.eta_x);
    if (z.eta_u > 0)
        cost = Tensor::concat(
            {cost, per_column.slice(0, z.eta_x, z.g).reshape(Shape{z.K, z.eta_u}).sum(0)}, 0);
    // the program
    LinProg lp;
    std::vector<int64_t> beta_start;
    std::vector<Tensor> normals;
    // "auto" takes the facets if every output set is full-dimensional, else the generators
    std::string kind = alg.constraints;
    if (kind != "gen")
        for (int64_t k = 0; k < z.K; ++k) {
            std::optional<Tensor> N = aux_normals(out, k);
            if (!N && kind == "half")
                CORA_FAIL(Error::not_supported,
                          "conform: the output set at step " + std::to_string(k) +
                              " is not full-dimensional; use constraints = 'gen'");
            // a flat output set: the generators instead
            if (!N) {
                kind = "gen";
                normals.clear();
                break;
            }
            normals.push_back(*N);
        }
    if (kind == "gen")
        aux_generator_program(z, alg.robustness, lp, beta_start);
    else
        aux_halfspace_program(z, normals, alg.robustness, lp);
    const std::vector<double> f_a = cost.data();
    lp.f.assign(std::size_t(lp.n), 0.0);
    std::copy(f_a.begin(), f_a.end(), lp.f.begin());
    // the bounds: alpha in [a_min, a_max], dc in [-cp_lim, cp_lim], beta free
    lp.lb.assign(std::size_t(lp.n), -kInf);
    lp.ub.assign(std::size_t(lp.n), kInf);
    for (int64_t a = 0; a < z.n_a; ++a) {
        lp.lb[std::size_t(a)] = alg.a_min;
        lp.ub[std::size_t(a)] = alg.a_max;
    }
    for (int64_t c = 0; c < z.n_c; ++c) {
        lp.lb[std::size_t(z.n_a + c)] = -alg.cp_lim;
        lp.ub[std::size_t(z.n_a + c)] = alg.cp_lim;
    }
    const LinProgResult res = linprog(lp);
    ConformResult result;
    result.sets = problem;
    if (res.status != LinProgResult::Status::optimal) {
        // no conformant sets: CORA's infinite cost and factors
        result.cost = out.G.full_like(Shape{}, kInf);
        result.scaling = out.G.full_like(Shape{z.n_a}, kInf);
        result.deviations = out.deviations;
        return result;
    }
    result.feasible = true;
    const std::vector<double> x(res.x.begin(), res.x.end());
    const Tensor alpha = Tensor::like(out.G, {x.begin(), x.begin() + z.n_a}, {z.n_a});
    const Tensor dc = Tensor::like(out.G, {x.begin() + z.n_a, x.begin() + z.n_a + z.n_c}, {z.n_c});
    // the value of the program, with the gradient of the Lagrangian
    const Tensor lagrangian =
        cost.multiply(alpha).sum() +
        aux_lagrangian(out, z, kind, res, beta_start, normals, alpha, dc, alg.robustness);
    result.cost = (lagrangian - lagrangian.detach()).reshape(Shape{}) + res.fval;
    result.scaling = alpha;
    result.deviations = out.deviations - out.Q.matmul(dc.reshape(Shape{z.n_c, 1})).squeeze(-1);
    // the new sets: R0, then U, W and V from the parts of U'
    const int64_t n = sys.dim();
    const Zonotope &X0 = setup.X0;
    result.sets.initial_set =
        Zonotope(X0.center() + dc.slice(0, 0, n),
                 X0.generators().multiply(alpha.slice(0, 0, z.eta_x).reshape(Shape{z.eta_x, 1})));
    int64_t gen = z.eta_x, dim = n;
    const auto scaled = [&](const Zonotope &Z) {
        // the next part of U': its factors and its center moves
        const int64_t h = Z.nr_generators(), d = Z.dim();
        Zonotope S(Z.center() + dc.slice(0, dim, dim + d),
                   Z.generators().multiply(alpha.slice(0, gen, gen + h).reshape(Shape{h, 1})));
        gen += h;
        dim += d;
        return S;
    };
    if (setup.m > 0) {
        const Zonotope U = problem.input_set
                               ? scaled(*problem.input_set)
                               : scaled(Zonotope(sys.A().zeros_like(Shape{setup.m}),
                                                 sys.A().zeros_like(Shape{1, setup.m})));
        if (problem.input_set) result.sets.input_set = U;
    }
    if (problem.disturbance_set) result.sets.disturbance_set = scaled(*problem.disturbance_set);
    if (problem.noise_set) result.sets.noise_set = scaled(*problem.noise_set);
    return result;
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
