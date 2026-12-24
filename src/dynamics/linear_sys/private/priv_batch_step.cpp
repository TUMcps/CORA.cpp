// priv_batch_step - the sound zonotope steps of "standard" on tensors, for batches
//
// The rows of the state are the center, the generators and Phi', so one product with D' carries
// them all. A step then takes the varying input's first order as new generators, the row sums of
// the later orders and the remainder as a box, and the errors of all of them in the scales of A.
//
// Syntax:
//           BatchStepper stepper(system, time_step, curvature, count);
//           BatchStepSets sets = stepper.next();
//
// Inputs:
//           system - A, the initial zonotope and the input in the state space
//           time_step - step size, positive
//           curvature - whether the speed A x + u bounds the curvature
//           count - the generators of the varying input that a state keeps
//
// Outputs:
//           sets - the zonotopes over the step and at its end
//
// See also: priv_batch_step.h

// Authors:       Claude Opus 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's steps are those of priv_reach_standard, not proven
// CORA.cpp: coracpp/linearSys/reach_standard_sound
// CORALean: ContDynamics/LinearSys/Operations/ReachStandardSoundFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_batch_step.h"
#include "cora/dynamics/linear_sys/algorithms/curvature.h"
#include "cora/global/sparse_matrix.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_batch_series.h"
#include "dynamics/linear_sys/private/priv_batch_substeps.h"
#include "dynamics/linear_sys/private/priv_krylov.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using cora::sets::Zonotope;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Shapes and masks --------------------------------------------------------------------------------

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The rows of a tensor from `start` on.
Tensor aux_rows_from(const Tensor &t, int64_t start) { return t.slice(-2, start, t.size(-2)); }

/// The shape of the batch with the last two sizes.
Shape aux_shape(const Shape &batch, int64_t rows, int64_t cols) {
    Shape out = batch;
    out.push_back(rows);
    out.push_back(cols);
    return out;
}

/// The axes of t but the last two.
Shape aux_batch(const Tensor &t) {
    Shape out;
    for (int64_t i = 0; i + 2 < t.ndim(); ++i) {
        out.push_back(t.shape()[i]);
    }
    return out;
}

/// The common batch of the matrices, whose axes broadcast.
Shape aux_common_batch(const std::vector<Tensor> &matrices) {
    Tensor corner;
    for (const Tensor &M : matrices) {
        // one entry of each, also of a matrix without rows
        const Tensor one = M.detach().slice(-1, 0, 1).sum(-2, true);
        corner = corner.defined() ? corner + one : one;
    }
    return aux_batch(corner);
}

/// Whether every entry of the mask is 1.
bool aux_everywhere(const Tensor &mask) { return !priv_batch_any(1.0 - mask); }

/// The last axis of t (..., n) as a row (..., 1, n).
Tensor aux_row(const Tensor &t) { return t.expand_dims(-2); }

/// The midpoint of [lo, hi] and the half-width about it.
std::pair<Tensor, Tensor> aux_mid(const Tensor &lo, const Tensor &hi) {
    Tensor mid = lo + (hi - lo) * 0.5;
    Tensor half = (hi - mid).maximum(mid - lo);
    return {std::move(mid), std::move(half)};
}

/// max(0, max_i x_i / s_i) of the rows x.
Tensor aux_scaled(const Tensor &x, const Tensor &scale) {
    return x.divide(scale).max(-1, true).maximum(0.0);
}

/// The generators at the indices (..., k), a choice of each member.
Tensor aux_take_rows(const Tensor &G, const Tensor &index) {
    Shape shape = G.shape();
    shape[shape.size() - 2] = index.size(-1);
    return G.take_along_axis(index.expand_dims(-1).broadcast_to(shape), -2);
}


// The reduction -----------------------------------------------------------------------------------

/// Below this metric the squares of the other entries of a generator can vanish; above it they do
/// not, for fewer than 65536 states.
double aux_vanishing(const Tensor &G) { return std::ldexp(std::sqrt(least_normal(G.dtype())), 16); }

/// The sum over the rows of the magnitudes, from the first row on.
Tensor aux_fold_rows(const Tensor &magnitudes) { return magnitudes.flip(-2).sum(-2, true); }

/// The generators with their metrics, sum |g_i| - max |g_i|, both from the first entry on.
BatchGenerators aux_with_metric(const Tensor &rows) {
    const Tensor a = rows.detach().abs();
    BatchGenerators P;
    P.rows = rows;
    P.metric = a.flip(-1).sum(-1) - a.max(-1);
    P.least = P.metric.min().item();
    return P;
}

/// The generators (columns of the metric) that some member still has.
std::vector<int64_t> aux_still_there(const Tensor &metric) {
    const int64_t g = metric.size(-1);
    const std::vector<double> most = metric.reshape({metric.numel() / g, g}).max(0).data();
    std::vector<int64_t> some;
    for (int64_t j = 0; j < g; ++j) {
        if (most[std::size_t(j)] != -kInf) {
            some.push_back(j);
        }
    }
    return some;
}

/// The generators of the mask (..., g) join the box b: a zero generator of the least metric is
/// left, or nothing where they left in every member.
void aux_leave(BatchGenerators &P, const Tensor &mask, Tensor &b) {
    const Tensor chosen = mask.expand_dims(-1), zeros = P.rows.zeros_like();
    b = b + aux_fold_rows(Tensor::where(chosen, P.rows.abs(), zeros));
    const Tensor rows = Tensor::where(chosen, zeros, P.rows);
    const Tensor gone = P.metric.full_like(P.metric.shape(), -kInf);
    const Tensor metric = Tensor::where(mask, gone, P.metric);
    // the generators that some member still has
    const std::vector<int64_t> some = aux_still_there(metric);
    P = BatchGenerators();
    if (some.empty()) {
        return;
    }
    const bool all = int64_t(some.size()) == metric.size(-1);
    P.rows = all ? rows : rows.take(some, -2);
    P.metric = all ? metric : metric.take(some, -1);
    // the least metric of those that did not leave
    const Tensor left = P.metric.scalar_op(Tensor::Binary::equal, -kInf);
    const Tensor most = P.metric.full_like(P.metric.shape(), kInf);
    P.least = Tensor::where(left, most, P.metric).min().item();
}

/// The mask of the longest prefix of the order of the metric (stable) with 4 ||sum of hats||^2 = 0,
/// the budget 0; the hat of g is |g| with its first largest entry set to 0.
Tensor aux_vanishing_prefix(const BatchGenerators &P) {
    const Tensor a = P.rows.detach().abs();
    const Tensor largest = a.argmax(-1, true).equal(a.arange_like(a.size(-1)));
    const Tensor hats = Tensor::where(largest, a.zeros_like(), a);
    // the sums in increasing order of the metric
    const Tensor order = P.metric.argsort(-1);
    const Tensor omega = aux_take_rows(hats, order).cumsum(-2).square().sum(-1) * 4.0;
    // the prefix ends at the first that is not zero, or is NaN
    const Tensor over = 1.0 - omega.scalar_op(Tensor::Binary::less_equal, 0.0);
    const Tensor prefix = over.cumsum(-1).scalar_op(Tensor::Binary::equal, 0.0);
    return prefix.take_along_axis(order.argsort(-1), -1);
}

/// P and then Q.
void aux_join(BatchGenerators &P, BatchGenerators Q) {
    if (P.size() == 0) {
        P = std::move(Q);
        return;
    }
    P.rows = Tensor::concat({P.rows, Q.rows}, -2);
    P.metric = Tensor::concat({P.metric, Q.metric}, -1);
    P.least = Q.least >= P.least ? P.least : Q.least;
}


// The enclosures ----------------------------------------------------------------------------------

/// The input as columns [u0, M] (..., n, 1 + p); zero generators only are none.
Tensor aux_input_columns(const BatchStepSystem &S) {
    const Tensor u = S.u0.expand_dims(-1);
    if (S.M.size(-2) == 0 || !priv_batch_any(S.M.detach().abs())) {
        return u;
    }
    const Tensor M = S.M.matrix_transpose();
    const Shape batch = aux_common_batch({u, M});
    return Tensor::concat({u.broadcast_to(aux_shape(batch, u.size(-2), 1)),
                           M.broadcast_to(aux_shape(batch, u.size(-2), M.size(-1)))},
                          -1);
}

/// The members with a constant input, and those whose curvature comes from the speed: `automatic`
/// is the speed for the former.
void aux_choose_curvature(const BatchStepSystem &S, alg::Curvature curvature, BatchLevel &L) {
    const Tensor u0 = priv_batch_exact(aux_row(S.u0));
    L.pushed = u0.scalar_op(Tensor::Binary::not_equal, 0.0).max(-1, true);
    L.speed = L.pushed;
    if (curvature != alg::Curvature::automatic) {
        L.speed = L.pushed.full_like(L.pushed.shape(), curvature == alg::Curvature::speed ? 1 : 0);
    }
}

/// 1 per member whose scales are positive and finite in the dtype of the sets.
Tensor aux_usable(const Tensor &s, DType dtype) {
    const Tensor own = s.to(dtype);
    const Tensor positive = own.scalar_op(Tensor::Binary::greater, 0.0);
    return positive.multiply(own.isfinite()).min(-2, true).to(s.dtype());
}

/// G, where a member needs it: one with a constant input or a curvature from the speed.
void aux_input_correction(BatchPowers &powers, double dt, BatchLevel &L) {
    const Tensor needed = L.pushed.maximum(L.speed);
    if (priv_batch_any(needed)) {
        L.G = priv_batch_correction_input(powers, L.s, dt);
        L.failed = L.failed.maximum(L.G.failed.multiply(needed));
    }
}

/// The enclosures from the series at dt.
BatchLevel aux_level(const BatchStepSystem &system, const Tensor &u, const Tensor &s, double dt,
                     alg::Curvature curvature) {
    // those that every member needs
    BatchPowers powers(system.A);
    BatchLevel L{s,
                 priv_batch_exp_ball(system.A, s, dt),
                 priv_batch_input_solution(powers, s, dt, u),
                 priv_batch_correction_state(powers, s, dt),
                 {},
                 {},
                 {},
                 {}};
    aux_choose_curvature(system, curvature, L);
    // a member is refused without one of them or without scales
    L.failed = L.ball.failed.maximum(1.0 - aux_usable(s, system.A.dtype()))
                   .maximum(L.input.failed)
                   .maximum(L.F.failed);
    // G, for the members with a constant input or a curvature from the speed
    aux_input_correction(powers, dt, L);
    return L;
}

/// The systems with A = 0 for those whose matrices are refused.
BatchStepSystem aux_without_refused(const BatchStepSystem &system, const BatchLevel &L) {
    Tensor refused = L.ball.failed.maximum(L.F.failed);
    if (L.G.failed.defined()) {
        refused = refused.maximum(L.G.failed);
    }
    BatchStepSystem S = system;
    S.A = Tensor::where(priv_batch_like(refused, S.A), S.A.zeros_like(), S.A);
    return S;
}


// What a step needs -------------------------------------------------------------------------------

BatchCarry aux_carry(const BatchLevel &L) {
    const Tensor s = priv_batch_like(L.s, L.ball.D);
    const Tensor norm = priv_batch_scaled_norm(L.ball.D, s) + L.ball.r;
    return {L.s, s.matrix_transpose(), s, L.ball.D.matrix_transpose(), L.ball.r, norm};
}

/// The input over a step for m generators of the state.
BatchDrift aux_drift(const BatchInput &input, int64_t m, const Tensor &scale) {
    BatchDrift D;
    // the constant input moves the center only
    const auto [w, half] = aux_mid(input.w_lo.matrix_transpose(), input.w_hi.matrix_transpose());
    const int64_t n = w.size(-1);
    D.rows = Tensor::concat({w, w.zeros_like(aux_shape(aux_batch(w), m + n, n))}, -2);
    D.gap = aux_scaled(half, scale);
    // the orders from the last one on, so that sums over them end at the first
    D.orders = int64_t(input.V.size());
    D.rho = input.rho.matrix_transpose();
    Tensor grown = D.rho.zeros_like();
    std::vector<Tensor> V;
    for (const Tensor &Vi : input.V) {
        const bool interval = V.empty() && input.V_lo.defined();
        V.insert(V.begin(), Vi.matrix_transpose());
        const Tensor size = interval ? input.V_lo.abs().maximum(Vi.abs()) : Vi.abs();
        grown = grown + size.sum(-1, true).matrix_transpose();
    }
    if (input.V_lo.defined()) {
        D.V_lo = input.V_lo.matrix_transpose();
    }
    if (!V.empty()) {
        D.V = Tensor::concat(V, -2);
        D.p = V.front().size(-2);
    }
    D.grown = aux_scaled(grown + D.rho, scale);
    return D;
}

/// The transposed midpoint and radius of a correction matrix.
std::pair<Tensor, Tensor> aux_correction_rows(const BatchCorrection &C) {
    auto [mid, half] = aux_mid(C.inf, C.sup);
    return {mid.matrix_transpose(), half.matrix_transpose()};
}

/// The parts of the curvature that need G: the speed's, and the box of G u0 for the members of a
/// constant input whose state is bent by F.
void aux_input_bend(const BatchStepSystem &S, const BatchCorrection &G, BatchBend &K) {
    std::tie(K.G, K.G_radius) = aux_correction_rows(G);
    K.AT = S.A.matrix_transpose();
    const Tensor u0 = aux_row(S.u0);
    const Shape zeros = aux_shape(aux_batch(u0), S.G.size(-2), u0.size(-1));
    K.u0 = Tensor::concat({u0, u0.zeros_like(zeros)}, -2);
    // the box is zero where the speed holds the input's share
    const Tensor lo = G.inf.multiply(u0), hi = G.sup.multiply(u0), by_state = 1.0 - K.speed;
    K.box_lo = lo.minimum(hi).sum(-1, true).matrix_transpose().multiply(by_state);
    K.box_hi = lo.maximum(hi).sum(-1, true).matrix_transpose().multiply(by_state);
}

/// The curvature over a step.
BatchBend aux_bend(const BatchStepSystem &S, const BatchLevel &L) {
    BatchBend K;
    std::tie(K.F, K.F_radius) = aux_correction_rows(L.F);
    const Tensor size = (K.F.abs() + K.F_radius).matrix_transpose();
    K.gamma = priv_batch_scaled_norm(size, priv_batch_like(L.s, S.A)) + 1.0;
    // which members take which part
    K.speed = priv_batch_like(L.speed, S.A);
    K.some_speed = priv_batch_any(L.speed);
    K.all_speed = aux_everywhere(L.speed);
    K.some_box = priv_batch_any(L.pushed.multiply(1.0 - L.speed));
    if (L.G.inf.defined()) {
        aux_input_bend(S, L.G, K);
    }
    return K;
}

/// The state at t = 0 for all members: the initial set, Phi = I, no errors and no input.
BatchState aux_start(const BatchStepSystem &S, const Tensor &I) {
    const Tensor c = aux_row(S.c);
    const Shape batch = aux_common_batch({S.A, c, S.G, aux_row(S.u0), S.M});
    const int64_t n = I.size(-1);
    BatchState X;
    X.rows = Tensor::concat({c.broadcast_to(aux_shape(batch, 1, n)),
                             S.G.broadcast_to(aux_shape(batch, S.G.size(-2), n)),
                             I.broadcast_to(aux_shape(batch, n, n))},
                            -2);
    X.h = I.zeros_like(aux_shape(batch, 1, 1));
    X.phi = X.beta = X.psi = X.rho = X.h;
    X.b = I.zeros_like(aux_shape(batch, 1, n));
    return X;
}


// The weight --------------------------------------------------------------------------------------

/// Tuning: the growth e^x of the scaled errors over the horizon above which a weight is tried.
constexpr double kWeightGrowth = 20.0;

/// The largest rate times step that the weight's carry takes, 2^29.
constexpr double kWeightRange = 536870912.0;

/// The members whose errors could grow by more than that: the logarithmic norm of A in the scales,
/// max_j a_jj + sum_k (|a_jk| s_k) / s_j over k != j, times the horizon.
std::vector<int64_t> aux_growing(const Tensor &A, const Tensor &s, double t_final) {
    const Tensor scaled = A.abs().multiply(s.matrix_transpose()).divide(s);
    const Tensor off = scaled.multiply(1.0 - A.eye_like(A.size(-1))).sum(-1, true);
    const Tensor growth = (A.diagonal() + off).max(-2, true) * t_final;
    return growth.scalar_op(Tensor::Binary::greater, kWeightGrowth).nonzero();
}

/// A system of the batch on the CPU: its index, its matrix and its scales.
struct CpuSystem {
    int64_t member;
    SparseMatrix A;
    std::vector<double> s;
};

/// The members of the batch of matrices; one copy from the device for all.
std::vector<CpuSystem> aux_systems(const Tensor &A, const Tensor &scales,
                                   const std::vector<int64_t> &members) {
    std::vector<CpuSystem> out;
    if (members.empty()) {
        return out;
    }
    const int64_t n = A.size(-1), count = A.numel() / (n * n);
    const Tensor some = A.detach().reshape({count, n, n}).take(members, 0).to("cpu");
    const std::vector<double> s = scales.reshape({count, n}).take(members, 0).data();
    out.reserve(members.size());
    for (int64_t k = 0; k < int64_t(members.size()); ++k) {
        out.push_back({members[std::size_t(k)],
                       SparseMatrix::from_dense(some.slice(0, k, k + 1).reshape({n, n})),
                       std::vector<double>(s.begin() + k * n, s.begin() + (k + 1) * n)});
    }
    return out;
}

/// The first proposal for the system that the certificate check accepts, else none.
LyapunovWeight aux_find_weight(const SparseMatrix &A, double t_final) {
    LyapunovWeight found;
    priv_lyapunov_propose(A, t_final, [&](LyapunovMethod method, double growth) {
        LyapunovWeight w = priv_lyapunov_solve(A, method, growth);
        const bool ok = !w.P.empty() && priv_lyapunov_certificate(A, w.P, w.L, w.a, w.growth).ok;
        if (ok) {
            found = std::move(w);
        }
        return ok;
    });
    return found;
}

/// The factors of the carry in the weight, one of each per system; for a system without a weight
/// the bound stays infinite, so the scaled errors are the smaller ones.
struct WeightFactors {
    std::vector<double> growth, enter, back, start, failed;

    explicit WeightFactors(std::size_t count)
        : growth(count, 1.0), enter(count, 1.0), back(count, 1.0), start(count, kInf),
          failed(count, 0.0) {}

    /// The factors of the system with an accepted weight.
    void set(const CpuSystem &S, const LyapunovCertificate &c, double dt) {
        const auto n = int64_t(S.s.size());
        double count = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            count = 1.0 + count;
        }
        const double up = lean_max_over(n, [&](int64_t i) { return S.s[std::size_t(i)]; });
        const double down = lean_max_over(n, [&](int64_t i) { return 1.0 / S.s[std::size_t(i)]; });
        const auto k = std::size_t(S.member);
        growth[k] = std::exp(c.rate * dt);
        enter[k] = (std::sqrt(c.upper) * std::sqrt(count)) * up;
        back[k] = std::sqrt(1.0 / c.lower) * down;
        start[k] = 0.0;
        failed[k] = c.rate * dt <= kWeightRange ? 0.0 : 1.0;
    }
};

/// The factors of the weights, each checked.
WeightFactors aux_factors(const Tensor &A, const Tensor &scales,
                          const std::vector<LyapunovWeight> &weights, double dt) {
    std::vector<int64_t> members;
    for (std::size_t k = 0; k < weights.size(); ++k) {
        if (!weights[k].P.empty()) {
            members.push_back(int64_t(k));
        }
    }
    WeightFactors f(weights.size());
    for (const CpuSystem &S : aux_systems(A, scales, members)) {
        const LyapunovWeight &w = weights[std::size_t(S.member)];
        const LyapunovCertificate c = priv_lyapunov_certificate(S.A, w.P, w.L, w.a, w.growth);
        if (c.ok) {
            f.set(S, c, dt);
        }
    }
    return f;
}


// The step ----------------------------------------------------------------------------------------

/// The state at the end of a step but for the input's generators and box.
BatchState aux_advance(const BatchState &X, const Tensor &mag, const Tensor &Phi_abs,
                       const BatchCarry &C, const BatchDrift &D, const BatchWeight &W) {
    BatchState Y;
    Y.rows = X.rows.matmul(C.DT) + D.rows;
    // the errors: the carried ones, the ball's and the constant input's
    const Tensor local = C.r.multiply(mag.divide(C.scale).max(-1, true));
    const Tensor scaled = Phi_abs.multiply(C.scale_column).divide(C.scale);
    const Tensor local_phi = C.r.multiply(scaled.sum(-2, true).max(-1, true));
    Y.h = C.norm.multiply(X.h) + local + D.gap;
    Y.phi = C.norm.multiply(X.phi) + local_phi;
    Y.rho = X.rho + X.phi.multiply(D.grown);
    // the same in the Lyapunov weight, where it is the smaller bound
    if (W.used) {
        Y.beta = W.growth.multiply(X.beta) + W.enter.multiply(local + D.gap);
        Y.psi = W.growth.multiply(X.psi) + W.enter.multiply(local_phi);
        Y.h = Y.h.minimum(Y.beta.multiply(W.back));
        Y.phi = Y.phi.minimum(Y.psi.multiply(W.back));
    }
    return Y;
}

/// The varying input over the step: its first order as generators of P, the row sums of the later
/// orders and the remainder in the box.
void aux_add_input(const BatchDrift &D, const Tensor &PhiT, const Tensor &Phi_abs,
                   BatchGenerators &P, Tensor &b) {
    if (D.orders == 0) {
        return;
    }
    const Tensor X = D.V.matmul(PhiT);
    const int64_t before = (D.orders - 1) * D.p;
    Tensor first = X.slice(-2, before, before + D.p), box;
    // of an interval order the upper ends are the generators, and the widths go to the box
    if (D.V_lo.defined()) {
        const BatchBox I =
            priv_batch_box_matmul({D.V_lo, D.V.slice(-2, before, before + D.p)}, {PhiT, PhiT});
        first = I.hi;
        box = (I.hi - I.lo).sum(-2, true);
    }
    if (D.orders > 1) {
        // per order the row sums, then their sum from the first order on
        Shape split = aux_shape(aux_batch(X), D.orders - 1, D.p);
        split.push_back(X.size(-1));
        const Tensor later = X.slice(-2, 0, before).abs().reshape(split).sum(-2).sum(-2, true);
        box = box.defined() ? box + later : later;
    }
    b = (box.defined() ? b + box : b) + D.rho.matmul(Phi_abs);
    priv_batch_append(P, first, b);
}

/// What the curvature adds to the segments between the ends: the rows M <c, G> and a radius.
struct Added {
    Tensor rows, radius;
};

Added aux_bent(const BatchBend &K, const Tensor &Z, const Tensor &mag) {
    Added by_state, by_speed;
    if (!K.all_speed) {
        by_state = {Z.matmul(K.F), mag.matmul(K.F_radius)};
    }
    // G (A <c, G> + u0), so that A c and u0 cancel near an equilibrium
    if (K.some_speed) {
        const Tensor v = Z.matmul(K.AT) + K.u0;
        by_speed = {v.matmul(K.G), v.abs().sum(-2, true).matmul(K.G_radius)};
    }
    if (!K.some_speed || K.all_speed) {
        return K.some_speed ? by_speed : by_state;
    }
    // each member its own
    return {Tensor::where(K.speed, by_speed.rows, by_state.rows),
            Tensor::where(K.speed, by_speed.radius, by_state.radius)};
}

/// The zonotope of the center row, the generators, those of the input and the box.
Zonotope aux_zonotope(const Tensor &center, std::vector<Tensor> generators,
                      const BatchGenerators &P, const Tensor &radius, const Tensor &I) {
    if (P.size() > 0) {
        generators.push_back(P.rows);
    }
    generators.push_back(radius.multiply(I));
    return Zonotope(center.squeeze(-2), Tensor::concat(generators, -2));
}

/// The set over the step from X to Y.
Zonotope aux_interval_set(const BatchState &X, const BatchState &Y, const Tensor &mag,
                          const BatchBend &K, const Tensor &scale, const Tensor &I) {
    const int64_t rows = X.rows.size(-2) - I.size(-1);
    const Tensor Z = X.rows.slice(-2, 0, rows), Z2 = Y.rows.slice(-2, 0, rows);
    // the linear combination of the ends, and the curvature
    const Tensor sum = (Z + Z2) * 0.5, difference = (Z - Z2) * 0.5;
    const Added bent = aux_bent(K, Z, mag);
    Tensor center = sum.slice(-2, 0, 1) + bent.rows.slice(-2, 0, 1);
    // the radius: the input, the curvature and the errors
    const Tensor error = Y.h + K.gamma.multiply(X.h) + Y.rho;
    Tensor radius =
        Y.b + aux_rows_from(bent.rows, 1).abs().sum(-2, true) + bent.radius + scale.multiply(error);
    if (K.some_box) {
        auto [mid, half] = aux_mid(center + K.box_lo, center + K.box_hi);
        center = std::move(mid);
        radius = radius + half;
    }
    const std::vector<Tensor> generators{aux_rows_from(sum, 1), aux_rows_from(difference, 1),
                                         difference.slice(-2, 0, 1)};
    return aux_zonotope(center, generators, Y.P, radius, I);
}

/// The set at the state Y.
Zonotope aux_point_set(const BatchState &Y, const Tensor &scale, const Tensor &I) {
    const int64_t rows = Y.rows.size(-2) - I.size(-1);
    return aux_zonotope(Y.rows.slice(-2, 0, 1), {Y.rows.slice(-2, 1, rows)}, Y.P,
                        Y.b + scale.multiply(Y.h + Y.rho), I);
}


// The members -------------------------------------------------------------------------------------

/// The index of the member k of the batch: "3", or "(1, 0)" for several axes.
std::string aux_index(int64_t k, const Shape &batch) {
    std::string out;
    for (int64_t i = batch.size(); i-- > 0;) {
        out = std::to_string(k % batch[i]) + (out.empty() ? "" : ", ") + out;
        k /= batch[i];
    }
    return batch.size() > 1 ? "(" + out + ")" : out;
}

/// The first five members by their indices.
std::string aux_names(const std::vector<int64_t> &members, const Shape &batch) {
    std::string text;
    for (std::size_t k = 0; k < std::min<std::size_t>(members.size(), 5); ++k) {
        text += (k == 0 ? "" : ", ") + aux_index(members[k], batch);
    }
    return text + (members.size() > 5 ? ", ..." : "");
}

/// The sum of all entries of Z, which is not finite if one of them is not.
Tensor aux_sum(const Zonotope &Z) {
    return Z.center().detach().sum() + Z.generators().detach().sum();
}

/// The mask (..., 1, 1) of the members of Z with an entry that is not finite.
Tensor aux_not_finite(const Zonotope &Z) {
    const Tensor c = Z.center().detach().isfinite().min(-1, true).expand_dims(-2);
    const Tensor G = Z.generators().detach().isfinite().min(-1, true).min(-2, true);
    return 1.0 - c.multiply(G);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The enclosures ----------------------------------------------------------------------------------

BatchLevel priv_batch_level(const BatchStepSystem &system, double dt, alg::Curvature curvature) {
    // 1. the enclosures from the series at dt
    const Tensor s = priv_batch_scales(system.A), u = aux_input_columns(system);
    BatchLevel L = aux_level(system, u, s, dt, curvature);
    // 2. no member is refused: these are they
    if (!priv_batch_any(L.failed)) {
        return L;
    }
    // 3. the values of a refused system overflow, and a gradient through them is NaN for all
    if (system.A.requires_grad() && system.A.ndim() > 2) {
        const Tensor failed = L.failed;
        L = aux_level(aux_without_refused(system, L), u, s, dt, curvature);
        L.failed = failed;
    }
    // 4. the refused members from substeps
    priv_batch_substeps(system.A, u, dt, aux_usable(s, system.A.dtype()), L);
    return L;
}


// The reduction -----------------------------------------------------------------------------------

void priv_batch_append(BatchGenerators &P, const Tensor &added, Tensor &b) {
    // 1. the new generators with their metrics
    BatchGenerators more = aux_with_metric(added);
    // 2. those along an axis join the box
    if (!(more.least > 0.0)) {
        aux_leave(more, more.metric.scalar_op(Tensor::Binary::less_equal, 0.0), b);
    }
    // 3. nothing is left to append
    if (more.size() == 0) {
        return;
    }
    // 4. the others are appended
    aux_join(P, std::move(more));
    // 5. the prefix of generators whose squares vanish joins the box, if there can be one
    if (!(P.least > aux_vanishing(P.rows))) {
        aux_leave(P, aux_vanishing_prefix(P), b);
    }
}

void priv_batch_limit(BatchGenerators &P, int64_t count, Tensor &b) {
    // 1. nothing leaves within the count
    if (P.size() <= count) {
        return;
    }
    // 2. the first of the increasing order of the metric (stable) leave, zero generators before all
    const Tensor order = P.metric.argsort(-1);
    const Tensor out = order.slice(-1, 0, P.size() - count).sort(-1);
    b = b + aux_fold_rows(aux_take_rows(P.rows, out).abs());
    // 3. the others stay as they are
    const Tensor stay = order.slice(-1, P.size() - count, P.size()).sort(-1);
    P = count == 0 ? BatchGenerators()
                   : BatchGenerators{aux_take_rows(P.rows, stay),
                                     P.metric.take_along_axis(stay, -1), P.least};
}


// The steps ---------------------------------------------------------------------------------------

BatchStepper::BatchStepper(const BatchStepSystem &system, double time_step,
                           alg::Curvature curvature, int64_t count)
    : A_(system.A), I_(system.A.eye_like(system.A.size(-1))), dt_(time_step), count_(count),
      state_(aux_start(system, I_)) {
    // 1. the enclosures over a step, or none for a member
    const BatchLevel L = priv_batch_level(system, dt_, curvature);
    failed_ = L.failed;
    // 2. what a step needs of them
    carry_ = aux_carry(L);
    drift_ = aux_drift(L.input, system.G.size(-2), carry_.scale);
    bend_ = aux_bend(system, L);
}

Shape BatchStepper::batch() const {
    // 1. those of the state
    return aux_batch(state_.h);
}

void BatchStepper::find_weights(double t_final) {
    // 1. the systems whose errors could grow
    const std::vector<int64_t> members = aux_growing(priv_batch_exact(A_), carry_.s, t_final);
    std::vector<LyapunovWeight> weights(std::size_t(aux_batch(A_).numel()));
    // 2. the weight of each, a choice
    for (const CpuSystem &S : aux_systems(A_, carry_.s, members)) {
        weights[std::size_t(S.member)] = aux_find_weight(S.A, t_final);
    }
    // 3. the carry in them
    set_weights(weights);
}

void BatchStepper::set_weights(const std::vector<LyapunovWeight> &weights) {
    // 1. whether a system has one
    weight_.used = std::any_of(weights.begin(), weights.end(),
                               [](const LyapunovWeight &w) { return !w.P.empty(); });
    // 2. without a weight the errors are carried in the scales only
    if (!weight_.used) {
        return;
    }
    // 3. the check of every weight and the factors of its carry
    const WeightFactors f = aux_factors(A_, carry_.s, weights, dt_);
    const Shape shape = aux_shape(aux_batch(A_), 1, 1);
    // 4. per member
    weight_ = {true, Tensor::like(A_, f.growth, shape), Tensor::like(A_, f.enter, shape),
               Tensor::like(A_, f.back, shape)};
    state_.beta = state_.psi = state_.h + Tensor::like(A_, f.start, shape);
    // 5. the members whose step is out of the range of their weight
    failed_ = failed_.maximum(Tensor::like(failed_, f.failed, shape));
}

BatchStepSets BatchStepper::next() {
    // 1. the magnitudes of the zonotope and of Phi'
    const int64_t rows = state_.rows.size(-2) - I_.size(-1);
    const Tensor magnitudes = state_.rows.abs(), Phi_abs = aux_rows_from(magnitudes, rows);
    const Tensor mag = magnitudes.slice(-2, 0, rows).sum(-2, true);
    // 2. the state at the end of the step, with the varying input's generators and box
    BatchState end = aux_advance(state_, mag, Phi_abs, carry_, drift_, weight_);
    std::tie(end.P, end.b) = std::pair(std::move(state_.P), state_.b);
    aux_add_input(drift_, aux_rows_from(state_.rows, rows), Phi_abs, end.P, end.b);
    // 3. the sets, with every generator that the step added
    BatchStepSets sets{aux_interval_set(state_, end, mag, bend_, carry_.scale, I_),
                       aux_point_set(end, carry_.scale, I_)};
    // 4. the state that is carried, reduced to the order
    priv_batch_limit(end.P, count_, end.b);
    state_ = std::move(end);
    return sets;
}


// The members -------------------------------------------------------------------------------------

std::string priv_batch_members(const Tensor &mask) {
    // 1. no batch, no names
    if (mask.ndim() <= 2) {
        return "";
    }
    // 2. the members of the mask in one phrase
    const std::vector<int64_t> members = mask.nonzero();
    return (members.size() > 1 ? " (members " : " (member ") + aux_names(members, aux_batch(mask)) +
           " of the batch)";
}

std::string priv_batch_not_finite(const BatchStepSets &sets) {
    // 1. one number for the set at the end and the one over the step: if finite, so are they
    if (std::isfinite((aux_sum(sets.point) + aux_sum(sets.interval)).item())) {
        return "";
    }
    // 2. else the members, unless finite entries have a sum that is not
    const Tensor bad = aux_not_finite(sets.point).maximum(aux_not_finite(sets.interval));
    return priv_batch_any(bad) ? "a set of the step is not finite" + priv_batch_members(bad) : "";
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
