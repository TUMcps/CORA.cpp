// priv_batch_substeps - the enclosures of the members whose step is too large, from substeps
//
// The refused members of one halving count k run together: the series at h = 2^-k dt, the nodes
// j h by k doublings on the axis before the matrices, and the enclosures of dt as hulls and sums
// over that axis. The radii are choices, in float64 without a gradient (priv_batch_exact).
//
// Syntax:
//           priv_batch_substeps(A, u, dt, usable, L);
//
// Inputs:
//           A - (..., n, n) system matrices
//           u - (..., n, 1 + p) the constant input u0 and the generators M of the varying one
//           dt - step size, positive
//           usable - (..., 1, 1), 1 for a member with scales
//           L - the enclosures of dt; those with L.failed are refused
//
// Outputs:
//           L - with the enclosures from substeps for the refused members
//
// See also: priv_batch_step, priv_verify_substeps
//
// References: none (the composition from substeps is not from a paper)

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the substeps of the sound steps for a batch
// CORA.cpp: coracpp/linearSys/reach_standard_sound
// CORALean: ContDynamics/LinearSys/Operations/VerifyZonoLevelSubstepsFloat.lean
// CORALean: ContDynamics/LinearSys/Operations/SubstepNodesFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_batch_substeps.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_batch_series.h"
#include "dynamics/linear_sys/private/priv_batch_step.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Interval matrices and matrices with a radius ----------------------------------------------------

constexpr int kSubstepHalvings = 16; // the halving counts tried

/// A matrix within r of M in the norm of the scales.
struct Ball {
    Tensor M; ///< (..., n, n)
    Tensor r; ///< (..., 1, 1), a choice
};

/// The nodes j h on the axis -3: e^{A j h} and the integral of e^{As} over [0, j h].
struct Nodes {
    Ball E, G;
};

/// k exact halvings of x.
double aux_halved(int k, double x) {
    for (int i = 0; i < k; ++i) {
        x = x * 0.5;
    }
    return x;
}

BatchBox aux_plus(const BatchBox &X, const BatchBox &Y) { return {X.lo + Y.lo, X.hi + Y.hi}; }

/// The norm of the width of the box in the scales.
Tensor aux_width_norm(const BatchBox &X, const Tensor &s) {
    return priv_batch_scaled_norm(priv_batch_exact(X.hi) - priv_batch_exact(X.lo), s);
}

/// The box of the ball: the entry (i, j) within r s_i / s_j.
BatchBox aux_ball_box(const Tensor &s, const Ball &X) {
    const Tensor w = priv_batch_like(X.r.multiply(s.divide(s.matrix_transpose())), X.M);
    return {X.M - w, X.M + w};
}

/// The entry of the largest magnitude.
Tensor aux_magnitude(const BatchBox &X) { return X.lo.abs().maximum(X.hi.abs()); }

/// The matrix without the axis of the nodes.
BatchBox aux_single(const BatchBox &X) { return {X.lo.squeeze(-3), X.hi.squeeze(-3)}; }


// The nodes ---------------------------------------------------------------------------------------

/// LinearSys.step_ballMul.
Ball aux_ball_mul(const Tensor &s, const Ball &X, const Ball &Y) {
    const Tensor M = X.M.matmul(Y.M);
    const Tensor x = priv_batch_scaled_norm(priv_batch_exact(X.M), s),
                 y = priv_batch_scaled_norm(priv_batch_exact(Y.M), s);
    const Tensor r = (x + X.r).multiply(Y.r) + X.r.multiply(y);
    return {M, r + aux_width_norm({M, M}, s)};
}

/// LinearSys.step_ballAdd.
Ball aux_ball_add(const Tensor &s, const Ball &X, const Ball &Y) {
    const Tensor M = X.M + Y.M;
    return {M, X.r + Y.r + aux_width_norm({M, M}, s)};
}

/// LinearSys.step_substepShift: the nodes t shifted by the node tau.
Nodes aux_shift(const Tensor &s, const Nodes &tau, const Nodes &t) {
    return {aux_ball_mul(s, t.E, tau.E), aux_ball_add(s, tau.G, aux_ball_mul(s, tau.E, t.G))};
}

/// The nodes of T, then those of X.
Ball aux_append(const Ball &T, const Ball &X) {
    return {Tensor::concat({T.M, X.M}, -3), Tensor::concat({T.r, X.r}, -3)};
}

/// LinearSys.step_substepIntegral: the input's solution at h with the generators I, as a matrix and
/// the norm of its width.
Ball aux_integral(BatchPowers &P, const Tensor &s, double h, Tensor &failed) {
    const Tensor I = P.A().eye_like(P.A().size(-1));
    const BatchInput X =
        priv_batch_input_solution(P, s, h, Tensor::concat({I.slice(-1, 0, 1) * 0.0, I}, -1));
    failed = failed.maximum(X.failed);
    Tensor sum = P.A().zeros_like();
    for (const Tensor &V : X.V) {
        sum = sum + V;
    }
    const BatchBox box{sum - X.rho, sum + X.rho};
    return {box.hi, aux_width_norm(box, s)};
}

/// The series at the substep h = 2^-k dt; the matrices with an axis for the nodes.
struct AtSubstep {
    Tensor A, s; ///< the systems and their scales, without that axis
    double dt;
    int k;
    Nodes end; ///< e^{A h} and its integral
    BatchInput input;
    BatchBox F, G;
    Tensor failed;
};

AtSubstep aux_at_substep(const Tensor &A, const Tensor &s, const Tensor &u, double dt, int k) {
    const double h = aux_halved(k, dt);
    BatchPowers P(A);
    // the ball, the input and the curvature at h, each may refuse a member
    const BatchBall ball = priv_batch_exp_ball(A, s, h);
    BatchInput input = priv_batch_input_solution(P, s, h, u);
    const BatchCorrection F = priv_batch_correction_state(P, s, h),
                          G = priv_batch_correction_input(P, s, h);
    Tensor failed = ball.failed.maximum(input.failed).maximum(F.failed).maximum(G.failed);
    // the integral, and all matrices with an axis for the nodes
    const Ball integral = aux_integral(P, s, h, failed);
    auto node = [](const Tensor &t) { return t.expand_dims(-3); };
    return {A,
            s,
            dt,
            k,
            {{node(ball.D), node(priv_batch_exact(ball.r))}, {node(integral.M), node(integral.r)}},
            std::move(input),
            {node(F.inf), node(F.sup)},
            {node(G.inf), node(G.sup)},
            std::move(failed)};
}

/// LinearSys.substepNodesFloat: the 2^k nodes below the end by k doublings; at.end is then the end.
Nodes aux_nodes(AtSubstep &at) {
    const Tensor s = at.s.expand_dims(-3), &M = at.end.E.M, zero = at.end.E.r.zeros_like();
    const Tensor I = M.eye_like(M.size(-1)).broadcast_to(M.shape());
    Nodes T{{I, zero}, {M.zeros_like(), zero}};
    for (int i = 0; i < at.k; ++i) {
        const Nodes upper = aux_shift(s, at.end, T);
        T = {aux_append(T.E, upper.E), aux_append(T.G, upper.G)};
        // the end's exponential is computed anew, not squared
        at.end = aux_shift(s, at.end, at.end);
        const BatchBall ball = priv_batch_exp_ball(at.A, at.s, aux_halved(at.k - (i + 1), at.dt));
        at.end.E = {ball.D.expand_dims(-3), priv_batch_exact(ball.r).expand_dims(-3)};
        at.failed = at.failed.maximum(ball.failed);
    }
    return T;
}


// Over the step -----------------------------------------------------------------------------------

/// LinearSys.step_hullZero: the hull of 0 and the matrices of the nodes.
BatchBox aux_hull(const BatchBox &X) {
    const Tensor lo = X.lo.min(-3), hi = X.hi.max(-3);
    return {lo.zeros_like().minimum(lo), hi.zeros_like().maximum(hi)};
}

/// LinearSys.step_substepCurvature: the hull of X_j - theta_j Y over the nodes j, theta_j = j / N,
/// plus the hull of the substep's curvature Fh carried to the nodes by Es.
BatchBox aux_curvature(const BatchBox &X, const BatchBox &Es, const BatchBox &Fh, const BatchBox &Y,
                       const Tensor &theta) {
    const Tensor minus = -theta;
    return aux_plus(aux_hull(aux_plus(X, priv_batch_box_times({minus, minus}, Y))),
                    aux_hull(priv_batch_box_matmul(Es, Fh)));
}

/// LinearSys.step_substepInput: the input over the step from that of the substep.
BatchInput aux_input(const AtSubstep &at, const BatchBox &Es, const BatchBox &G, const Tensor &u) {
    const Tensor u0 = u.slice(-1, 0, 1);
    const BatchBox w = priv_batch_box_matmul(G, {u0, u0});
    BatchInput out{w.lo, w.hi, {}, {}, at.failed, {}};
    // the later orders at h and the remainder, carried by the nodes
    Tensor rest = at.input.rho;
    for (std::size_t i = 1; i < at.input.V.size(); ++i) {
        rest = rest + at.input.V[i].abs().sum(-1, true);
    }
    Tensor over = aux_magnitude(Es).matmul(rest.expand_dims(-3));
    // the first order at h against its mean over the nodes
    if (u.size(-1) > 1) {
        const Tensor M = u.slice(-1, 1, u.size(-1));
        const BatchBox mean = priv_batch_box_matmul(G, {M, M});
        const Tensor c = mean.lo.full_like({1, 1}, -aux_halved(at.k, 1.0));
        const BatchBox share = priv_batch_box_times({c, c}, mean);
        const Tensor first =
            at.input.V.empty() ? mean.lo.zeros_like() : at.input.V.front().expand_dims(-3);
        const BatchBox X = aux_plus(priv_batch_box_matmul(Es, {first, first}),
                                    {share.lo.expand_dims(-3), share.hi.expand_dims(-3)});
        over = aux_magnitude(X).sum(-1, true) + over;
        out.V = {mean.hi};
        out.V_lo = mean.lo;
    }
    // the sum over the nodes from the first one on
    out.rho = over.flip(-3).sum(-3);
    return out;
}

/// The enclosures of dt from the substeps.
struct Composed {
    Tensor D, r;
    BatchInput input;
    BatchBox F, G;
};

Composed aux_compose(AtSubstep at, const Tensor &u) {
    const Nodes T = aux_nodes(at);
    const Tensor s = at.s.expand_dims(-3);
    const BatchBox Es = aux_ball_box(s, T.E), E = aux_ball_box(s, at.end.E),
                   G = aux_ball_box(s, at.end.G);
    // theta_j = j / N, exact
    const int64_t N = T.E.M.size(-3);
    const Tensor theta = at.A.arange_like(N).reshape({N, 1, 1}) * aux_halved(at.k, 1.0);
    // the deviations e^{A j h} - (1 - theta_j) I and the integrals
    const Tensor back = -(1.0 - theta), I = at.A.eye_like(at.A.size(-1));
    const BatchBox deviation = aux_plus(Es, priv_batch_box_times({back, back}, {I, I}));
    return {at.end.E.M.squeeze(-3), at.end.E.r.squeeze(-3), aux_input(at, Es, aux_single(G), u),
            aux_curvature(deviation, Es, at.F, E, theta),
            aux_curvature(aux_ball_box(s, T.G), Es, at.G, G, theta)};
}


// The members -------------------------------------------------------------------------------------

/// The shape of the batch with the last two sizes of t.
Shape aux_batched(const Shape &batch, const Tensor &t) {
    Shape out = batch;
    out.push_back(t.size(-2));
    out.push_back(t.size(-1));
    return out;
}

/// Members of the batch that are computed together: one system matrix with its whole batch of
/// inputs, or some systems of a batch.
struct Group {
    Shape batch;
    Tensor mask;                  ///< (..., 1, 1), 1 for the members
    std::vector<int64_t> members; ///< their flat indices; empty: the whole batch
    std::vector<int64_t> slot;    ///< per member of the batch its place in `members`, else 0

    /// The matrices of the members.
    Tensor take(const Tensor &t) const {
        return members.empty() ? t
                               : t.broadcast_to(aux_batched(batch, t))
                                     .reshape({batch.numel(), t.size(-2), t.size(-1)})
                                     .take(members, 0);
    }

    /// `old` with the matrices of the members replaced.
    Tensor put(const Tensor &old, const Tensor &mine) const {
        const Tensor full =
            members.empty() ? mine : mine.take(slot, 0).reshape(aux_batched(batch, mine));
        // no trace of the refused values where all are replaced, as a gradient through them is NaN
        return priv_batch_any(1.0 - mask) ? Tensor::where(priv_batch_like(mask, full), full, old)
                                          : full;
    }

    void replace(BatchCorrection &C, const BatchBox &mine) const {
        C.inf = put(C.inf, mine.lo);
        C.sup = put(C.sup, mine.hi);
    }
};

/// The least k in 1..16 with 2^-k nu at most 1, 0 for none.
int aux_halvings(double nu) {
    for (int k = 1; k <= kSubstepHalvings; ++k) {
        if (aux_halved(k, nu) <= 1.0) {
            return k;
        }
    }
    return 0;
}

/// The refused members per k = 0..16; one system matrix has one k.
std::vector<Group> aux_groups(const Tensor &A, double dt, const Tensor &usable,
                              const BatchLevel &L) {
    const Tensor wanted = L.failed.multiply(usable);
    Shape batch;
    for (int64_t i = 0; i + 2 < wanted.ndim(); ++i) {
        batch.push_back(wanted.shape()[i]);
    }
    const Tensor nu = priv_batch_scaled_norm(priv_batch_exact(A), L.s) * dt;
    std::vector<Group> groups(kSubstepHalvings + 1);
    if (A.ndim() == 2) {
        const auto k = std::size_t(aux_halvings(nu.item()));
        groups[k] = {batch, wanted, {}, {}};
        return groups;
    }
    // the place of every member in its group
    const std::vector<double> norms = nu.broadcast_to(wanted.shape()).data(),
                              refused = wanted.data();
    std::vector<std::vector<double>> masks(groups.size(), std::vector<double>(norms.size(), 0.0));
    for (std::size_t i = 0; i < norms.size(); ++i) {
        if (refused[i] != 0) {
            const auto k = std::size_t(aux_halvings(norms[i]));
            groups[k].slot.resize(norms.size(), 0);
            groups[k].slot[i] = int64_t(groups[k].members.size());
            groups[k].members.push_back(int64_t(i));
            masks[k][i] = 1.0;
        }
    }
    for (std::size_t k = 0; k < groups.size(); ++k) {
        groups[k].batch = batch;
        groups[k].mask = Tensor::like(wanted, masks[k], wanted.shape());
    }
    return groups;
}

/// The input's solution with that of the members: one order, an interval matrix.
void aux_put_input(const Group &g, const BatchInput &mine, BatchInput &all) {
    all.w_lo = g.put(all.w_lo, mine.w_lo);
    all.w_hi = g.put(all.w_hi, mine.w_hi);
    all.rho = g.put(all.rho, mine.rho);
    if (mine.V.empty()) {
        return;
    }
    const Tensor &hi = mine.V.front();
    if (all.V.empty()) {
        all.V.push_back(hi.zeros_like({hi.size(-2), hi.size(-1)}));
    }
    all.V_lo = g.put(all.V_lo.defined() ? all.V_lo : all.V.front(), mine.V_lo);
    all.V.front() = g.put(all.V.front(), hi);
    for (std::size_t i = 1; i < all.V.size(); ++i) {
        all.V[i] = g.put(all.V[i], hi.zeros_like());
    }
}

/// The enclosures of the members in place of the refused ones.
void aux_put(const Group &g, const Composed &C, BatchLevel &L) {
    L.ball.D = g.put(L.ball.D, C.D);
    L.ball.r = g.put(L.ball.r, priv_batch_like(C.r, C.D));
    aux_put_input(g, C.input, L.input);
    g.replace(L.F, C.F);
    if (L.G.inf.defined()) {
        g.replace(L.G, C.G);
    }
    L.failed = g.put(L.failed, C.input.failed);
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_batch_substeps(const Tensor &A, const Tensor &u, double dt, const Tensor &usable,
                         BatchLevel &L) {
    // 1. the refused members by their halving count
    const std::vector<Group> groups = aux_groups(A, dt, usable, L);
    // 2. the members of each count; those of the count 0 stay refused
    for (int k = 1; k <= kSubstepHalvings; ++k) {
        const Group &g = groups[std::size_t(k)];
        if (!g.mask.defined() || !priv_batch_any(g.mask)) {
            continue;
        }
        // 2.a: their enclosures from the substeps, in place of the refused ones
        const Tensor own = g.take(u);
        aux_put(g, aux_compose(aux_at_substep(g.take(A), g.take(L.s), own, dt, k), own), L);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
