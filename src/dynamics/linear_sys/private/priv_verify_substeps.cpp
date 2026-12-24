// priv_verify_substeps - the enclosures of a step size that are refused at once, from substeps
//
// Where the series of a step size dt do not pass their tests (||A|| dt large), CORALean takes the
// substep h = 2^-k dt with balanced norm of A h at most 1, the matrices e^{A j h} and
// int_0^{j h} e^{As} ds at the N = 2^k nodes by doubling, and composes the enclosures of dt from
// them (verifyZonoLevelSubstepsFloat). Bit for bit at nearest.
//
// Syntax:
//           auto L = priv_verify_substeps(powers, A, s, input, dt, full);
//
// Inputs:
//           powers - the powers of A
//           A - system matrix (n, n)
//           s - balance scales of A
//           input - [B uc], [B GU] and whether they are nonzero
//           dt - step size
//           full - whether the curvatures F and G are bounded
//
// Outputs:
//           L - the enclosures of dt, empty if there is no k <= 16 or a part is refused
//
// See also: priv_verify_zonotope_step.h
//
// References: none (the composition from substeps is not from a paper)

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_verifyRA_zonotope.m
// CORALean: ContDynamics/LinearSys/Operations/VerifyZonoLevelSubstepsFloat.lean
// CORALean: ContDynamics/LinearSys/Operations/SubstepNodesFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_verify_substeps.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"
#include "dynamics/linear_sys/private/priv_verify_correction.h"
#include "dynamics/linear_sys/private/priv_verify_exp_ball.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Interval matrices and matrices with a radius ---------------------------------------------------

using Vec = std::vector<double>;

/// An interval matrix, row-major.
struct Box {
    Vec lo, hi;
};

/// A matrix with a radius r: ||S^-1 (X - M) S|| <= r.
struct Ball {
    Vec M;
    double r = 0;
};

/// A node j h: E ~ e^{A j h}, G ~ int_0^{jh} e^{As} ds, theta ~ j / N.
struct Node {
    Ball E, G;
    double theta = 0;
};

/// The substeps of a step size: h = 2^-k dt, the enclosures of h and its integral.
struct Substeps {
    int k = 0;
    double h = 0;
    int64_t n = 0;
};


// Matrices ----------------------------------------------------------------------------------------

/// k exact halvings of x.
double aux_half_pow(int k, double x) {
    for (int i = 0; i < k; ++i) {
        x = lean_half_rounded(x);
    }
    return x;
}

/// (a, m) (m, b), the products at nearest, each entry summed from the last index.
Box aux_mul(const Box &X, const Box &Y, int64_t a, int64_t m, int64_t b) {
    Box out{Vec(std::size_t(a * b), 0.0), Vec(std::size_t(a * b), 0.0)};
    for (int64_t i = 0; i < a; ++i) {
        for (int64_t k = m - 1; k >= 0; --k) {
            const std::size_t x = std::size_t(i * m + k);
            for (int64_t j = 0; j < b; ++j) {
                const std::size_t e = std::size_t(i * b + j), y = std::size_t(k * b + j);
                out.lo[e] = lean_mul_lo(X.lo[x], X.hi[x], Y.lo[y], Y.hi[y]) + out.lo[e];
                out.hi[e] = lean_mul_hi(X.lo[x], X.hi[x], Y.lo[y], Y.hi[y]) + out.hi[e];
            }
        }
    }
    return out;
}

Box aux_plus(Box X, const Box &Y) {
    for (std::size_t e = 0; e < X.lo.size(); ++e) {
        X.lo[e] = X.lo[e] + Y.lo[e];
        X.hi[e] = X.hi[e] + Y.hi[e];
    }
    return X;
}

/// The interval [lo, hi] times X.
Box aux_times(double lo, double hi, Box X) {
    for (std::size_t e = 0; e < X.lo.size(); ++e) {
        const double a = X.lo[e], b = X.hi[e];
        X.lo[e] = lean_mul_lo(lo, hi, a, b);
        X.hi[e] = lean_mul_hi(lo, hi, a, b);
    }
    return X;
}

Box aux_point(const Vec &M) { return {M, M}; }

Vec aux_identity(int64_t n, double d) {
    Vec I(std::size_t(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        I[std::size_t(i * n + i)] = d;
    }
    return I;
}

/// The balanced norm of the widths hi - lo.
double aux_width_norm(const Vec &lo, const Vec &hi, const Vec &s, int64_t n) {
    Vec w(lo.size());
    for (std::size_t e = 0; e < w.size(); ++e) {
        w[e] = hi[e] - lo[e];
    }
    return priv_verify_scaled_norm_up(w, s, n);
}


// The substeps and the nodes ----------------------------------------------------------------------

/// LinearSys.step_ballMul.
Ball aux_ball_mul(const Vec &s, const Ball &X, const Ball &Y, int64_t n) {
    Box Q = aux_mul(aux_point(X.M), aux_point(Y.M), n, n, n);
    const double w = aux_width_norm(Q.lo, Q.hi, s, n);
    const double r = (((priv_verify_scaled_norm_up(X.M, s, n) + X.r) * Y.r) +
                      (X.r * priv_verify_scaled_norm_up(Y.M, s, n))) +
                     w;
    return {std::move(Q.hi), r};
}

/// LinearSys.step_ballAdd.
Ball aux_ball_add(const Vec &s, const Ball &X, const Ball &Y, int64_t n) {
    Box Q = aux_plus(aux_point(X.M), aux_point(Y.M));
    const double w = aux_width_norm(Q.lo, Q.hi, s, n);
    return {std::move(Q.hi), (X.r + Y.r) + w};
}

/// LinearSys.step_substepShift: the node t shifted by tau.
Node aux_shift(const Vec &s, const Node &tau, const Node &t, int64_t n) {
    return {aux_ball_mul(s, t.E, tau.E, n),
            aux_ball_add(s, tau.G, aux_ball_mul(s, tau.E, t.G, n), n), t.theta + tau.theta};
}

/// LinearSys.step_substepIntegral: the input's solution at h with generators I, as a matrix and
/// the balanced norm of its width.
std::optional<Ball> aux_integral(VerifyPowers &P, const Vec &s, double h, int64_t n) {
    const std::optional<VerifyInputSolution> I = priv_verify_input_solution(
        P, s, h, Vec(std::size_t(n), 0.0), aux_identity(n, 1.0), n, true);
    if (!I) {
        return std::nullopt;
    }
    Vec lo(std::size_t(n * n)), hi(std::size_t(n * n));
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            const std::size_t e = std::size_t(i * n + j);
            lo[e] = I->Vs[e] - I->rho[i];
            hi[e] = I->Vs[e] + I->rho[i];
        }
    }
    const double w = aux_width_norm(lo, hi, s, n);
    return Ball{std::move(hi), w};
}

/// LinearSys.substepNodesFloat: the N nodes below the end, and the end, by k doublings.
std::optional<std::pair<std::vector<Node>, Node>>
aux_nodes(const Tensor &A, const Vec &s, double dt, const Substeps &sub, Ball E, Ball G) {
    const int64_t n = sub.n;
    std::vector<Node> T{{{aux_identity(n, 1.0), 0.0}, {Vec(std::size_t(n * n), 0.0), 0.0}, 0.0}};
    Node end{std::move(E), std::move(G), aux_half_pow(sub.k, 1.0)};
    for (int i = 0; i < sub.k; ++i) {
        // the end's exponential is computed anew, not squared
        const std::optional<VerifyExpBall> ball =
            priv_verify_exp_ball(A, s, aux_half_pow(sub.k - (i + 1), dt));
        if (!ball) {
            return std::nullopt;
        }
        const std::size_t count = T.size();
        T.reserve(2 * count);
        for (std::size_t j = 0; j < count; ++j) {
            T.push_back(aux_shift(s, end, T[j], n));
        }
        end = aux_shift(s, end, end, n);
        end.E = {ball->D.data(), ball->r};
    }
    return std::pair{std::move(T), std::move(end)};
}


// Over the step -----------------------------------------------------------------------------------

/// LinearSys.step_ballBox: the box of a matrix with a radius.
Box aux_ball_box(const Vec &s, const Ball &X, int64_t n) {
    Box out{Vec(X.M.size()), Vec(X.M.size())};
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            const std::size_t e = std::size_t(i * n + j);
            const double w = X.r * (s[i] / s[j]);
            out.lo[e] = X.M[e] - w;
            out.hi[e] = X.M[e] + w;
        }
    }
    return out;
}

/// LinearSys.step_hullZero, one matrix more.
void aux_hull(Box &acc, const Box &I) {
    for (std::size_t e = 0; e < acc.lo.size(); ++e) {
        acc.lo[e] = lean_minimum(acc.lo[e], I.lo[e]);
        acc.hi[e] = lean_maximum(acc.hi[e], I.hi[e]);
    }
}

/// LinearSys.step_substepCurvature over the nodes: the hull of D_j = X_j - theta_j Y, plus the
/// hull of the substep's curvature Fh carried to the nodes. X_j: the node's deviation.
template <class Deviation>
Box aux_curvature(const std::vector<Node> &T, const std::vector<Box> &Es, const Box &Fh,
                  const Box &Y, const Deviation &deviation, int64_t n) {
    const Vec zero(std::size_t(n * n), 0.0);
    Box D{zero, zero}, F{zero, zero};
    for (std::size_t j = 0; j < T.size(); ++j) {
        const double theta = T[j].theta;
        aux_hull(D, aux_plus(deviation(j), aux_times(-theta, -theta, Y)));
        aux_hull(F, aux_mul(Es[j], Fh, n, n, n));
    }
    return aux_plus(std::move(D), F);
}

/// LinearSys.step_substepInput: the input over the step from that of the substep I (null without).
VerifyInputSolution aux_input(const Substeps &sub, const std::optional<VerifyInputSolution> &I,
                              const std::vector<Box> &Es, const Box &G,
                              const VerifySubstepInput &in) {
    const int64_t n = sub.n, p = in.p;
    const std::size_t np = std::size_t(n * p);
    // the first order at h, its mean over the nodes and the rest at h
    const Vec X0 = I && !I->V.empty() ? I->V[0] : Vec(np, 0.0);
    Box Xm = aux_mul(G, aux_point(in.MU), n, n, p);
    const double c = -aux_half_pow(sub.k, 1.0);
    const Box Xc = aux_times(c, c, Xm);
    Vec r = I ? I->rho : Vec(std::size_t(n), 0.0);
    for (std::size_t i = 1; I && i < I->V.size(); ++i) {
        for (int64_t l = 0; l < n; ++l) {
            r[l] = r[l] + lean_sum(p, [&](int64_t j) {
                       return lean_absolute(I->V[i][std::size_t(l * p + j)]);
                   });
        }
    }
    // the rest of the input over the step, node by node
    Vec rho(std::size_t(n), 0.0);
    for (const Box &E : Es) {
        const Box X = aux_plus(aux_mul(E, aux_point(X0), n, n, p), Xc);
        for (int64_t l = 0; l < n; ++l) {
            const double a = lean_sum(p, [&](int64_t j) {
                const std::size_t e = std::size_t(l * p + j);
                return lean_maximum(lean_absolute(X.lo[e]), lean_absolute(X.hi[e]));
            });
            const double b = lean_sum(n, [&](int64_t j) {
                const std::size_t e = std::size_t(l * n + j);
                return lean_maximum(lean_absolute(E.lo[e]), lean_absolute(E.hi[e])) * r[j];
            });
            rho[l] = rho[l] + (a + b);
        }
    }
    Box w = aux_mul(G, aux_point(in.u0), n, n, 1);
    VerifyInputSolution out{std::move(w.lo), std::move(w.hi), {Xm.hi}, Xm.hi, std::move(rho)};
    out.V_lo = std::move(Xm.lo);
    return out;
}

/// The substeps of dt and the enclosures of h.
struct AtSubstep {
    Substeps sub;
    Ball E, integral; // e^{A h} and the integral of e^{As} over [0, h]
    std::optional<VerifyInputSolution> input;
    VerifyCorrection F, G;
};

/// The least k in 1..16 with 2^-k ||A|| dt <= 1, 0 for none or for a step that is not positive.
int aux_halvings(const Vec &A, const Vec &s, int64_t n, double dt) {
    const double nu = priv_verify_scaled_norm_up(A, s, n) * dt;
    for (int k = 1; 0 < dt && k <= 16; ++k) {
        if (aux_half_pow(k, nu) <= 1.0) {
            return k;
        }
    }
    return 0;
}

/// The substep h and its enclosures; none if there is no k or one of them is refused.
std::optional<AtSubstep> aux_at_substep(VerifyPowers &P, const Tensor &A, const Vec &s,
                                        const VerifySubstepInput &in, double dt) {
    const int64_t n = P.n();
    const int k = aux_halvings(P.A(), s, n, dt);
    if (k == 0) {
        return std::nullopt;
    }
    const Substeps sub{k, aux_half_pow(k, dt), n};
    // the ball, the input's solution where there is an input, F, G and the integral of e^{As}
    const std::optional<VerifyExpBall> ball = priv_verify_exp_ball(A, s, sub.h);
    const bool driven =
        in.has_u || std::any_of(in.MU.begin(), in.MU.end(), [](double x) { return x != 0; });
    std::optional<VerifyInputSolution> input;
    if (driven) {
        input = priv_verify_input_solution(P, s, sub.h, in.u0, in.MU, in.p, true);
    }
    std::optional<VerifyCorrection> F = priv_verify_correction_state(P, s, sub.h);
    std::optional<VerifyCorrection> G = priv_verify_correction_input(P, s, sub.h);
    std::optional<Ball> integral = aux_integral(P, s, sub.h, n);
    if (!ball || (driven && !input) || !F || !G || !integral) {
        return std::nullopt;
    }
    return AtSubstep{sub,
                     {ball->D.data(), ball->r},
                     std::move(*integral),
                     std::move(input),
                     std::move(*F),
                     std::move(*G)};
}

/// The enclosures of dt from the nodes: the ball of the end, the input, G u0 and, for a full step,
/// F and G.
VerifyZonoStepCache aux_compose(const Tensor &A, const Vec &s, const VerifySubstepInput &input,
                                const AtSubstep &at, const std::vector<Node> &T, const Node &end,
                                double dt, bool full) {
    const int64_t n = at.sub.n;
    std::vector<Box> Es;
    Es.reserve(T.size());
    for (const Node &N : T) {
        Es.push_back(aux_ball_box(s, N.E, n));
    }
    const Box E = aux_ball_box(s, end.E, n), G = aux_ball_box(s, end.G, n);
    // the input over the step and the ball of the end
    VerifyZonoStepCache L;
    L.dt = dt;
    L.ball = VerifyExpBall{Tensor::like(A, end.E.M, {n, n}), end.E.r};
    L.D = end.E.M;
    L.input = aux_input(at.sub, at.input, Es, G, input);
    // the curvature G, and G u0
    const auto node_integral = [&](std::size_t j) { return aux_ball_box(s, T[j].G, n); };
    Box K = aux_curvature(T, Es, {at.G.inf, at.G.sup}, G, node_integral, n);
    Box gu = aux_mul(K, aux_point(input.u0), n, n, 1);
    L.gu_lo = std::move(gu.lo);
    L.gu_hi = std::move(gu.hi);
    // the curvatures F and G over the step, for a full step
    if (full) {
        const Box I = aux_point(aux_identity(n, 1.0));
        const auto deviation = [&](std::size_t j) {
            const double rest = 1.0 - T[j].theta;
            return aux_plus(Es[j], aux_times(-rest, -rest, I));
        };
        Box F = aux_curvature(T, Es, {at.F.inf, at.F.sup}, E, deviation, n);
        L.F = VerifyCorrection{0, std::move(F.lo), std::move(F.hi)};
        L.G = VerifyCorrection{0, std::move(K.lo), std::move(K.hi)};
    }
    L.F_done = true;
    return L;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::optional<VerifyZonoStepCache> priv_verify_substeps(VerifyPowers &P, const Tensor &A,
                                                        const Vec &s,
                                                        const VerifySubstepInput &input, double dt,
                                                        bool full) {
    // 1. the substeps and the enclosures of h: the ball, the input's solution, F and G
    const std::optional<AtSubstep> at = aux_at_substep(P, A, s, input, dt);
    // 2. none: there is no k or one of them is refused
    if (!at) {
        return std::nullopt;
    }
    // 3. the matrices at the nodes j h and at the end
    const auto nodes = aux_nodes(A, s, dt, at->sub, at->E, at->integral);
    // 4. none: an e^{A 2^i h} is refused
    if (!nodes) {
        return std::nullopt;
    }
    // 5. the enclosures of dt from them
    return aux_compose(A, s, input, *at, nodes->first, nodes->second, dt, full);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
