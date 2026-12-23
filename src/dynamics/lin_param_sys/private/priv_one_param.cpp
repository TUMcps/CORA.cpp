// priv_one_param - the proven steps of a linear parametric system
//
// The steps of the theorem LinParamSys.reachZonoFloat_outer, operation by operation in its order:
// the Taylor order is raised from max(taylor_terms, 2) until both remainders of the first window
// admit it; e^{A dt} is a matrix zonotope in the one parameter with a remainder box
// (expm_one_param); the input solution of a step is that of V = B U + c; the first window is
// linComb(X0, e X0) + F X0 plus the constant input ũ = center(V) over [0, dt] plus the solution of
// V - ũ; every later window is reduce(absorb(e R + P)). The box of a set is kept apart and is
// turned into one generator per coordinate (absorb) before the next step.
//
// Parameters that vary in time (theorem LinParamSys.reachZonoVaryingFloat_outer, any number of
// generators): e^{A dt} is the Taylor series whose orders vary on their own, the first window is
// linComb(X0, e X0) + F X0 plus the input solution of the hull of 0 and V; every later window is
// the same reduce(absorb(e R + P)).
//
// Syntax:
//           LinParamStep R = priv_one_param_first(sys, R0, U, u_trans, alg);
//           LinParamStep R = priv_one_param_next(R, alg);
//
// Inputs:
//           sys - a system whose parameters vary, or whose matrix zonotope has one generator
//           R0 - initial set
//           U - input set without its center
//           u_trans - the constant input (m)
//           alg - the algorithm
//
// Outputs:
//           R - the step
//
// See also: priv_one_param.h, expm_one_param, init_reach, post
//
// References:
//    [1] M. Althoff and J. M. Dolan. "Reachability Computation of Low-Order Models for the Safety
//        Verification of High-Order Road Vehicle Models", ACC 2012.
//    [2] M. Althoff, B. H. Krogh and O. Stursberg. "Analyzing Reachability of Linear Dynamic
//        Systems with Parametric Uncertainties", Modeling, Design, and Simulation of Systems with
//        Uncertainties, 2011.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linParamSys/initReach.m
// CORA: contDynamics/@linParamSys/post.m
// CORALean: ContDynamics/LinParamSys/Operations/ReachZonoFloat.lean
// CORALean: ContDynamics/LinParamSys/Operations/ReachZonoVaryingFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/lin_param_sys/private/priv_one_param.h"
#include "cora/dynamics/lin_param_sys/algorithms/lin_param_standard.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "dynamics/linear_sys/private/priv_float_scalars.h"
#include "sets/cont_set/private/priv_check_finite.h"
#include "sets/interval/private/priv_matmul.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Sets --------------------------------------------------------------------------------------------

/// A matrix zonotope c (n, n), G (h, n, n) with the box [lo, hi] (n, n).
struct MatBoxed {
    Tensor c, G, lo, hi;
};

/// The boxed set of the generators G about c with an empty box.
LinParamBoxed aux_boxed(Tensor c, Tensor G) {
    const Tensor zero = c.zeros_like();
    return {std::move(c), std::move(G), zero, zero};
}

/// The sum: centers added, generators joined, boxes added.
LinParamBoxed aux_plus(const LinParamBoxed &X, const LinParamBoxed &Y) {
    return {X.c + Y.c, Tensor::concat({X.G, Y.G}, -2), X.lo + Y.lo, X.hi + Y.hi};
}

/// The interval of a boxed set: c - sum|G| + lo to c + sum|G| + hi.
Interval aux_hull(const LinParamBoxed &X) {
    const Tensor r = X.G.abs().sum(-2);
    return Interval((X.c - r) + X.lo, (X.c + r) + X.hi);
}

/// The interval matrix c - sum|G| to c + sum|G|, without the box.
Interval aux_matrix_hull(const MatBoxed &M) {
    const Tensor r = M.G.abs().sum(-3);
    return Interval::matrix(M.c - r, M.c + r);
}

/// The product of an interval matrix and an interval vector.
Interval aux_box_product(const Tensor &lo, const Tensor &hi, const Interval &x) {
    return priv_matmul(Interval::matrix(lo, hi), x);
}

/// M X for a matrix zonotope M and a boxed set X: the generators [G_l c, c g_j, G_l g_j], and the
/// box of the nominal matrix on X's box plus M's box on X's hull.
LinParamBoxed aux_mat_times(const MatBoxed &M, const LinParamBoxed &X) {
    const int64_t n = M.c.size(-1), h = M.G.size(-3);
    const Tensor Mc = M.G.matmul(X.c.expand_dims(-1)).squeeze(-1);
    const Tensor cg = X.G.matmul(M.c.matrix_transpose());
    std::vector<Tensor> products;
    products.reserve(std::size_t(h));
    for (int64_t l = 0; l < h; ++l) {
        products.push_back(X.G.matmul(M.G.slice(-3, l, l + 1).squeeze(-3).matrix_transpose()));
    }
    const Tensor gg = h == 0 ? X.G.zeros_like({0, n}) : Tensor::concat(products, -2);
    const Interval a =
        aux_box_product(M.c - M.G.abs().sum(-3), M.c + M.G.abs().sum(-3), Interval(X.lo, X.hi));
    const Interval b = aux_box_product(M.lo, M.hi, aux_hull(X));
    return {M.c.matmul(X.c.expand_dims(-1)).squeeze(-1), Tensor::concat({Mc, cg, gg}, -2),
            a.inf() + b.inf(), a.sup() + b.sup()};
}

/// [I] X for an interval matrix: the image of X by its center, one generator per coordinate for the
/// rest, and the box of X.
LinParamBoxed aux_interval_times(const Interval &I, const LinParamBoxed &X) {
    auto [c, G] = Tensor::zonotope_interval_map(I.inf(), I.sup(), X.c, X.G);
    const Tensor mid = (I.inf() + I.sup()) * 0.5;
    const Interval a = aux_box_product(mid, mid, Interval(X.lo, X.hi));
    const Interval b = aux_box_product(I.inf() - mid, I.sup() - mid, Interval(X.lo, X.hi));
    return {std::move(c), std::move(G), a.inf() + b.inf(), a.sup() + b.sup()};
}

/// The box turned into one generator per coordinate, appended last.
LinParamBoxed aux_absorb(const LinParamBoxed &X) {
    const Tensor radius = (X.hi - X.lo) * 0.5;
    return aux_boxed(X.c + (X.lo + X.hi) * 0.5,
                     Tensor::concat({X.G, radius.expand_dims(-1).diag()}, -2));
}

/// Girard's reduction to `order`, which keeps the box.
LinParamBoxed aux_reduce(const LinParamBoxed &X, int order) {
    const Zonotope Z = Zonotope(X.c, X.G).reduce(order);
    return {Z.center(), Z.generators(), X.lo, X.hi};
}

/// Whether the box of the set is zero.
bool aux_box_free(const LinParamBoxed &X) { return (X.lo.abs() + X.hi.abs()).max().item() == 0; }


// The series --------------------------------------------------------------------------------------

/// r^k / k!, the upper bound of its enclosure (both bounds agree at nearest).
double aux_weight(double r, int k) { return priv_float_taylor_coeff(r, k).second; }

/// The matrix product of two matrix zonotopes without boxes.
MatBoxed aux_mat_mul(const MatBoxed &M, const MatBoxed &N) {
    const int64_t n = M.c.size(-1), h = M.G.size(-3), k = N.G.size(-3);
    const Tensor left = M.G.matmul(N.c);
    const Tensor right = M.c.matmul(N.G);
    const Tensor both = M.G.expand_dims(-3).matmul(N.G.expand_dims(-4)).reshape({h * k, n, n});
    return {M.c.matmul(N.c), Tensor::concat({left, right, both}, -3), M.lo, M.hi};
}

/// The powers A^0 to A^eta of the matrix zonotope.
std::vector<MatBoxed> aux_powers(const MatBoxed &A, int eta) {
    const Tensor I = A.c.eye_like(A.c.size(-1)), zero = A.c.zeros_like();
    std::vector<MatBoxed> P{{I, A.G.slice(-3, 0, 0), zero, zero}};
    for (int i = 1; i <= eta; ++i) {
        P.push_back(aux_mat_mul(A, P.back()));
    }
    return P;
}

/// The point powers [A]^0 to [A]^eta of the interval matrix.
std::vector<Interval> aux_interval_powers(const Interval &A, int eta) {
    const Tensor I = A.inf().eye_like(A.inf().size(-1));
    std::vector<Interval> P{Interval::matrix(I, I)};
    for (int i = 1; i <= eta; ++i) {
        P.push_back(priv_matmul(A, P.back()));
    }
    return P;
}

/// s M for a matrix zonotope without box.
MatBoxed aux_mat_scale(const MatBoxed &M, double s) { return {M.c * s, M.G * s, M.lo, M.hi}; }

/// sum_{i <= eta} A^i / i! as a matrix zonotope, the highest order first, with the remainder box of
/// the norm in every entry.
MatBoxed aux_first_exp(const MatBoxed &Ar, int eta) {
    const std::vector<MatBoxed> P = aux_powers(Ar, eta);
    MatBoxed S = aux_mat_scale(P[0], 1.0);
    for (int k = 1; k <= eta; ++k) {
        const MatBoxed T = aux_mat_scale(P[std::size_t(k)], 1.0 / priv_float_factorial(k));
        S = {T.c + S.c, Tensor::concat({T.G, S.G}, -3), S.lo, S.hi};
    }
    const Interval hull = aux_matrix_hull(S);
    const double b =
        priv_float_remainder_bound(priv_float_norm_upper_bound(aux_matrix_hull(Ar)), eta);
    return {S.c, S.G, S.lo - b, S.hi + b};
}

/// F: [sum min(T_i, 0) - E, sum max(T_i, 0) + E] with T_i = [kappa_i dt^i / i!, 0] A^i and E the
/// remainder bound, both sums nested to the right.
Interval aux_correction(const MatBoxed &A, const Interval &A_dt_hull, double dt, int eta) {
    const std::vector<MatBoxed> P = aux_powers(A, eta);
    const double E = priv_float_remainder_bound(priv_float_norm_upper_bound(A_dt_hull), eta);
    Tensor lo = A.c.zeros_like(), hi = A.c.zeros_like();
    for (int i = eta; i >= 2; --i) {
        const double kappa = priv_float_corr_coeff_low_tight(i) * aux_weight(dt, i);
        const Interval T = priv_float_smul(aux_matrix_hull(P[std::size_t(i)]), kappa, 0.0);
        lo = T.inf().minimum(0.0) + lo;
        hi = T.sup().maximum(0.0) + hi;
    }
    return Interval::matrix(lo - E, hi + E);
}

/// e^{A dt}, the matrix zonotope of expm_one_param with its remainder box.
MatBoxed aux_exp(const Zonotope &A, double dt, int eta) {
    const mat_exp::ExpmOneParamResult e = mat_exp::expm_one_param(A, dt, eta);
    return {e.enclosure.center(), e.enclosure.generators(), e.remainder.inf(), e.remainder.sup()};
}


// The input sets ----------------------------------------------------------------------------------

/// The interval matrix r^{i+1}/(i+1)! [A]^i of the input term of order i.
Interval aux_input_term(const std::vector<Interval> &P, double r, int i) {
    const double w = aux_weight(r, i + 1);
    return priv_float_smul(P[std::size_t(i)], w, w);
}

/// [-E r, E r] in every entry, E the remainder bound at the norm of r [A].
Interval aux_input_remainder(const Interval &A, double r, int eta) {
    const double E =
        priv_float_remainder_bound(priv_float_norm_upper_bound(priv_float_smul(A, r, r)), eta);
    return priv_float_symmetric(A.inf(), r * E);
}

/// What the constant input uc adds at any time of [0, r] over every member of [A]: the input
/// solution of the segment [0, uc].
LinParamBoxed aux_constant_input(const std::vector<Interval> &P, const Interval &A,
                                 const Tensor &uc, double r, int eta) {
    const LinParamBoxed seg = aux_boxed(uc * 0.5, ((uc.zeros_like() - uc) * 0.5).expand_dims(-2));
    LinParamBoxed S = aux_interval_times(aux_input_term(P, r, 0), seg);
    for (int i = 1; i <= eta; ++i) {
        S = aux_plus(S, aux_interval_times(aux_input_term(P, r, i), seg));
    }
    return aux_plus(S, aux_interval_times(aux_input_remainder(A, r, eta), seg));
}

/// What the inputs of V add over one step: orders 0 and 1 by the matrix zonotope, orders 2 to eta
/// and the remainder by its interval matrix.
LinParamBoxed aux_input_solution(const std::vector<MatBoxed> &Z, const std::vector<Interval> &P,
                                 const Interval &A, const LinParamBoxed &V, double r, int eta) {
    const LinParamBoxed low = aux_plus(aux_mat_times(aux_mat_scale(Z[0], aux_weight(r, 1)), V),
                                       aux_mat_times(aux_mat_scale(Z[1], aux_weight(r, 2)), V));
    LinParamBoxed tail = aux_interval_times(aux_input_term(P, r, 2), V);
    for (int i = 3; i <= eta; ++i) {
        tail = aux_plus(tail, aux_interval_times(aux_input_term(P, r, i), V));
    }
    return aux_plus(aux_plus(low, tail), aux_interval_times(aux_input_remainder(A, r, eta), V));
}

/// V = B (U + u_trans) + c, the inputs in the state space.
LinParamBoxed aux_state_inputs(const LinParamSys &sys, const Zonotope &U, const Tensor &u_trans) {
    const Tensor &c = sys.c();
    if (!sys.B()) {
        return aux_boxed(c, c.zeros_like({0, sys.dim()}));
    }
    const Tensor &B = *sys.B();
    const Tensor center = B.matmul((U.center() + u_trans).expand_dims(-1)).squeeze(-1);
    return aux_boxed(center + c, U.generators().matmul(B.matrix_transpose()));
}

/// The powers of the matrix zonotope have 2^eta - 1 generators.
constexpr int kMaxOrder = 20;

/// The same for one constant parameter, whose general path does the step where it needs more than
/// 2^10 - 1 generators (until equal powers of the parameter are merged, then kMaxOrder again).
constexpr int kMaxConstantOrder = 10;

/// The norm that the order must admit: max(||A dt||, ||[A] dt||).
double aux_order_norm(const Interval &Ar_hull, const Interval &A_hull, double dt) {
    return std::max(priv_float_norm_upper_bound(Ar_hull),
                    priv_float_norm_upper_bound(priv_float_smul(A_hull, dt, dt)));
}

/// The Taylor order from max(taylor_terms, 2) with max(||A dt||, ||[A] dt||) <= (eta + 2) / 2.
int aux_order(const Interval &Ar_hull, const Interval &A_hull, double dt, int taylor_terms) {
    const double nrm = aux_order_norm(Ar_hull, A_hull, dt);
    int eta = std::max(taylor_terms, 2);
    while (eta <= kMaxOrder && !(nrm <= (eta + 2) * 0.5)) {
        ++eta;
    }
    if (eta > kMaxOrder) {
        CORA_FAIL(Error::reach_set_explosion,
                  "lower the time_step or the taylor_terms: the Taylor order must be at most " +
                      std::to_string(kMaxOrder) + " and norm(A) dt at most (order + 2) / 2, the " +
                      "norm times the step is " + std::to_string(nrm));
    }
    return eta;
}


// The step ----------------------------------------------------------------------------------------

/// The step of the window X, with a set whose box is not zero absorbed for the caller and kept
/// apart for the next step.
LinParamStep aux_step(const LinParamBoxed &X, std::optional<Zonotope> tp,
                      LinParamMappings mappings) {
    const bool box_free = aux_box_free(X);
    const LinParamBoxed out = box_free ? X : aux_absorb(X);
    std::shared_ptr<const LinParamOneWindow> window;
    if (!box_free) {
        window = std::make_shared<const LinParamOneWindow>(LinParamOneWindow{X});
    }
    LinParamStep step{Zonotope(out.c, out.G), std::move(tp), std::move(mappings),
                      std::move(window)};
    priv_check_finite(step.time_interval);
    if (step.time_point) {
        priv_check_finite(*step.time_point);
    }
    return step;
}

/// The set over the step R with its box apart, if it has one.
LinParamBoxed aux_unabsorbed(const LinParamStep &R) {
    if (R.window) {
        return R.window->set;
    }
    return aux_boxed(R.time_interval.center(), R.time_interval.generators());
}

/// The set at the end of the step after R, if R has one and it is computed.
std::optional<Zonotope> aux_next_point(const LinParamOneMaps &m, const LinParamStep &R,
                                       const alg::LinParamStandard &alg) {
    if (!alg.comp_time_point || !R.time_point) {
        return std::nullopt;
    }
    return priv_one_param_point(m, *R.time_point, alg.zonotope_order);
}

/// The set at the end of the first step, if it is computed.
std::optional<Zonotope> aux_first_point(const LinParamOneMaps &m, const Zonotope &R_init,
                                        const alg::LinParamStandard &alg) {
    if (!alg.comp_time_point) {
        return std::nullopt;
    }
    return priv_one_param_point(m, R_init, alg.zonotope_order);
}


// The first window --------------------------------------------------------------------------------

/// What the maps and the first window of one step size are made of.
struct Start {
    double dt;
    int eta;
    MatBoxed A, A_dt;
    Interval hull;
    std::vector<MatBoxed> Z;
    std::vector<Interval> P;
};

/// The step size, the matrix zonotope, the order admissible for both remainders and the powers.
Start aux_start(const Zonotope &A, const alg::LinParamStandard &alg) {
    const double dt = alg.time_step;
    const Tensor zero = A.center().zeros_like();
    const MatBoxed M{A.center(), A.generators(), zero, zero};
    const Interval hull = aux_matrix_hull(M);
    const MatBoxed A_dt = aux_mat_scale(M, dt);
    const int eta = aux_order(aux_matrix_hull(A_dt), hull, dt, alg.taylor_terms);
    return {dt, eta, M, A_dt, hull, aux_powers(M, 1), aux_interval_powers(hull, eta)};
}

/// The homogeneous part of the first window, linComb(X0, e^{A dt} X0) + F X0.
LinParamBoxed aux_homogeneous(const Start &s, const Zonotope &R_init) {
    // 1. the initial set and its image after one step
    const LinParamBoxed X0 = aux_boxed(R_init.center(), R_init.generators());
    const LinParamBoxed mapped = aux_mat_times(aux_first_exp(s.A_dt, s.eta), X0);
    // 2. the segments between matching points of both, the hull of their boxes
    const Zonotope comb = priv_lin_comb(Zonotope(X0.c, X0.G), Zonotope(mapped.c, mapped.G));
    const LinParamBoxed hom{comb.center(), comb.generators(), X0.lo.minimum(mapped.lo),
                            X0.hi.maximum(mapped.hi)};
    // 3. plus the curvature F X0
    const Interval F = aux_correction(s.A, priv_float_smul(s.hull, s.dt, s.dt), s.dt, s.eta);
    return aux_plus(hom, aux_interval_times(F, X0));
}

/// The maps of a step with the transition E: E and the input solution of V, reduced.
std::shared_ptr<const LinParamOneMaps> aux_maps(const Start &s, const MatBoxed &E,
                                                const LinParamBoxed &V, int order) {
    const LinParamBoxed P = aux_reduce(aux_input_solution(s.Z, s.P, s.hull, V, s.dt, s.eta), order);
    return std::make_shared<const LinParamOneMaps>(LinParamOneMaps{E.c, E.G, E.lo, E.hi, P});
}

/// The mappings a step hands on: the maps, with the curvature matrix and the constant input.
LinParamMappings aux_mappings(const Start &s, const std::shared_ptr<const LinParamOneMaps> &maps,
                              const LinParamBoxed &constant) {
    const Interval F = aux_correction(s.A, priv_float_smul(s.hull, s.dt, s.dt), s.dt, s.eta);
    const Tensor &c = constant.c;
    const Zonotope none(c.zeros_like(), c.zeros_like({0, c.size(-1)}));
    return {Zonotope::matrix(maps->c, maps->G),
            Interval::matrix(maps->lo, maps->hi),
            F,
            Zonotope(maps->input.c, maps->input.G),
            Zonotope(constant.c, constant.G),
            none,
            maps};
}

/// The first window of varying parameters: the free motion of R_init plus the input solution of
/// the hull of 0 and V, the transition the Taylor series whose orders vary on their own.
LinParamStep aux_varying_first(const Start &s, const Zonotope &R_init, const LinParamBoxed &V,
                               const alg::LinParamStandard &alg) {
    const auto maps = aux_maps(s, aux_first_exp(s.A_dt, s.eta), V, alg.zonotope_order);
    const Zonotope origin(V.c.zeros_like(), V.c.zeros_like({0, V.c.size(-1)}));
    const Zonotope hull = priv_lin_comb(origin, Zonotope(V.c, V.G));
    const LinParamBoxed V0 = aux_boxed(hull.center(), hull.generators());
    const LinParamBoxed input = aux_input_solution(s.Z, s.P, s.hull, V0, s.dt, s.eta);
    const LinParamBoxed R =
        aux_reduce(aux_plus(aux_homogeneous(s, R_init), input), alg.zonotope_order);
    const std::optional<Zonotope> tp = aux_first_point(*maps, R_init, alg);
    return aux_step(R, tp, aux_mappings(s, maps, input));
}


// The refusal -------------------------------------------------------------------------------------

/// Why the proven step of one constant parameter does not take the step, none if it does: the
/// order it would use, from max(taylor_terms, 2) on, is above kMaxConstantOrder.
std::optional<std::string> aux_refusal(const Zonotope &A, const alg::LinParamStandard &alg) {
    // the norm that the order must admit
    const double dt = alg.time_step;
    const Tensor zero = A.center().zeros_like();
    const Interval hull = aux_matrix_hull({A.center(), A.generators(), zero, zero});
    const double nrm = aux_order_norm(priv_float_smul(hull, dt, dt), hull, dt);
    // the order that would be used
    int eta = std::max(alg.taylor_terms, 2);
    while (eta <= kMaxConstantOrder && !(nrm <= (eta + 2) * 0.5)) {
        ++eta;
    }
    if (eta <= kMaxConstantOrder) {
        return std::nullopt;
    }
    return "too many generators at Taylor order " + std::to_string(eta) + " (2^order - 1, up to " +
           std::to_string(kMaxConstantOrder) + "; norm(A) dt = " + std::to_string(nrm) + ")";
}

/// Warns, once in the process, that the general path runs for one constant parameter.
void aux_warn_refused(const std::string &why) {
    static std::once_flag told;
    std::call_once(told, [&why] {
        warn(Warning::unsound,
             "the proven step for one constant parameter does not take this step: " + why +
                 "; the general path runs instead: its sets are not proven (proven is false) and "
                 "leave out the rounding errors");
    });
}

/// The first window of one constant parameter: e^{A dt} of the matrix zonotope, the free motion of
/// R_init, the constant input ũ = center(V) and V - ũ.
LinParamStep aux_constant_first(const Start &s, const Zonotope &A, const Zonotope &R_init,
                                const LinParamBoxed &V, const alg::LinParamStandard &alg) {
    // e^{A dt} and the input solution of a step
    const auto maps = aux_maps(s, aux_exp(A, s.dt, s.eta), V, alg.zonotope_order);
    // the free motion of R_init, plus the constant input ũ = center(V) and V - ũ
    const LinParamBoxed constant = aux_constant_input(s.P, s.hull, V.c, s.dt, s.eta);
    const LinParamBoxed centered = aux_boxed(V.c.zeros_like(), V.G);
    const LinParamBoxed first =
        aux_plus(aux_plus(aux_homogeneous(s, R_init), constant),
                 aux_input_solution(s.Z, s.P, s.hull, centered, s.dt, s.eta));
    // the first window, reduced, and the set at the end of the step, if it is computed
    const LinParamBoxed R = aux_reduce(first, alg.zonotope_order);
    const std::optional<Zonotope> tp = aux_first_point(*maps, R_init, alg);
    return aux_step(R, tp, aux_mappings(s, maps, constant));
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_one_param_applies(const LinParamSys &sys, const alg::LinParamStandard &alg) {
    // 1. parameters that vary in time
    if (sys.type() == ParamType::varying) {
        return true;
    }
    // 2. or one generator constant in time
    if (sys.A().nr_generators() != 1) {
        return false;
    }
    // 3. whose step the proven one takes; else the general path, with a warning
    const std::optional<std::string> why = aux_refusal(sys.A(), alg);
    // 4. the warning
    if (why) {
        aux_warn_refused(*why);
    }
    // 5. proven or not
    return !why;
}

Zonotope priv_one_param_map(const LinParamOneMaps &m, const LinParamBoxed &X, int order) {
    // 1. e^{A dt} X plus the input solution
    const LinParamBoxed sum = aux_plus(aux_mat_times({m.c, m.G, m.lo, m.hi}, X), m.input);
    // 2. the box absorbed, reduced
    const LinParamBoxed next = aux_reduce(aux_absorb(sum), order);
    // 3. the box of the result is zero
    return Zonotope(next.c, next.G);
}

LinParamStep priv_one_param_first(const LinParamSys &sys, const Zonotope &R_init, const Zonotope &U,
                                  const Tensor &u_trans, const alg::LinParamStandard &alg) {
    // 1. the step size, the order and the powers of the matrix
    const Start s = aux_start(sys.A(), alg);
    // 2. the inputs in the state space
    const LinParamBoxed V = aux_state_inputs(sys, U, u_trans);
    // 3. varying parameters have a first window and a transition of their own
    if (sys.type() == ParamType::varying) {
        return aux_varying_first(s, R_init, V, alg);
    }
    // 4. else those of one constant parameter
    return aux_constant_first(s, sys.A(), R_init, V, alg);
}

LinParamStep priv_one_param_next(const LinParamStep &R, const alg::LinParamStandard &alg) {
    // 1. the maps and the set of the window before, its box apart if it has one
    const LinParamOneMaps &m = *R.mappings.one_param;
    const LinParamBoxed X = aux_unabsorbed(R);
    // 2. the set over the step
    const Zonotope Y = priv_one_param_map(m, X, alg.zonotope_order);
    // 3. the set at its end, if it is computed
    std::optional<Zonotope> tp = aux_next_point(m, R, alg);
    // 4. the step
    return aux_step(aux_boxed(Y.center(), Y.generators()), std::move(tp), R.mappings);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
