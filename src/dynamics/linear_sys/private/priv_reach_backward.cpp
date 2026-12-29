// priv_reach_backward - the backward reachable sets of a linear system at the end time
//
// With the target {x | A x <= b}, the particular solutions P_U and P_W of the input and the
// disturbance over one step, and l_k = e^{A dt (k-1)}' a for each row a of A, the support functions
// of the sums over the steps give the offset of the set at the end time; the set at -t_final is
// that polytope mapped by e^{-A t_final}. The outer AE set is {A x <= b - rho_inner(U) +
// rho_outer(-W)}; the inner AE set subtracts the explicit sum of the inner solution of W from the
// target polytope as a constrained zonotope, and EA swaps the roles of U and W [1]. The inner
// solution of an input is the exact T U, T the integral of e^{A s} over a step (A^-1 (e^{A dt} - I)
// U if A is invertible), the outer one the enclosure with the series remainder.
//
// Syntax:
//           Set S = priv_reach_backward_ae_timepoint(sys, problem, time_step, taylor_terms, inner);
//           Set S = priv_reach_backward_ea_timepoint(sys, problem, time_step, taylor_terms, inner);
//
// Inputs:
//           sys - a linear system
//           problem - the target set, the input set, the disturbance set and t_final
//           time_step - the step size
//           taylor_terms - the order of the series of the particular solutions
//           inner - the inner approximation, else the outer
//
// Outputs:
//           S - the set at -t_final: a polytope (outer AE), a constrained zonotope, or empty
//
// See also: priv_reach_backward.h, backward_ae.h
//
// References:
//    [1] M. Wetzlinger, M. Althoff. "Backward reachability analysis of perturbed continuous-time
//        linear systems using set propagation", arXiv:2310.19083, 2023.

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_backward_AE_timepoint.m
// CORA: contDynamics/@linearSys/private/priv_reach_backward_EA_timepoint.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_reach_backward.h"
#include "cora/dynamics/linear_sys/backward_problem.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_back_reach_point.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// What one backward set is made of: terms that change the offsets of the halfspaces, and a shift.
struct Parts {
    /// The solution of one term over a step, with the sign of its center and its weight.
    struct Term {
        Zonotope solution; ///< the solution over one step
        double sign;       ///< the sign of its center in the support function
        double weight;     ///< the weight of the support function in the offset
    };
    std::vector<Term> terms;       ///< the terms that change the offset
    std::optional<Zonotope> shift; ///< the solution whose sum is subtracted; none: no shift
    bool polytope = false;         ///< whether the result stays a polytope (no shift at all)
};


// Solutions of one step ---------------------------------------------------------------------------

/// The solution of U over one step for the time-varying input: an enclosure (outer).
Zonotope aux_outer(const LinearSys &sys, const Zonotope &U, double time_step, int taylor_terms) {
    return sys.particular_solution_time_varying(U, time_step, taylor_terms);
}

/// The solution of U over one step for the constant input, T U with T = int_0^dt e^{A s} ds read
/// from the exponential of [A I; 0 0] (inner; A^-1 (e^{A dt} - I) U for an invertible A).
Zonotope aux_inner(const LinearSys &sys, const Zonotope &U, double time_step) {
    const int64_t n = sys.dim();
    const Tensor top = Tensor::concat({sys.A(), sys.A().eye_like(n)}, 1);
    const Tensor M = Tensor::concat({top, sys.A().zeros_like(Shape{n, 2 * n})}, 0);
    const Tensor T = (M * time_step).expm().slice(0, 0, n).slice(1, n, 2 * n);
    return U.linear_map(T);
}

/// The solution of Z over one step, outer or inner.
Zonotope aux_solution(const LinearSys &sys, const Zonotope &Z, double time_step, int taylor_terms,
                      bool inner) {
    return inner ? aux_inner(sys, Z, time_step) : aux_outer(sys, Z, time_step, taylor_terms);
}

/// The input set in the state space, B U, or none.
std::optional<Zonotope> aux_state_input(const LinearSys &sys, const BackwardProblem &problem) {
    if (!problem.input_set) {
        return std::nullopt;
    }
    return problem.input_set->linear_map(*sys.B());
}


// Sums over the steps -----------------------------------------------------------------------------

/// The number of steps of dt in t_final, which is a multiple of dt (aux_check_horizon).
int64_t aux_steps(const BackwardProblem &problem, double time_step) {
    return static_cast<int64_t>(std::floor(problem.t_final / time_step + numerics::kStepCount));
}

/// For each row a of A_poly, sum_k (l_k' c + |l_k' G| 1) with l_k' = a e^{A dt (k-1)}: the support
/// function of the sum of the solutions over the steps in the directions a e^{A t_k}; the center
/// enters with `sign`.
Tensor aux_support_sum(const Tensor &A_poly, const Tensor &e_adt, int64_t steps, const Zonotope &Z,
                       double sign) {
    const int64_t n = A_poly.size(1), rows = A_poly.size(0);
    const Tensor c = (Z.center() * sign).reshape(Shape{n, 1});
    const Tensor Gt = Z.generators().matrix_transpose();
    Tensor total = A_poly.zeros_like(Shape{rows});
    Tensor e_atk = A_poly.eye_like(n);
    for (int64_t k = 0; k < steps; ++k) {
        const Tensor L = A_poly.matmul(e_atk);
        total = total + L.matmul(c).reshape(Shape{rows});
        if (Z.nr_generators() > 0) {
            total = total + L.matmul(Gt).abs().sum(1);
        }
        e_atk = e_atk.matmul(e_adt);
    }
    return total;
}

/// sum_{k=1}^{steps} e^{A dt (k-1)} Z, the explicit sum of the solutions over the steps.
Zonotope aux_set_sum(const Tensor &e_adt, int64_t steps, const Zonotope &Z) {
    Zonotope total = Zonotope::origin(Z.dim());
    Tensor e_atk = Z.center().eye_like(Z.dim());
    for (int64_t k = 0; k < steps; ++k) {
        total = total.plus(Z.linear_map(e_atk));
        e_atk = e_atk.matmul(e_adt);
    }
    return total;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the target is missing, of another dimension or flat.
void aux_check_target(const LinearSys &sys, const BackwardProblem &problem) {
    if (!problem.target_set) {
        CORA_FAIL(Error::wrong_value, std::string("the problem needs a target_set"));
    }
    if (!(problem.target_set->dim() == sys.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the target set has the dimension " +
                                                 std::to_string(problem.target_set->dim()) +
                                                 ", the system " + std::to_string(sys.dim()));
    }
    if (!(problem.target_set->constraints().Ae.size(0) == 0)) {
        CORA_FAIL(Error::not_supported,
                  std::string("a target set with equality constraints (it is flat)"));
    }
}

/// Raises if the input set needs B and its columns, or the disturbance set the columns of E (the
/// state dimension without E).
void aux_check_sets(const LinearSys &sys, const BackwardProblem &problem) {
    if (problem.input_set && !(sys.B() && problem.input_set->dim() == sys.input_dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the input set needs B and its " + std::to_string(sys.input_dim()) +
                      " columns, got the dimension " + std::to_string(problem.input_set->dim()));
    }
    const int64_t r = sys.E() ? sys.disturbance_dim() : sys.dim();
    if (problem.disturbance_set && !(problem.disturbance_set->dim() == r)) {
        CORA_FAIL(Error::dimension_mismatch, "the disturbance set needs the dimension " +
                                                 std::to_string(r) + ", got " +
                                                 std::to_string(problem.disturbance_set->dim()));
    }
}

/// Raises if the horizon is no multiple of the step or the system is a batch.
void aux_check_horizon(const LinearSys &sys, const BackwardProblem &problem, double time_step) {
    if (!(problem.t_final >= time_step && problem.t_final < 1e300)) {
        CORA_FAIL(Error::wrong_value, "t_final must be finite and at least one time_step, got " +
                                          std::to_string(problem.t_final));
    }
    // the state goes back over t_final, the inputs over the steps: both must be the same time
    const double steps = std::round(problem.t_final / time_step);
    if (!(std::abs(problem.t_final / time_step - steps) <= numerics::kStepCount)) {
        CORA_FAIL(Error::wrong_value, "t_final must be a multiple of time_step, got " +
                                          std::to_string(problem.t_final) + " and " +
                                          std::to_string(time_step));
    }
    if (!(sys.A().ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("a single system, not a batch of matrices A"));
    }
}


// Terms and shifts --------------------------------------------------------------------------------

/// How a term enters: the solution of its set (outer or inner), the sign of its center and its
/// weight.
struct TermOptions {
    double time_step; ///< the step size
    int taylor_terms; ///< the order of the series
    bool inner;       ///< the inner solution, else the outer one
    double sign;      ///< the sign of the center in the support function
    double weight;    ///< the weight of the support function in the offset
};

/// Adds the term of Z (if there is one) to the parts.
void aux_add_term(Parts &parts, const LinearSys &sys, const std::optional<Zonotope> &Z,
                  const TermOptions &o) {
    if (Z) {
        const Zonotope solution = aux_solution(sys, *Z, o.time_step, o.taylor_terms, o.inner);
        parts.terms.push_back({solution, o.sign, o.weight});
    }
}

/// The solution that is shifted: of Z (the origin without it), outer or inner.
Zonotope aux_shift(const LinearSys &sys, const std::optional<Zonotope> &Z, double time_step,
                   int taylor_terms, bool inner) {
    if (!Z) {
        return Zonotope::origin(sys.dim());
    }
    return aux_solution(sys, *Z, time_step, taylor_terms, inner);
}


// The set at the end time -------------------------------------------------------------------------

/// Raises: the backward set has NaN or infinite entries.
[[noreturn]] void aux_explodes() {
    CORA_FAIL(
        Error::reach_set_explosion,
        std::string("a backward set has NaN or infinite entries: e^{-A t} overflows, as for a "
                    "system that is stable forward in time; lower t_final"));
}

/// Whether every entry of t is finite.
bool aux_all_finite(const Tensor &t) { return t.numel() == 0 || t.isfinite().min().item() == 1.0; }

/// The polytope P; raises if a normal is not finite or an offset is NaN (an infinite offset is a
/// halfspace without a bound).
Polytope aux_finite_polytope(Polytope P) {
    const Polytope::Constraints H = P.constraints();
    if (!aux_all_finite(H.A) || (H.b.numel() > 0 && H.b.isnan().max().item() != 0.0)) {
        aux_explodes();
    }
    return P;
}

/// The offsets of the target halfspaces changed by the terms.
Tensor aux_offsets(const Polytope::Constraints &target, const Tensor &e_adt, int64_t steps,
                   const std::vector<Parts::Term> &terms) {
    Tensor offset = target.b;
    for (const Parts::Term &t : terms) {
        offset = offset + aux_support_sum(target.A, e_adt, steps, t.solution, t.sign) * t.weight;
    }
    return offset;
}

/// The target polytope with the offsets of the terms, mapped to the start time by e^{-A t_final},
/// minus the shift as a constrained zonotope, or the empty set.
Set aux_assemble(const LinearSys &sys, const BackwardProblem &problem, double time_step,
                 const Parts &parts) {
    const Polytope::Constraints target = problem.target_set->constraints();
    const Tensor e_adt = (sys.A() * time_step).expm();
    const int64_t steps = aux_steps(problem, time_step);
    const Polytope P =
        aux_finite_polytope(Polytope(target.A, aux_offsets(target, e_adt, steps, parts.terms)));
    const Tensor back = (sys.A() * -problem.t_final).expm();
    if (!aux_all_finite(back)) {
        aux_explodes();
    }
    if (parts.polytope) {
        return Set(aux_finite_polytope(P.linear_map(back)));
    }
    const ConZonotope cz(P);
    if (cz.representsa("emptySet")) {
        return Set(Interval::empty(sys.dim()));
    }
    return Set(
        priv_finite_backward(cz.plus(-aux_set_sum(e_adt, steps, *parts.shift)).linear_map(back)));
}

/// The terms and the shift of AE. The input shrinks the target: its inner solution for the outer
/// set, its outer one else. The disturbance enlarges it, or is shifted for the inner set.
Parts aux_ae_parts(const LinearSys &sys, const BackwardProblem &problem, double time_step,
                   int taylor_terms, bool inner) {
    const std::optional<Zonotope> &W = problem.disturbance_set;
    Parts parts;
    parts.polytope = !inner;
    aux_add_term(parts, sys, aux_state_input(sys, problem),
                 {time_step, taylor_terms, !inner, 1.0, -1.0});
    if (!inner) {
        aux_add_term(parts, sys, W, {time_step, taylor_terms, false, -1.0, 1.0});
    }
    parts.shift = aux_shift(sys, W, time_step, taylor_terms, true);
    return parts;
}

/// The proven outer set of AE; none if it has no proof, which is an error while linear programs are
/// checked.
std::optional<Set> aux_proven_outer(const LinearSys &sys, const BackwardProblem &problem,
                                    double time_step) {
    if (const std::optional<BackReachParts> p = priv_back_reach_parts(sys, problem, time_step)) {
        if (p->z.empty()) {
            return Set(Polytope::empty(sys.dim()));
        }
        const int64_t k = int64_t(p->offset.size());
        return Set(Polytope(Tensor::like(sys.A(), p->rows.normal, {k, sys.dim()}),
                            Tensor::like(sys.A(), p->offset, {k})));
    }
    if (linprog_checked()) {
        CORA_FAIL(Error::not_supported,
                  std::string("the outer backward set has no proof: it is flat or unbounded, "
                              "or e^{A t} is too far from its computed value; lower time_step or "
                              "t_final, or use a bounded target"));
    }
    return std::nullopt;
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_check_backward(const LinearSys &sys, const BackwardProblem &problem, double time_step) {
    // 1. the target, the input set and the disturbance set fit the system
    aux_check_target(sys, problem);
    aux_check_sets(sys, problem);
    // 2. the horizon holds a step, and the system is one
    aux_check_horizon(sys, problem, time_step);
}

Set priv_reach_backward_ae_timepoint(const LinearSys &sys, const BackwardProblem &problem,
                                     double time_step, int taylor_terms, bool inner) {
    // 1. the outer set with proven halfspaces
    const std::optional<Set> outer =
        inner ? std::nullopt : aux_proven_outer(sys, problem, time_step);
    // 2. it is the result if there is a proof
    if (outer) {
        return *outer;
    }
    // 3. else the terms that change the offsets, and the shift
    const Parts parts = aux_ae_parts(sys, problem, time_step, taylor_terms, inner);
    // 4. the set at -t_final
    return aux_assemble(sys, problem, time_step, parts);
}

Set priv_reach_backward_ea_timepoint(const LinearSys &sys, const BackwardProblem &problem,
                                     double time_step, int taylor_terms, bool inner) {
    // 1. the input in the state space and the disturbance
    const std::optional<Zonotope> U = aux_state_input(sys, problem);
    const std::optional<Zonotope> &W = problem.disturbance_set;
    // 2. the disturbance shrinks the target: its outer solution for the inner set, its inner else
    Parts parts;
    aux_add_term(parts, sys, W, {time_step, taylor_terms, !inner, 1.0, -1.0});
    // 3. the input is shifted: its inner solution for the inner set, its outer one else
    parts.shift = aux_shift(sys, U, time_step, taylor_terms, inner);
    // 4. the set at -t_final
    return aux_assemble(sys, problem, time_step, parts);
}

ConZonotope priv_finite_backward(ConZonotope S) {
    // 1. the center, the generators and the constraints
    for (const Tensor &entries : {S.c(), S.generators(), S.A(), S.b()}) {
        if (!aux_all_finite(entries)) {
            aux_explodes();
        }
    }
    // 2. the set
    return S;
}

Zonotope priv_backward_solution(const LinearSys &sys, const Zonotope &Z, double time_step,
                                int taylor_terms, bool inner) {
    // 1. the solution of Z over one step
    return aux_solution(sys, Z, time_step, taylor_terms, inner);
}

std::optional<Zonotope> priv_backward_state_input(const LinearSys &sys,
                                                  const BackwardProblem &problem) {
    // 1. the input in the state space
    return aux_state_input(sys, problem);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
