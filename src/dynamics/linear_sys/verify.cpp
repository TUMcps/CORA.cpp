// verify - whether the outputs y = C x + D u + k + F v satisfy the specifications up to t_final
//
// The states start in the initial set and are driven by every input u(t) in the input set and every
// disturbance w(t) in the disturbance set. An output of D, k or F moves the halfspaces of the
// specifications; the algorithm then decides C x, without a proof of the whole. The
// specifications are safe sets and unsafe sets over the outputs; they are given by halfspaces whose
// normals have the dimension of the output. A falsifying initial state is returned if a
// specification is hit. The adaptive algorithms refine the step size until the outer and the inner
// approximation decide. Raises Error::not_supported for a batch of systems, a specification of
// another type, or an unsafe set of more than one halfspace with alg::ReachAvoidSupportFunction;
// Error::wrong_value if the initial set or the specifications are missing, t_final
// is not positive and finite, a normal is zero or not of the output dimension, or the input set is
// not zero without B and D, or a disturbance or noise set is given without its matrix;
// Error::dimension_mismatch if a set has the wrong dimension.
//
// Syntax:
//           VerifyResult res = sys.verify(problem, specs);
//           VerifyResult res = sys.verify(problem, specs, alg);
//           VerifyResult res = sys.verify(problem, specs, custom);
//           VerifyResult res = sys.verify(problem, specs, name);
//           VerifyResult res = sys.verify(problem, specs, name, options);
//
// Inputs:
//           sys - a linear system, A a single matrix (n, n)
//           problem - the verification problem:
//             initial_set - one zonotope of dimension n (required)
//             input_set - one zonotope of the dimension m of the columns of B; zero without B and
//               D; default: no input
//             disturbance_set - one zonotope of dimension r (needs E); default: no disturbance
//             noise_set - one zonotope of dimension s (needs F); default: no noise
//             t_final - the time horizon, positive and finite
//           specs - the specifications over the outputs, safe sets and unsafe sets (at least one);
//             custom specifications, logic and invariants raise Error::not_supported. One with a
//             time window (Specification::with_time) is required at the times of the window up to
//             t_final: reach_avoid_support_function takes a window of at least 1e-6 t_final, the
//             others only one that covers the horizon (else Error::not_supported); a window after
//             t_final raises Error::wrong_value
//           alg - the algorithm; optional, default alg::ReachAvoidSupportFunction:
//             alg::ReachAvoidSupportFunction  support functions of the output set; unsafe sets of
//                                             one halfspace. No verdict, with a warning, if the
//                                             system grows so much over the horizon that the
//                                             rounding errors hide it, or if a pass needs more
//                                             than 8 GiB of memory
//             alg::ReachAvoidZonotope         zonotopes with an error bound, refined; unsafe
//                                             polytopes too
//             alg::ReachAvoidKrylov           Krylov subspaces for high-dimensional systems; unsafe
//                                             polytopes too
//             alg::StlKochdumper              for logic specifications (Specification::logic) over
//                                             the outputs, linear comparisons; verified, or
//                                             falsified with an initial state and an input, else
//                                             neither after max_steps steps. Neither D, a
//                                             disturbance, a noise nor a time window
//           custom - an algorithm of one's own, a struct with name, fields() and run; the checks
//             of the problem and the options are those of the built-in algorithms
//
// Outputs:
//           res.verified - whether every specification holds for all outputs up to t_final
//           res.falsification - an initial state and the time at which the specification is hit, if
//             found
//           res.decided_by - certified if CORALean proves the algorithm (a certificate on the
//             lean backend only), else none, also with D, k or F; "falsified" rests on its
//             counterexample
//           res.iterations - the passes of the adaptive loop
//           res.time_step - the step size of the last pass
//           res.num_steps - the number of steps of the last pass
//           res.computation_time - the seconds spent
//
// See also: reach
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", IEEE TAC, 2023.
//    [2] M. Wetzlinger et al. "Fully automated verification of linear systems using reachability
//        analysis with support functions", HSCC 2023.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Tobias Ladner, Mark Wetzlinger, Niklas Kochdumper
// CORA: contDynamics/@linearSys/verify.m
// CORA: contDynamics/@linearSys/private/priv_verifyRA_supportFunc.m
// CORA: contDynamics/@linearSys/private/priv_verifyRA_zonotope.m
// CORA: contDynamics/@linearSys/private/priv_verifySTL_kochdumper.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/linear_verify.h"
#include "cora/dynamics/linear_sys/algorithms/reach_avoid_krylov.h"
#include "cora/dynamics/linear_sys/algorithms/reach_avoid_support_function.h"
#include "cora/dynamics/linear_sys/algorithms/stl_kochdumper.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_canonical_problem.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_stl.h"
#include "global/format.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

using namespace cora::sets;
using namespace cora::specification;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Specification checks ----------------------------------------------------------------------------

/// Whether every number of t is zero (a NaN is not): the sum of |t| is exactly zero then only.
bool aux_all_zero(const Tensor &t) { return t.abs().sum().item() == 0; }

/// Whether a halfspace normal has p entries and is not zero.
bool aux_normal_ok(const SpecRow &h, int64_t p) {
    if (static_cast<int64_t>(h.a.size()) != p) {
        return false;
    }
    return std::any_of(h.a.begin(), h.a.end(), [](double v) { return v != 0.0; });
}


// Checks ------------------------------------------------------------------------------------------

/// The problem with an input set: as reach, no input without one.
ReachProblem<> aux_with_input(const LinearSys &sys, ReachProblem<> problem) {
    if (problem.initial_set && !problem.input_set) {
        const int64_t m = sys.input_dim();
        const Tensor &like = problem.initial_set->center();
        problem.input_set = Zonotope(like.zeros_like({m}), like.zeros_like({0, m}));
    }
    return problem;
}

/// Raises if the problem of LinearSys::verify is wrong.
void aux_check_problem(const LinearSys &self, const ReachProblem<> &problem) {
    // one system, one initial set and one input set of the right dimensions
    if (!(self.A().shape().size() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("takes a single system, not a batch"));
    }
    if (!problem.initial_set.has_value()) {
        CORA_FAIL(Error::wrong_value, std::string("the problem needs an initial_set"));
    }
    // the sizes: the sets of the problem, the matrices of the system
    const int64_t n = self.dim();
    const Zonotope &R0 = *problem.initial_set, &U = *problem.input_set;
    if (!(R0.center().shape() == Shape{n} && R0.generators().ndim() == 2)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the initial set must be one zonotope of the dimension " + std::to_string(n) +
                      ", got the center " + shape_text(R0.center().shape()));
    }
    if (!(problem.t_final > 0 && std::isfinite(problem.t_final))) {
        CORA_FAIL(Error::wrong_value,
                  "t_final must be positive and finite, got " + std::to_string(problem.t_final));
    }
    // the fields that verify uses, and the matrices of the disturbance and the noise
    reject_unused(problem, Uses::disturbance_set | Uses::noise_set);
    priv_check_uncertain_sets(self, problem.disturbance_set, problem.noise_set);
    // the input set: of the columns of B or D, and zero without them
    const bool has_input = self.input_dim() > 0;
    const int64_t m = has_input ? self.input_dim() : U.dim();
    if (!(U.center().shape() == Shape{m} && U.generators().ndim() == 2)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the input set must be one zonotope of the dimension " + std::to_string(m) +
                      " of the columns of B, got the center " + shape_text(U.center().shape()));
    }
    if (!(has_input || (aux_all_zero(U.center()) && aux_all_zero(U.generators())))) {
        CORA_FAIL(Error::wrong_value,
                  std::string("a nonzero input set needs B; use LinearSys(A, B)"));
    }
}

/// Raises if the problem and the specifications of LinearSys::verify are wrong.
void aux_check_problem(const LinearSys &self, const ReachProblem<> &problem,
                       const std::vector<Specification> &specs) {
    aux_check_problem(self, problem);
    // the specifications: halfspace sets of the output dimension, none of them custom
    if (!(!specs.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("give at least one specification"));
    }
    for (const Specification &spec : specs) {
        if (!(spec.type() != SpecType::custom && spec.type() != SpecType::logic &&
              spec.type() != SpecType::invariant)) {
            CORA_FAIL(Error::not_supported, std::string("decides safe and unsafe sets, not custom "
                                                        "specifications or invariants"));
        }
    }
    const int64_t p = self.output_dim();
    for (const Specification &spec : specs) {
        for (const SpecRow &h : priv_spec_rows(spec)) {
            if (!(aux_normal_ok(h, p))) {
                CORA_FAIL(
                    Error::wrong_value, ([&] {
                        // the unsafe sets are checked against the algorithm
                        return "verify: a halfspace normal must be a nonzero vector of the output "
                               "dimension " +
                               std::to_string(p) + ", got " + std::to_string(h.a.size()) +
                               " entries";
                    })());
            }
        }
    }
}

/// The specifications with the windows that the algorithm takes, the part of each in the horizon:
/// one that covers the horizon is none. Raises for the others (also with the checks off: a window
/// that is ignored gives a wrong verdict).
std::vector<Specification> aux_windows(const std::vector<Specification> &specs, double t_final,
                                       const alg::LinearVerify &alg) {
    std::vector<Specification> out;
    for (const Specification &spec : specs) {
        out.push_back(spec);
        if (!spec.time()) {
            continue;
        }
        const double t0 = std::max(spec.time()->first, 0.0),
                     t1 = std::min(spec.time()->second, t_final);
        const std::string window = "the window [" + std::to_string(spec.time()->first) + ", " +
                                   std::to_string(spec.time()->second) + "] of a specification ";
        // no part of the horizon: nothing would be checked
        if (t0 > t1) {
            CORA_FAIL(Error::wrong_value,
                      window + "has no time of the horizon [0, " + std::to_string(t_final) + "]");
        }
        // a part of the horizon: a hit needs a time point inside the window
        if (t0 > 0 || t1 < t_final) {
            if (!std::holds_alternative<alg::ReachAvoidSupportFunction>(alg)) {
                CORA_FAIL(Error::not_supported,
                          window + "does not cover the horizon, which this algorithm needs; use "
                                   "reach_avoid_support_function");
            }
            if (!(t1 - t0 >= numerics::kMinWindow * t_final)) {
                CORA_FAIL(Error::not_supported,
                          window +
                              "is shorter than 1e-6 of the horizon within it; give a wider one");
            }
        }
        out.back() = spec.with_time(t0, t1);
    }
    return out;
}

/// Raises if the inputs of LinearSys::verify with "stl_kochdumper" are wrong (the specifications
/// are checked by the algorithm).
void aux_check_logic(const LinearSys &self, const ReachProblem<> &problem,
                     const std::vector<Specification> &specs, const alg::LinearVerify &alg) {
    validate_options(alg, problem);
    aux_check_problem(self, problem);
    if (specs.empty()) {
        CORA_FAIL(Error::wrong_value, std::string("give at least one specification"));
    }
}

/// Raises if the inputs of LinearSys::verify are wrong.
void aux_check_inputs(const LinearSys &self, const ReachProblem<> &problem,
                      const std::vector<Specification> &specs, const alg::LinearVerify &alg) {
    // temporal logic takes formulas, not the sets of the other algorithms
    if (std::holds_alternative<alg::StlKochdumper>(alg)) {
        aux_check_logic(self, problem, specs, alg);
        return;
    }
    validate_options(alg, problem);
    aux_check_problem(self, problem, specs);
    // the support function algorithm decides unsafe sets of one halfspace only
    if (std::holds_alternative<alg::ReachAvoidSupportFunction>(alg)) {
        for (const Specification &spec : specs) {
            if (!(spec.type() != SpecType::unsafe_set || priv_spec_rows(spec).size() == 1)) {
                CORA_FAIL(Error::not_supported,
                          std::string("reach_avoid_support_function takes unsafe "
                                      "sets of one halfspace; use reach_avoid_zonotope"));
            }
        }
    }
}

/// Raises if the inputs of LinearSys::verify with an algorithm of one's own are wrong.
void aux_check_inputs(const LinearSys &self, const ReachProblem<> &problem,
                      const std::vector<Specification> &specs,
                      const alg::Algorithm<VerifyResult(const LinearSys &, const ReachProblem<> &,
                                                        const std::vector<Specification> &)> &alg) {
    validate_options(alg, problem);
    aux_check_problem(self, problem, specs);
}


// The algorithms ----------------------------------------------------------------------------------

/// The verdict of a built-in algorithm on x' = A x + B u, y = C x.
VerifyResult aux_run(const LinearSys &sys, const ReachProblem<> &problem,
                     const std::vector<Specification> &specs, const alg::LinearVerify &alg) {
    const Zonotope &R0 = *problem.initial_set, &U = *problem.input_set;
    // the Krylov algorithm
    if (const auto *krylov = std::get_if<alg::ReachAvoidKrylov>(&alg)) {
        return priv_verify_ra_krylov(sys, R0, U, problem.t_final, specs, *krylov);
    }
    // the support function algorithm
    if (const auto *supports = std::get_if<alg::ReachAvoidSupportFunction>(&alg)) {
        return priv_verify_ra_support_function(sys, R0, U, problem.t_final, specs, *supports);
    }
    // the zonotope algorithm
    return priv_verify_ra_zonotope(sys, R0, U, problem.t_final, specs);
}

/// The verdict that `run` gives for the system with all its terms: on the canonical system, with
/// the specifications of C x if the outputs have more terms.
template <class Run>
VerifyResult aux_decide(const LinearSys &sys, const ReachProblem<> &problem,
                        const std::vector<Specification> &specs, const Run &run) {
    auto canonical = priv_canonical_problem(sys, problem);
    if (!canonical) {
        return run(sys, problem, specs);
    }
    // the outputs are C x: the same specifications
    const bool more = canonical->problem.noise_set.has_value();
    canonical->problem.noise_set = std::nullopt;
    if (!canonical->problem.input_set) {
        // an input that only D reads: the state has none
        canonical->problem.input_set = Zonotope::origin(1);
    }
    if (!more) {
        return run(canonical->sys, canonical->problem, specs);
    }
    // else those of C x; no theorem covers the move, so the verdict is not a certified one
    const auto decide = [&](bool outer) {
        VerifyResult res =
            run(canonical->sys, canonical->problem, priv_output_specs(specs, sys, problem, outer));
        res.decided_by = std::nullopt;
        return res;
    };
    VerifyResult res = decide(true);
    // a counterexample counts for the halfspaces moved to its side
    if (res.falsification) {
        res = decide(false);
        res.verified = false;
    }
    return res;
}

} // namespace


// ===========================================  MAIN  =========================================== //

VerifyResult LinearSys::verify(const ReachProblem<> &problem,
                               const std::vector<Specification> &specs,
                               const alg::LinearVerify &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, aux_with_input(*this, problem), specs, alg);
    }
    // 1. the problem with an input set; temporal logic has its own algorithm on its own sets
    const ReachProblem<> full = aux_with_input(*this, problem);
    // 2. the formulas of temporal logic
    if (const auto *stl = std::get_if<alg::StlKochdumper>(&alg)) {
        return priv_verify_stl_kochdumper(*this, full, specs, *stl);
    }
    // 3. the specifications with their time windows
    const std::vector<Specification> timed = aux_windows(specs, problem.t_final, alg);
    // 4. the verdict of the algorithm
    return aux_decide(*this, full, timed,
                      [&](const LinearSys &sys, const ReachProblem<> &p,
                          const std::vector<Specification> &s) { return aux_run(sys, p, s, alg); });
}


// An algorithm of one's own -----------------------------------------------------------------------

VerifyResult LinearSys::verify(
    const ReachProblem<> &problem, const std::vector<Specification> &specs,
    const alg::Algorithm<VerifyResult(const LinearSys &, const ReachProblem<> &,
                                      const std::vector<Specification> &)> &alg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, aux_with_input(*this, problem), specs, alg);
    }

    // 1. the verdict, computed by the algorithm of the user
    return aux_decide(*this, aux_with_input(*this, problem), specs,
                      [&](const LinearSys &sys, const ReachProblem<> &p,
                          const std::vector<Specification> &s) { return alg.run(sys, p, s); });
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
