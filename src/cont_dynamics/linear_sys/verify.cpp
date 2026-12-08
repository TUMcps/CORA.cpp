// verify - verifies a linear system against reach-avoid specifications, as CORA's linearSys.verify
//
// initial_set is one zonotope of the state space; without B the input_set must be zero.
// ReachAvoidSupportFunction takes unsafe sets of one halfspace, ReachAvoidZonotope and
// ReachAvoidKrylov unsafe polytopes too. A falsifying initial state is returned when a
// specification is hit.
//
// Syntax:
//           res = sys.verify(problem, specs, alg);
//
// Inputs:
//           problem - initial_set, input_set (a zonotope of the input space of B), t_final
//           specs - safe sets and unsafe sets over the outputs y = C x
//           alg - alg::ReachAvoidSupportFunction, alg::ReachAvoidZonotope or alg::ReachAvoidKrylov
//
// Outputs:
//           res - verified, the iterations of the adaptive loop, the last step size and count
//
// See also: reach, private/priv_verify_ra_support_function
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", IEEE TAC, 2023.
//    [2] M. Wetzlinger et al. "Fully automated verification of linear systems using reachability
//        analysis with support functions", HSCC 2023.

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Mark Wetzlinger, Niklas Kochdumper
// CORA: contDynamics/@linearSys/verify.m
// CORA: contDynamics/@linearSys/private/priv_verifyRA_supportFunc.m
// CORA: contDynamics/@linearSys/private/priv_verifyRA_zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/private/priv_verify.h"
#include "cora/cont_dynamics/algorithms.h"
#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/specification.h"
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

/// Raises if the inputs of LinearSys::verify are wrong.
void aux_check_inputs(const LinearSys &self, const ReachProblem<> &problem,
                      const std::vector<Specification> &specs, const alg::LinearVerify &alg) {
    std::visit([](const auto &a) { a.validate(); }, alg);
    // one system, one initial set and one input set of the right dimensions
    if (!(self.A().shape().size() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("verify: takes a single system, not a batch"));
    }
    if (!(problem.initial_set.has_value() && problem.input_set.has_value())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("verify: the problem needs an initial_set and an input_set"));
    }
    // the sizes: the sets of the problem, the matrices of the system
    const int64_t n = self.dim();
    const Zonotope &R0 = *problem.initial_set, &U = *problem.input_set;
    const std::optional<Tensor> &B = self.B(), &C = self.C();
    if (!(R0.center().shape() == Shape{n} && R0.generators().ndim() == 2)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "verify: the initial set must be one zonotope of the dimension " +
                      std::to_string(n) + ", got the center " + shape_text(R0.center().shape()));
    }
    if (!(problem.t_final > 0 && std::isfinite(problem.t_final))) {
        CORA_FAIL(Error::wrong_value, "verify: t_final must be positive and finite, got " +
                                          std::to_string(problem.t_final));
    }
    // the input set: of the columns of B, and zero without B
    const int64_t m = B ? B->shape()[1] : U.dim();
    if (!(U.center().shape() == Shape{m} && U.generators().ndim() == 2)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "verify: the input set must be one zonotope of the dimension " +
                      std::to_string(m) + " of the columns of B, got the center " +
                      shape_text(U.center().shape()));
    }
    if (!(B || (aux_all_zero(U.center()) && aux_all_zero(U.generators())))) {
        CORA_FAIL(Error::wrong_value,
                  std::string("verify: a nonzero input set needs B; use LinearSys(A, B)"));
    }
    // the specifications: halfspace sets of the output dimension, none of them custom
    if (!(!specs.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("verify: give at least one specification"));
    }
    for (const Specification &spec : specs) {
        if (!(spec.type() != SpecType::custom && spec.type() != SpecType::logic &&
              spec.type() != SpecType::invariant)) {
            CORA_FAIL(Error::not_supported,
                      std::string("verify: decides safe and unsafe sets, not custom "
                                  "specifications or invariants"));
        }
    }
    const int64_t p = C ? C->shape()[0] : n;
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


    // Dispatch ------------------------------------------------------------------------------------

    // the support function algorithm decides unsafe sets of one halfspace only
    if (std::holds_alternative<alg::ReachAvoidSupportFunction>(alg)) {
        for (const Specification &spec : specs) {
            if (!(spec.type() != SpecType::unsafe_set || priv_spec_rows(spec).size() == 1)) {
                CORA_FAIL(Error::not_supported,
                          std::string("verify: reach_avoid_support_function takes unsafe "
                                      "sets of one halfspace; use reach_avoid_zonotope"));
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

VerifyResult LinearSys::verify(const ReachProblem<> &problem,
                               const std::vector<Specification> &specs,
                               const alg::LinearVerify &alg) const {
    // check inputs
    InputChecks checks;

    if (checks.on()) {
        aux_check_inputs(*this, problem, specs, alg);
    }
    // 1. the initial and the input set
    const Zonotope &R0 = *problem.initial_set, &U = *problem.input_set;
    // 2. the Krylov algorithm
    if (const auto *krylov = std::get_if<alg::ReachAvoidKrylov>(&alg)) {
        return priv_verify_ra_krylov(*this, R0, U, problem.t_final, specs, *krylov);
    }
    // 3. the support function algorithm
    if (std::holds_alternative<alg::ReachAvoidSupportFunction>(alg)) {
        return priv_verify_ra_support_function(*this, R0, U, problem.t_final, specs);
    }
    // 4. the zonotope algorithm
    return priv_verify_ra_zonotope(*this, R0, U, problem.t_final, specs);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
