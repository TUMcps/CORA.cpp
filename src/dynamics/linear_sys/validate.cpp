// validate - the checks of a reach problem against a linear system
//
// Nothing is returned; the function raises if the problem does not fit. The problem needs an
// initial set of dimension n and a positive, finite t_final. An input set needs the system to have
// B, a zonotope of the dimension of the columns of B, and one system with one initial set. reach
// runs these checks once on entry; an algorithm registered from Python runs the same, so a
// prototype raises the messages of the built-in algorithms. Raises Error::wrong_value if there is
// no initial set, t_final is not positive and finite, or an input set is given without B;
// Error::dimension_mismatch if a set has the wrong dimension; Error::not_supported if the problem
// sets a field that a linear system does not use, or for a batch of systems or of initial sets with
// an input set.
//
// Syntax:
//           sys.validate(problem);
//           sys.validate(poly_problem);
//
// Inputs:
//           sys - a linear system
//           problem - the reach problem: initial_set, input_set (none, or a zonotope), t_final
//           poly_problem - the same with initial_set a polynomial zonotope
//
// Outputs:
//           -
//
// See also: reach

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   14-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB CORA checks params inside each reach (validateOptions).

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "dynamics/dynamics/private/priv_linear_terms.h"
#include "dynamics/linear_sys/private/priv_canonical_problem.h"

#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of LinearSys::validate are wrong.
template <class S>
void aux_check_inputs(const LinearSys &self, const ReachProblem<S> &problem) {
    // the fields the system uses
    reject_unused(problem, Uses::disturbance_set | Uses::noise_set);
    // the initial set of the system's dimension and a positive, finite horizon
    if (!(problem.initial_set.has_value())) {
        CORA_FAIL(Error::wrong_value, std::string("the problem needs an initial_set"));
    }
    if (!(problem.initial_set->dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the initial set has the dimension " +
                                                 std::to_string(problem.initial_set->dim()) +
                                                 ", the system " + std::to_string(self.dim()));
    }
    if (!(problem.t_final > 0 && problem.t_final < 1e300)) {
        CORA_FAIL(Error::wrong_value,
                  "t_final must be positive and finite, got " + std::to_string(problem.t_final));
    }
    // the sets of the disturbance and of the noise: E and F
    priv_check_uncertain_sets(self, problem.disturbance_set, problem.noise_set);
    // an input set: B or D, and the dimension of their columns
    if (problem.input_set && self.input_dim() == 0) {
        CORA_FAIL(Error::wrong_value, std::string("an input_set needs B; use LinearSys(A, B)"));
    }
    if (problem.input_set && problem.input_set->dim() != self.input_dim()) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the input set needs the dimension " + std::to_string(self.input_dim()) +
                      " of the columns of B, got " + std::to_string(problem.input_set->dim()));
    }
    // an input, a disturbance or an offset, which is an input too: no batch
    if (!problem.input_set && !problem.disturbance_set && priv_zero_term(self.c())) {
        return;
    }
    if (!((self.A_sparse() || self.A().ndim() == 2) && problem.initial_set->center().ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("with an input set, a disturbance or an offset, one system and "
                              "one initial set"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void LinearSys::validate(const ReachProblem<> &problem) const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem);
    }
}

template <>
void LinearSys::validate(const ReachProblem<PolyZonotope> &problem) const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
