// priv_reach_standard_recurrence - the unproven steps of the algorithm "standard"
//
// Every step encloses the time-point set X_k and e^{A dt} X_k again and adds F X_k; with inputs the
// affine solution of the first step, with the curvature of the constant input, is propagated by
// e^{A dt} and the input solutions accumulate. The rounding errors are not in the sets: no proof.
//
// The sets keep the class of the initial set: a polynomial zonotope stays one (enclose is then
// PolyZonotope::enclose, and the input solutions, zonotopes, are added).
//
// Syntax:
//           Steps<> steps = priv_standard_recurrence(sys, problem, options, obstacle);
//           Steps<PolyZonotope> steps = priv_standard_recurrence(sys, poly_problem, options);
//
// Inputs:
//           sys - the system
//           problem - initial_set, input_set (none: no input) and t_final
//           poly_problem - the same with initial_set a polynomial zonotope
//           options - the options of the algorithm, on the horizon of the problem
//           obstacle - what keeps the proven steps from the problem, for the warning; null for none
//
// Outputs:
//           steps - the steps of the recurrence
//
// See also: priv_standard_stepper.h
//
// References:
//    [1] A. Girard. "Reachability of uncertain linear systems using zonotopes", HSCC 2005, LNCS
//        3414, pp. 291-305.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6, Claude Opus 5.6
// Written:       08-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@linearSys/private/priv_reach_standard.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_reach_standard_recurrence.h"
#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/global/error.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "dynamics/linear_sys/private/priv_standard_stepper.h"

#include <mutex>
#include <set>
#include <string>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Tells once per obstacle and process that the recurrence runs in place of the proven steps.
void aux_warn_unproven(const char *obstacle) {
    static std::mutex mutex;
    static std::set<std::string> told;
    {
        const std::scoped_lock lock(mutex);
        if (!told.insert(obstacle).second) {
            return;
        }
    }
    warn(Warning::unsound,
         std::string("the proven steps do not take ") + obstacle +
             " yet; the recurrence runs instead: its sets are not proven (proven is false), leave "
             "out the rounding errors and can differ from those of one system and one zonotope in "
             "float64 on the CPU without a gradient");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Steps<> priv_standard_recurrence(const LinearSys &sys, const ReachProblem<> &problem,
                                 const Standard &options, const char *obstacle) {
    // 1. the warning, if it is not another reduction that asks for the recurrence
    if (obstacle != nullptr) {
        aux_warn_unproven(obstacle);
    }
    // 2. the matrices of the step and the inputs, once
    return Steps<>(StandardStepper<Zonotope>(sys, problem, options));
}

Steps<PolyZonotope> priv_standard_recurrence(const LinearSys &sys,
                                             const ReachProblem<PolyZonotope> &problem,
                                             const Standard &options) {
    // 1. the warning
    aux_warn_unproven("a polynomial zonotope");
    // 2. the matrices of the step and the inputs, once
    return Steps<PolyZonotope>(StandardStepper<PolyZonotope>(sys, problem, options));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
