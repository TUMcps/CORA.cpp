// verify - whether every run of a nonlinear system satisfies a signal temporal logic formula
//
// Computes the reachable set of the problem by the algorithm and checks the formula on it by
// model checking ("rtl" by default, see Stl::model_check_reach_set): true means the formula holds
// for every run from the initial set under the inputs of the input set; false that it is not
// shown (the reachable set over-approximates the runs). Raises Error::wrong_value for another
// method.
//
// Syntax:
//           bool ok = sys.verify(problem, spec, alg);
//           bool ok = sys.verify(problem, spec, alg, method);
//
// Inputs:
//           sys - a nonlinear system
//           problem - the problem of reach: initial_set, input_set, t_final
//           spec - the formula, an Stl whose time horizon fits t_final
//           alg - an algorithm of NonlinearSys::reach
//           method - how the formula is checked on the reachable set (optional):
//             "rtl" (default)   the formula rewritten in reachset temporal logic
//             "signals"         the Kleene signals of the propositions
//             "incremental"     the online analysis of the steps
//
// Outputs:
//           ok - whether the formula is shown to hold
//
// See also: reach, Stl::model_check_reach_set

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contDynamics/@contDynamics/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/algorithm.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/specification/stl.h"

#include <string>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The method is one of the model checks.
void aux_check_inputs(const std::string &method) {
    if (!(method == "rtl" || method == "signals" || method == "incremental")) {
        CORA_FAIL(Error::wrong_value,
                  "method must be \"rtl\", \"signals\" or \"incremental\", not \"" + method + "\"");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool NonlinearSys::verify(const ReachProblem<> &problem, const specification::Stl &spec,
                          const alg::ReachOf<NonlinearSys> &alg, const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method);
    }

    // 1. the reachable set
    const ReachSet<> R = reach(problem, alg);
    // 2. whether the formula holds on it
    return spec.model_check_reach_set(R, method);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
