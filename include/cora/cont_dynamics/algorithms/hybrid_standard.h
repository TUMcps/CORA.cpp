// hybrid_standard - the "standard" algorithm of HybridAutomaton::reach
//
// In each location the algorithm of its flow (Standard for a linear one, Linearization for a
// nonlinear one) runs until the sets leave the invariant, then every hit guard is intersected and
// the jump taken. The options of the flows are those of the locations that use them;
// guard_intersect chooses how the guards are intersected. Choose it for every hybrid automaton: it
// is the one algorithm.
//
// Syntax:
//           sys.reach(problem, alg::HybridStandard{.time_step = {0.01}});
//
// Options:
//           time_step - one step size, or one per location, required; each positive and finite;
//             required
//           taylor_terms - the order of the Taylor series of the curvature enlargement; >= 1;
//             default: 10
//           zonotope_order - the order the sets are reduced to per step; >= 1; default: 50
//           intermediate_terms - a LinParamSys flow: its LinParamStandard::intermediate_terms; >=
//             2; default: 2
//           tensor_order - a NonlinearSys flow: its Linearization::tensor_order; 2 or 3; default: 2
//           error_order - a NonlinearSys flow: its Linearization::error_order; >= 1 (needed at
//             tensor_order 3); default: 0
//           intermediate_order - a NonlinearSys flow: its Linearization::intermediate_order; >= 1
//             (needed at tensor_order 3); default: 0
//           polynomialization - a NonlinearSys flow: alg::Polynomialization (poly sets); default:
//             false
//           guard_intersect - how the guards are intersected; default: ZonoGirard{}
//           linear_step - a NonlinearSys flow: its Linearization::linear_step; a LinearSys flow:
//             coralean runs the step of the verified float implementation; default: closed_form
//           check_flow - drop the sets whose flow cannot cross a guard; default: true
//           time_point_swap - a lone hit of a hyperplane takes the next time point; default: true
//           check_flow_certified - a LinearSys flow: the certified flow check (the guard normal
//             oriented by an invariant row, a set dropped only where the flow is certified inward);
//             default: true
//           error_bound - How the error of the linearization is bounded; default: region
//
// See also: hybrid_automaton.h, standard.h, linearization.h
//
// References: none (the guard intersections cite their papers)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Mark Wetzlinger
// CORA: hybridDynamics/@hybridAutomaton/reach.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/checks.h"
#include "cora/cont_dynamics/algorithms/error_bound.h"
#include "cora/cont_dynamics/algorithms/guard_intersect.h"
#include "cora/cont_dynamics/algorithms/linear_step.h"
#include "cora/cont_dynamics/algorithms/zono_girard.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/global/settings.h"

#include <string>
#include <tuple>
#include <variant>
#include <vector>

namespace cora::dynamics::alg {
/// The reach of a hybrid automaton with the linear algorithm "standard": in each location the
/// algorithm Standard (a NonlinearSys flow: Linearization) until the sets leave the invariant, then
/// one jump per hit guard.
struct HybridStandard {
    std::vector<double> time_step; ///< one step size, or one per location, required
    int taylor_terms = 10;         ///< the order of the Taylor series of the curvature enlargement
    int zonotope_order = 50;       ///< the order the sets are reduced to per step
    int intermediate_terms = 2;    ///< a LinParamSys flow: its LinParamStandard::intermediate_terms
    int tensor_order = 2;          ///< a NonlinearSys flow: its Linearization::tensor_order
    int error_order = 0;           ///< a NonlinearSys flow: its Linearization::error_order
    int intermediate_order = 0;    ///< a NonlinearSys flow: its Linearization::intermediate_order
    bool polynomialization = false; ///< a NonlinearSys flow: alg::Polynomialization (poly sets)
    GuardIntersect guard_intersect = ZonoGirard{};    ///< how the guards are intersected
    LinearStep linear_step = LinearStep::closed_form; ///< a NonlinearSys flow: its
                                                      ///< Linearization::linear_step; a LinearSys
                                                      ///< flow: coralean runs the step of
                                                      ///< the verified float implementation
    bool check_flow = true;           ///< drop the sets whose flow cannot cross a guard
    bool time_point_swap = true;      ///< a lone hit of a hyperplane takes the next time point
    bool check_flow_certified = true; ///< a LinearSys flow: the certified flow check (the guard
                                      ///< normal oriented by an invariant row, a set dropped only
                                      ///< where the flow is certified inward)
    /// How the error of the linearization is bounded.
    ErrorBound error_bound = ErrorBound::region;

    // the fields as Python sees them, and their checks
    static constexpr const char *name = "standard";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        // one entry per member, in the order of the struct
        return std::make_tuple(field("time_step", &HybridStandard::time_step),
                               field("taylor_terms", &HybridStandard::taylor_terms),
                               field("zonotope_order", &HybridStandard::zonotope_order),
                               field("intermediate_terms", &HybridStandard::intermediate_terms),
                               field("tensor_order", &HybridStandard::tensor_order),
                               field("error_order", &HybridStandard::error_order),
                               field("intermediate_order", &HybridStandard::intermediate_order),
                               field("polynomialization", &HybridStandard::polynomialization),
                               field("guard_intersect", &HybridStandard::guard_intersect),
                               field("linear_step", &HybridStandard::linear_step),
                               // the filter of the jumps
                               field("check_flow", &HybridStandard::check_flow),
                               field("time_point_swap", &HybridStandard::time_point_swap),
                               field("check_flow_certified", &HybridStandard::check_flow_certified),
                               field("error_bound", &HybridStandard::error_bound));
    }

    /// Refuses invalid values of the options.
    void validate() const;
};

/// Raises if a constant of HybridStandard is out of its range.
inline void check_hybrid_standard(const HybridStandard &o) {
    if (!(!o.time_step.empty())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("HybridStandard: time_step must give one step size, or one per "
                              "location, e.g. {.time_step = {0.01}}"));
    }
}

/// Refuses invalid values of the options.
inline void HybridStandard::validate() const {
    // check inputs
    Validation checks;
    if (checks.on()) {
        check_hybrid_standard(*this);
    }

    // every step size and order, then the guard method
    for (double dt : time_step) {
        validate_time_step(dt, "HybridStandard");
    }
    validate_order(taylor_terms, 1, "taylor_terms", "HybridStandard");
    validate_order(zonotope_order, 1, "zonotope_order", "HybridStandard");
    validate_order(intermediate_terms, 2, "intermediate_terms", "HybridStandard");
    validate_tensor_orders(tensor_order, error_order, intermediate_order, "HybridStandard");
    std::visit([](const auto &g) { g.validate(); }, guard_intersect);
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
