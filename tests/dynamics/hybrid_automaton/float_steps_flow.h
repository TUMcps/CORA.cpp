// float_steps_flow - CORALean's float steps as a flow of a location, for the oracle tests
//
// The unproven hybrid reach (guard intersections of guard_intersect) is compared with the oracle's
// hybridAutomaton.reach, whose flows take the float steps LinearSys.reachFloatInput. No algorithm
// of the library runs them in a location, so the tests give them as a flow of their own, with the
// options of the alg::Standard that the oracle reads.
//
// Syntax:
//           alg::HybridStandard mine = test::float_steps(options);
//
// Inputs:
//           options - options of the reach with no flow or one alg::Standard
//
// Outputs:
//           mine - the same options with the float steps as the flow
//
// See also: priv_float_step.h

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "dynamics/linear_sys/private/priv_float_step.h"

#include <memory>
#include <optional>
#include <tuple>
#include <utility>

namespace test {

/// The float steps of one system x' = A x + u from one zonotope.
struct FloatStepsFlow {
    double time_step = 0;    ///< the step size, that of the location
    int taylor_terms = 10;   ///< the order of the Taylor series
    int zonotope_order = 50; ///< the order of the sets

    static constexpr const char *name = "float_steps";

    static constexpr auto fields() {
        using cora::field;
        namespace options = cora::dynamics::alg::options;
        return std::make_tuple(
            field("time_step", &FloatStepsFlow::time_step, options::time_step),
            field("taylor_terms", &FloatStepsFlow::taylor_terms, options::taylor_terms),
            field("zonotope_order", &FloatStepsFlow::zonotope_order, options::zonotope_order));
    }

    /// The steps, which the location takes while its time lasts.
    class Steps {
      public:
        Steps(const cora::dynamics::LinearSys &sys, const cora::dynamics::ReachProblem<> &problem,
              const FloatStepsFlow &flow)
            : stepper_(std::make_unique<cora::dynamics::FloatStepper>(sys.A(), flow.time_step,
                                                                      flow.taylor_terms)),
              start_(*problem.initial_set), dt_(flow.time_step) {
            if (!stepper_->admissible()) {
                CORA_FAIL(cora::Error::wrong_value,
                          "no Taylor order admits the step; shorten the time step");
            }
            run_.emplace(stepper_->run(*problem.input_set, start_, flow.zonotope_order));
        }

        cora::sets::Zonotope initial() const { return start_; }

        double time_step() const { return dt_; }

        // one window of the run and the point at its end per call
        std::optional<cora::dynamics::alg::Step<>> next() {
            cora::sets::Zonotope window = run_->next();
            return std::optional<cora::dynamics::alg::Step<>>(std::in_place, run_->time_point(),
                                                              std::move(window), dt_);
        }

      private:
        std::unique_ptr<cora::dynamics::FloatStepper> stepper_;
        cora::sets::Zonotope start_;
        double dt_;
        std::optional<cora::dynamics::FloatStepper::Run> run_;
    };

    cora::dynamics::alg::Steps<> start(const cora::dynamics::LinearSys &sys,
                                       const cora::dynamics::ReachProblem<> &problem) const {
        return cora::dynamics::alg::Steps<>(Steps(sys, problem, *this));
    }
};

/// The options with the float steps as the flow, with the options of their alg::Standard.
inline cora::dynamics::alg::HybridStandard float_steps(cora::dynamics::alg::HybridStandard a) {
    FloatStepsFlow flow;
    if (!a.flow.empty()) {
        const auto *standard = a.flow.front().get<cora::dynamics::alg::Standard>();
        flow.taylor_terms = standard->taylor_terms;
        flow.zonotope_order = standard->zonotope_order;
    } else {
        const cora::dynamics::alg::Standard standard;
        flow.taylor_terms = standard.taylor_terms;
        flow.zonotope_order = standard.zonotope_order;
    }
    a.flow = {flow};
    return a;
}

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
