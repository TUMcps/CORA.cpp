// lifted - the algorithms of NonlinearSys::reach on a system with uncertain parameters
//
// Parameters given as numbers leave the nonlinear system at them. Else the steps are those of the
// system whose states (constant parameters) or inputs (varying ones) include the parameters, from
// X0 x P or for the inputs U x P, and every set is projected back to the states.
//
// Syntax:
//           Steps<> S = alg.start(sys, problem);
//
// Inputs:
//           alg - alg::Linearization or alg::LinearizationAdaptive
//           sys - a nonlinear system with uncertain parameters
//           problem - the reach problem, with one parameter_set for all steps
//
// Outputs:
//           S - the steps
//
// See also: NonlinParamSys::nonlinear_sys, NonlinearSys::reach

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA has the linearization over the parameters alone
// CORALean: ContDynamics/NonlinParamSys/Operations/ReachFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/nonlin_param_sys/nonlin_param_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization_adaptive.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlin_param_sys/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

using namespace cora::sets;

namespace cora::dynamics::alg {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A nonlinear system and its problem, which the steps on it refer to.
struct Lifted {
    NonlinearSys sys;
    ReachProblem<> problem;
};

/// The system of the parameters as numbers, states or inputs, and its problem.
std::unique_ptr<const Lifted> aux_lift(const NonlinParamSys &sys, const ReachProblem<> &problem) {
    priv_check_parameter_set(problem.parameter_set, sys.param_dim(), false);
    const Interval &P = *problem.parameter_set;
    ReachProblem<> out = problem;
    out.parameter_set = std::nullopt;
    // numbers: the system at them
    if (P.inf().data() == P.sup().data()) {
        return std::make_unique<const Lifted>(Lifted{sys.at(P.inf()), out});
    }
    // states or inputs
    const Zonotope Z = P.zonotope();
    if (sys.type() == ParamType::constant) {
        out.initial_set = problem.initial_set->cart_prod(Z);
    } else if (sys.input_dim() == 0) {
        out.input_set = Z;
    } else {
        const Tensor &c = Z.center();
        const int64_t m = sys.input_dim();
        out.input_set = (problem.input_set ? *problem.input_set
                                           : Zonotope(c.zeros_like({m}), c.zeros_like({0, m})))
                            .cart_prod(Z);
    }
    return std::make_unique<const Lifted>(Lifted{sys.nonlinear_sys(), out});
}

/// The steps of an algorithm of NonlinearSys on the lifted system, projected to the states.
class LiftedSteps {
  public:
    template <class Alg>
    LiftedSteps(const Alg &alg, const NonlinParamSys &sys, const ReachProblem<> &problem)
        : n_(sys.dim()), X0_(*problem.initial_set), lifted_(aux_lift(sys, problem)),
          steps_(alg.start(lifted_->sys, lifted_->problem)) {}

    /// The initial set.
    Zonotope initial() const { return X0_; }

    /// The step size, 0 for steps of different lengths.
    double time_step() const { return steps_.time_step(); }

    /// The number of steps, 0 if it is not known.
    std::size_t step_count() const { return steps_.step_count(); }

    /// Whether the steps on the lifted system are proven.
    bool proven() const { return steps_.proven(); }

    /// The next step, none after the last.
    std::optional<Step<>> next() {
        std::optional<Step<>> step = steps_.next();
        if (step) {
            step->time_point = states(step->time_point);
            if (step->time_interval) {
                step->time_interval = states(*step->time_interval);
            }
        }
        return step;
    }

  private:
    /// The first n coordinates of Z.
    Zonotope states(const Zonotope &Z) const {
        return Zonotope(Z.center().slice(0, 0, n_), Z.generators().slice(1, 0, n_));
    }

    int64_t n_;
    Zonotope X0_;
    std::unique_ptr<const Lifted> lifted_;
    Steps<> steps_;
};

} // namespace


// ===========================================  MAIN  =========================================== //

Steps<> Linearization::start(const NonlinParamSys &sys, const ReachProblem<> &problem) const {
    // 1. the steps of the system with the parameters as states or inputs
    return Steps<>(LiftedSteps(*this, sys, problem));
}

Steps<> LinearizationAdaptive::start(const NonlinParamSys &sys,
                                     const ReachProblem<> &problem) const {
    // 1. the steps of the system with the parameters as states or inputs
    return Steps<>(LiftedSteps(*this, sys, problem));
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
