// flow - the algorithm of the flow of a location: one that goes step by step
//
// A location of a hybrid automaton runs the algorithm of its flow until the sets leave the
// invariant, which happens at a step that is not known before; so it takes the steps one at a
// time, and its algorithm must have start(sys, problem) (steps.h), not run only. FlowAlgorithm
// holds any such algorithm, built-in or one's own, without its type: alg::Standard for a LinearSys,
// alg::Linearization or alg::Polynomialization for a NonlinearSys, or a struct of one's own with
// start for one of the classes of flows. alg::LinParamStandard, whose reach has run only, is a flow
// too: the location takes its steps itself. A struct with run only does not convert; the compiler
// says what is needed.
//
// See also: hybrid_standard.h, steps.h, algorithm.h

// Authors:       Claude Opus 5.5
// Written:       11-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA runs a fixed algorithm per class of flow, with the options of the automaton.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/algorithms/lin_param_standard.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <concepts>
#include <memory>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <utility>

namespace cora::dynamics::alg {
// What a flow is ----------------------------------------------------------------------------------

/// Whether A goes step by step on a flow of the class Sys, with zonotopes or polynomial zonotopes.
template <class A, class Sys>
concept StepsOn = Stepwise<A, const Sys &, const ReachProblem<> &> ||
                  Stepwise<A, const Sys &, const ReachProblem<sets::PolyZonotope> &> ||
                  (std::same_as<A, LinParamStandard> && std::same_as<Sys, LinParamSys>);

/// Whether A can be the algorithm of a flow: a name, its fields, and steps for one of the classes
/// of flows.
template <class A>
concept IsFlowAlgorithm = requires {
    { A::name } -> std::convertible_to<const char *>;
    A::fields();
} && (StepsOn<A, LinearSys> || StepsOn<A, LinParamSys> || StepsOn<A, NonlinearSys>);


// The FlowAlgorithm -------------------------------------------------------------------------------

/// The algorithm of the flow of a location, without its type.
class FlowAlgorithm {
  public:
    /// What the algorithm of a flow does; an algorithm from another language implements it.
    class Concept {
      public:
        /// The model is deleted through this interface.
        virtual ~Concept() = default;
        /// The name of the algorithm.
        virtual std::string name() const = 0;
        /// Refuses invalid values of the options, with the step size of the location.
        virtual void validate(double time_step) const = 0;
        /// The step size the algorithm names itself (its field time_step), 0 if it names none.
        virtual double time_step() const = 0;
        /// The struct of the algorithm if it is of the type `type`, else none.
        virtual const void *target(const std::type_info &type) const = 0;
        /// Whether the algorithm has steps for the class of `sys`.
        virtual bool fits(const LinearSys &sys) const = 0;
        /// Whether the algorithm has steps for the class of `sys`.
        virtual bool fits(const LinParamSys &sys) const = 0;
        /// Whether the algorithm has steps for the class of `sys`.
        virtual bool fits(const NonlinearSys &sys) const = 0;
        /// The steps on `sys` from `problem` with the step size of the location.
        virtual Steps<> start(const LinearSys &sys, const ReachProblem<> &problem,
                              double time_step) const = 0;
        /// The steps on `sys` from `problem` with the step size of the location.
        virtual Steps<> start(const LinParamSys &sys, const ReachProblem<> &problem,
                              double time_step) const = 0;
        /// The steps on `sys` from `problem` with the step size of the location.
        virtual Steps<> start(const NonlinearSys &sys, const ReachProblem<> &problem,
                              double time_step) const = 0;
    };

    /// The flow of the struct `algorithm`: a name, fields and start for a class of flows.
    template <class A>
        requires(!std::is_same_v<std::decay_t<A>, FlowAlgorithm> && IsFlowAlgorithm<A>)
    FlowAlgorithm(A algorithm) // NOLINT(google-explicit-constructor): a struct is passed as is
        : model_(std::make_shared<const Model<A>>(std::move(algorithm))) {}

    /// An algorithm without steps (run only) is no flow: the compiler says what is needed.
    template <class A>
        requires(requires {
            A::name;
            A::fields();
        } && !IsFlowAlgorithm<A>)
    FlowAlgorithm(A) { // NOLINT(google-explicit-constructor): refused with a message
        static_assert(IsFlowAlgorithm<A>,
                      "a flow needs an algorithm that goes step by step: a name, fields() and "
                      "start(sys, problem) for a LinearSys, LinParamSys or NonlinearSys (steps.h); "
                      "run only does not do");
    }

    /// The flow of a model that is not a C++ struct (one written in Python).
    explicit FlowAlgorithm(std::shared_ptr<const Concept> model) : model_(std::move(model)) {}

    /// The name of the algorithm.
    std::string name() const { return model_->name(); }

    /// Refuses invalid values of the options, with the step size of the location.
    void validate(double time_step) const { model_->validate(time_step); }

    /// The step size the algorithm names itself, 0 if none.
    double time_step() const { return model_->time_step(); }

    /// The struct of the algorithm if it is an A (a built-in one the location runs itself).
    template <class A>
    const A *get() const {
        return static_cast<const A *>(model_->target(typeid(A)));
    }

    /// Whether the algorithm has steps for the class of `sys`.
    template <class Sys>
    bool fits(const Sys &sys) const {
        return model_->fits(sys);
    }

    /// The steps on `sys` from `problem`, with the step size of the location; they refer to `sys`
    /// and `problem`, which must outlive them.
    template <class Sys>
    Steps<> start(const Sys &sys, const ReachProblem<> &problem, double time_step) const {
        return model_->start(sys, problem, time_step);
    }

  private:
    /// The struct of the algorithm behind the interface.
    template <class A>
    class Model final : public Concept {
      public:
        /// The model of `algorithm`.
        explicit Model(A algorithm) : algorithm_(std::move(algorithm)) {}

        /// The name of the struct.
        std::string name() const override { return A::name; }

        /// The checks of the fields with the step size of the location, then the rules across.
        void validate(double time_step) const override {
            cora::validate_options(with_time_step(time_step));
        }

        /// The field time_step, if the struct has one.
        double time_step() const override {
            if constexpr (requires { static_cast<double>(algorithm_.time_step); }) {
                return static_cast<double>(algorithm_.time_step);
            } else {
                return 0;
            }
        }

        /// The struct, if it is of the type asked for.
        const void *target(const std::type_info &type) const override {
            return type == typeid(A) ? &algorithm_ : nullptr;
        }

        /// Whether the struct has steps for a LinearSys.
        bool fits(const LinearSys &) const override { return StepsOn<A, LinearSys>; }

        /// Whether the struct has steps for a LinParamSys.
        bool fits(const LinParamSys &) const override { return StepsOn<A, LinParamSys>; }

        /// Whether the struct has steps for a NonlinearSys.
        bool fits(const NonlinearSys &) const override { return StepsOn<A, NonlinearSys>; }

        /// The steps on a LinearSys.
        Steps<> start(const LinearSys &sys, const ReachProblem<> &problem,
                      double time_step) const override {
            return steps_of(sys, problem, time_step, "LinearSys");
        }

        /// The steps on a LinParamSys.
        Steps<> start(const LinParamSys &sys, const ReachProblem<> &problem,
                      double time_step) const override {
            return steps_of(sys, problem, time_step, "LinParamSys");
        }

        /// The steps on a NonlinearSys.
        Steps<> start(const NonlinearSys &sys, const ReachProblem<> &problem,
                      double time_step) const override {
            return steps_of(sys, problem, time_step, "NonlinearSys");
        }

      private:
        /// The steps and the copy of the algorithm they may refer to.
        template <class T>
        struct Kept {
            std::shared_ptr<const A> algorithm; ///< the algorithm with the step size
            T steps;                            ///< its steps

            /// The set before the first step.
            auto initial() const { return steps.initial(); }
            /// The next step, none after the last.
            auto next() { return steps.next(); }
        };

        /// The struct with the step size of the location, if it has the field.
        A with_time_step(double time_step) const {
            A out = algorithm_;
            if constexpr (requires { out.time_step = time_step; }) {
                out.time_step = time_step;
            }
            return out;
        }

        /// The steps of the struct on `sys` with zonotopes; refused if it has none for the class.
        template <class Sys>
        Steps<> steps_of(const Sys &sys, const ReachProblem<> &problem, double time_step,
                         const char *system) const {
            if constexpr (Stepwise<A, const Sys &, const ReachProblem<> &>) {
                auto algorithm = std::make_shared<const A>(with_time_step(time_step));
                auto steps = algorithm->start(sys, problem);
                return Steps<>(Kept<decltype(steps)>{std::move(algorithm), std::move(steps)});
            } else {
                CORA_FAIL(Error::not_supported, std::string("the algorithm '") + A::name +
                                                    "' has no steps on zonotopes for a " + system +
                                                    " flow; it needs start(const " + system +
                                                    " &, const ReachProblem<> &)");
            }
        }

        /// The algorithm of the user, or the library.
        A algorithm_;
    };

    /// The model, shared by the copies.
    std::shared_ptr<const Concept> model_;
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
