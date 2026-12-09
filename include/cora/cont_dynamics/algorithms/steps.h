// steps - algorithms that go step by step: the step, what start returns, and the loop over it
//
// An algorithm has either run(args...), which returns the result, or start(args...), which returns
// an object that keeps what the steps need and has next() for one step; initial() is the set
// before the first step. From start the library makes run: collect puts the steps into a ReachSet.
// A location of a hybrid automaton takes steps until the sets leave the invariant, and a caller
// that stores nothing (Krylov with a callback) takes them one at a time. Steps<S> holds any such
// object without its type (move-only, one virtual call per step); a built-in algorithm declares
// `Steps<> start(sys, problem) const` and keeps the class with the state in its source file. A
// step has the set at its end and, if there is one, the set over it, the time it covers and
// further sets (the algebraic variables, the error); Step<PolyZonotope> holds polynomial sets.
//
// Syntax:
//           auto steps = alg.start(sys, problem);
//           std::optional<Step<>> step = steps.next();
//           ReachSet<> R = run_algorithm(alg, sys, problem);
//           ReachSet<> R = collect(alg.start(sys, problem));
//           for_each_step(alg.start(sys, problem), f);
//
// See also: algorithm.h, standard.h, linearization_adaptive.h, krylov.h, dae_linearization.h

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA has one function per algorithm and no common interface of its steps.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/cont_dynamics.h"
#include "cora/cont_set/zonotope/zonotope.h"

#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace cora::dynamics::alg {
// The step ----------------------------------------------------------------------------------------

/// One step: the set at its end and what else the algorithm has of it.
template <class S = sets::Zonotope>
struct Step {
    /// The set at the end of the step.
    S time_point;
    /// The set over the step, if the algorithm has one.
    std::optional<S> time_interval = std::nullopt;
    /// The time that the step covers.
    double length = 0;
    /// The time at its end, if the algorithm keeps it exactly (else the sum of the lengths).
    std::optional<double> time = std::nullopt;
    /// The algebraic variables over the step (differential-algebraic systems).
    std::optional<sets::Zonotope> algebraic = std::nullopt;
    /// The error added to the sets of the step, if the algorithm has one.
    std::optional<sets::Zonotope> error = std::nullopt;
};

/// How a run that an algorithm ended by itself ended.
enum class Ending {
    /// The algorithm reached the horizon.
    completed,
    /// The sets grew without bound and the algorithm stopped.
    exploded
};

/// What start returns: the set before the first step, and next(), which returns the next step or
/// nothing after the last one.
template <class T>
concept StepSource = requires(T &steps) {
    steps.initial();
    static_cast<bool>(steps.next());
    *steps.next();
};

/// An algorithm with run(args...).
template <class A, class... Args>
concept Runnable = requires(const A &algorithm, Args... args) { algorithm.run(args...); };

namespace detail {

/// The members of a step of an algorithm's own type, read as a Step<S>.
template <class S, class T>
Step<S> to_step(T &&own) {
    Step<S> step{std::move(own.time_point)};
    if constexpr (requires { own.time_interval.has_value(); }) {
        step.time_interval = std::move(own.time_interval);
    } else if constexpr (requires { own.time_interval; }) {
        step.time_interval = std::move(own.time_interval);
    }
    if constexpr (requires { own.length; }) {
        step.length = own.length;
    }
    if constexpr (requires { own.time; }) {
        step.time = own.time;
    }
    if constexpr (requires { own.algebraic; }) {
        step.algebraic = std::move(own.algebraic);
    }
    if constexpr (requires { own.error; }) {
        step.error = std::move(own.error);
    }
    return step;
}

/// Appends a member of a step to a list: an optional one only if it is set.
template <class V, class M>
void append(std::vector<V> &list, M &&member) {
    if constexpr (requires { member.has_value(); }) {
        if (member.has_value()) {
            list.push_back(std::move(*member));
        }
    } else {
        list.push_back(std::move(member));
    }
}

} // namespace detail


// The erased steps --------------------------------------------------------------------------------

/// Steps of sets of the class S without the type of the object that computes them.
template <class S = sets::Zonotope>
class Steps {
  public:
    /// Steps of any object with initial() and next(): its type is erased.
    template <class T>
        requires(!std::is_same_v<std::remove_cvref_t<T>, Steps> && StepSource<T>)
    Steps(T source) // NOLINT(google-explicit-constructor): the class of the algorithm is returned
        : model_(std::make_unique<Model<T>>(std::move(source))) {}

    /// The steps are moved, not copied: they own the state of the algorithm.
    Steps(Steps &&) noexcept = default;
    /// The steps are moved, not copied: they own the state of the algorithm.
    Steps &operator=(Steps &&) noexcept = default;

    /// The set before the first step.
    S initial() const { return model_->initial(); }

    /// The next step, none after the last.
    std::optional<Step<S>> next() { return model_->next(); }

    /// The step size; 0 if the algorithm has steps of different lengths or does not say.
    double time_step() const { return model_->time_step(); }

    /// How the run ended, if the algorithm ended by itself.
    Ending ending() const { return model_->ending(); }

  private:
    /// What the object of the algorithm does, without its type.
    class Concept {
      public:
        /// The object is deleted through this interface.
        virtual ~Concept() = default;
        /// The set before the first step.
        virtual S initial() const = 0;
        /// The next step, none after the last.
        virtual std::optional<Step<S>> next() = 0;
        /// The step size, 0 if it has none.
        virtual double time_step() const = 0;
        /// How the run ended.
        virtual Ending ending() const = 0;
    };

    /// The object `T` of the algorithm behind the interface.
    template <class T>
    class Model final : public Concept {
      public:
        /// The model of the steps `source`.
        explicit Model(T source) : source_(std::move(source)) {}
        /// The set before the first step.
        S initial() const override { return source_.initial(); }
        /// The next step, as a Step<S> also if the algorithm has a type of its own.
        std::optional<Step<S>> next() override {
            auto step = source_.next();
            if (!step) {
                return std::nullopt;
            }
            if constexpr (std::is_same_v<std::remove_cvref_t<decltype(*step)>, Step<S>>) {
                return step;
            } else {
                return detail::to_step<S>(*step);
            }
        }
        /// The step size of the algorithm, or 0.
        double time_step() const override {
            if constexpr (requires { source_.time_step(); }) {
                return source_.time_step();
            } else {
                return 0;
            }
        }
        /// The ending of the algorithm, or completed.
        Ending ending() const override {
            if constexpr (requires { source_.ending(); }) {
                return source_.ending();
            } else {
                return Ending::completed;
            }
        }

      private:
        /// The object of the algorithm.
        T source_;
    };

    /// The object behind the interface.
    std::unique_ptr<Concept> model_;
};

/// An algorithm with start(args...), which returns a StepSource.
template <class A, class... Args>
concept Stepwise = requires(const A &algorithm, Args... args) {
    { algorithm.start(args...) } -> StepSource;
};

/// The sets of all steps of an algorithm that goes step by step, as ReachSet holds them.
template <StepSource T>
auto collect(T steps) {
    using Set = std::remove_cvref_t<decltype(steps.initial())>;
    ReachSet<Set> R;
    // 1. the step size: none, if the algorithm has steps of different lengths
    if constexpr (requires { steps.time_step(); }) {
        R.time_step = steps.time_step();
    }
    const bool record_times = R.time_step == 0;
    double time = 0;
    if (record_times) {
        R.time.push_back(time);
    }
    // 2. the set before the first step, then the sets of each step
    R.time_point.push_back(steps.initial());
    for (auto step = steps.next(); step; step = steps.next()) {
        if constexpr (requires { step->time_interval; }) {
            detail::append(R.time_interval, std::move(step->time_interval));
        }
        if constexpr (requires { step->algebraic; }) {
            detail::append(R.algebraic, std::move(step->algebraic));
        }
        if constexpr (requires { step->error; }) {
            detail::append(R.error, std::move(step->error));
        }
        if (record_times) {
            if constexpr (requires { step->length; }) {
                time += step->length;
            }
            if constexpr (requires { step->time; }) {
                R.time.push_back(step->time.value_or(time));
            } else {
                R.time.push_back(time);
            }
        }
        R.time_point.push_back(std::move(step->time_point));
    }
    // 3. how the algorithm ended, if it says
    if constexpr (requires { steps.ending(); }) {
        R.exploded = steps.ending() == Ending::exploded;
        R.completed = steps.ending() == Ending::completed;
    }
    return R;
}


// The loops over the steps ------------------------------------------------------------------------

/// Calls f with each step of the algorithm, one at a time, and keeps none.
template <StepSource T, class F>
void for_each_step(T steps, F &&f) {
    for (auto step = steps.next(); step; step = steps.next()) {
        f(*step);
    }
}

/// The result of an algorithm: its run, or the steps that its start gives, collected.
template <class A, class... Args>
auto run_algorithm(const A &algorithm, Args &&...args) {
    static_assert(!(Runnable<A, Args...> && Stepwise<A, Args...>),
                  "an algorithm has run or start, not both");
    if constexpr (Runnable<A, Args...>) {
        return algorithm.run(args...);
    } else {
        return collect(algorithm.start(args...));
    }
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
