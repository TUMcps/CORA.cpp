// algorithm - one type for an algorithm of an operation, built-in or one's own
//
// A struct with a name, a field list fields() (the options with their checks), an optional
// validate_across() for the rules across options, and either run(args...), which computes the
// result of the operation from its arguments (the system first), or start(args...), which returns
// the steps of the algorithm (steps.h); not both. Algorithm<R(Args...)> holds any such struct
// without its type: the built-in algorithms and those of one's own are passed alike,
// sys.reach(problem, alg::Standard{...}) or sys.reach(problem, MyAlgorithm{...}), and the system
// checks the problem and the options, then runs it. A struct that does not fit the system
// (alg::Linearization for a LinearSys) does not convert, and the system refuses it at compile
// time. A variant of algorithms converts too, for the callers that choose one by name. An
// optional check(args...) refuses arguments the algorithm cannot take. An algorithm from another
// language is an Algorithm made from a Concept of its own.
//
// See also: algorithms.h, common_options.h, options.h
//
// References: none (an interface of the library, not an algorithm)

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA's algorithms are the fixed strings of its options.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/steps.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/error.h"
#include "cora/global/options.h"
#include "cora/sets/zonotope/zonotope.h"

#include <chrono>
#include <concepts>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace cora::dynamics::alg {
namespace detail {

/// Whether T is a std::variant.
template <class T>
struct IsVariant : std::false_type {};

/// A std::variant is one.
template <class... As>
struct IsVariant<std::variant<As...>> : std::true_type {};

/// Whether R is a ReachSet<S>.
template <class R>
struct IsReachSet : std::false_type {};

/// A ReachSet<S> is one.
template <class S>
struct IsReachSet<ReachSet<S>> : std::true_type {};

/// The class of the sets of the steps of an operation with the result R (ReachSet<S>); else the
/// zonotope, which the operation does not use.
template <class R>
struct SetOfResult {
    /// The class of the sets.
    using type = sets::Zonotope;
};

/// The sets of a ReachSet<S> are S.
template <class S>
struct SetOfResult<ReachSet<S>> {
    /// The class of the sets.
    using type = S;
};

} // namespace detail


// What an algorithm is ----------------------------------------------------------------------------

/// What a struct needs to be an algorithm of an operation with the signature R(Args...): a name,
/// its fields, and either run(args...) that returns R, or start(args...) that returns the steps
/// whose collection is R; not both.
template <class A, class R, class... Args>
concept IsAlgorithm = !detail::IsVariant<A>::value &&
                      requires(const A &a, Args... args) {
                          { A::name } -> std::convertible_to<const char *>;
                          A::fields();
                      } && !(Runnable<A, Args...> && Stepwise<A, Args...>) &&
                      ((Runnable<A, Args...> && requires(const A &a, Args... args) {
                           { a.run(args...) } -> std::convertible_to<R>;
                       }) || (Stepwise<A, Args...> && requires(const A &a, Args... args) {
                           { collect(a.start(args...)) } -> std::convertible_to<R>;
                       }));

namespace detail {

/// Whether every alternative of a variant is an algorithm of the operation.
template <class V, class R, class... Args>
struct AllAlgorithms : std::false_type {};

/// The alternatives of a variant.
template <class... As, class R, class... Args>
struct AllAlgorithms<std::variant<As...>, R, Args...>
    : std::bool_constant<(IsAlgorithm<As, R, Args...> && ...)> {};

/// The problem of an operation: its second argument (the first is the system), none without one.
template <class... Args>
struct ProblemOf {
    /// No problem.
    using type = std::monostate;
};

/// The second argument, without const and reference.
template <class A, class B, class... Rest>
struct ProblemOf<A, B, Rest...> {
    /// The problem.
    using type = std::decay_t<B>;
};

} // namespace detail

/// A variant of algorithms of the operation: each alternative is one.
template <class V, class R, class... Args>
concept IsVariantOfAlgorithms = detail::AllAlgorithms<V, R, Args...>::value;


// The Algorithm -----------------------------------------------------------------------------------

/// An algorithm of an operation with the signature R(Args...), without its type.
template <class Signature>
class Algorithm;

/// The algorithm for the operation R(Args...): the arguments are those of the operation, the
/// system first unless the operation is static.
template <class R, class... Args>
class Algorithm<R(Args...)> {
  public:
    /// The class of the sets of the steps (for a ReachSet<S> result, S).
    using Set = typename detail::SetOfResult<R>::type;
    /// The problem of the operation, its second argument (std::monostate if it has none).
    using Problem = typename detail::ProblemOf<Args...>::type;

    /// What an algorithm does; an algorithm from another language implements it.
    class Concept {
      public:
        /// The model is deleted through this interface.
        virtual ~Concept() = default;

        /// The name of the algorithm.
        virtual std::string name() const = 0;

        /// Refuses invalid values of the options, as validate_options does for a struct.
        virtual void validate() const = 0;

        /// Refuses invalid values of the options for a call with `problem`: also a value above
        /// the field of the problem its option names. validate() by default.
        virtual void validate_call(const Problem &problem) const {
            (void)problem;
            validate();
        }

        /// The options: names, types, limits, descriptions and defaults.
        virtual std::vector<OptionInfo> options() const = 0;

        /// Refuses arguments that this algorithm cannot take; the system calls it, with the other
        /// checks of the inputs, before the algorithm runs. Nothing by default.
        virtual void check(Args...) const {}

        /// Computes the result of the operation.
        virtual R run(Args... args) const = 0;

        /// The steps of the algorithm; Error::not_supported if it has run only, which is what an
        /// algorithm from another language gets unless it overrides this.
        virtual Steps<Set> start(Args...) const {
            CORA_FAIL(Error::not_supported,
                      "the algorithm '" + name() + "' has no steps (it has run only)");
        }
    };

    /// The algorithm of the struct `algorithm` (a name, fields and run or start), or a variant of
    /// such structs.
    template <class A>
        requires(!std::is_same_v<std::decay_t<A>, Algorithm> &&
                 (IsAlgorithm<A, R, Args...> || IsVariantOfAlgorithms<A, R, Args...>))
    Algorithm(A algorithm) // NOLINT(google-explicit-constructor): a struct is passed as is
        : model_(std::make_shared<const Model<A>>(std::move(algorithm))) {}

    /// The algorithm of a model that is not a C++ struct (one registered from Python).
    explicit Algorithm(std::shared_ptr<const Concept> model) : model_(std::move(model)) {}

    /// The name of the algorithm.
    std::string name() const { return model_->name(); }

    /// Refuses invalid values of the options.
    void validate() const { model_->validate(); }

    /// Refuses invalid values of the options for a call of `operation` ("LinearSys.reach") with
    /// `problem`: also those above the bounds the problem sets.
    void validate_call(const Problem &problem) const { model_->validate_call(problem); }

    /// The options of the algorithm.
    std::vector<OptionInfo> options() const { return model_->options(); }

    /// Refuses the arguments of the operation that the algorithm cannot take: its check(args...)
    /// if the struct has one (a partition that does not fit the system, a batch of sets).
    void check(Args... args) const { model_->check(args...); }

    /// Computes the result of the operation with the arguments of the operation; a ReachSet
    /// records the name of the algorithm and the time it took.
    R run(Args... args) const {
        if constexpr (detail::IsReachSet<R>::value) {
            const auto start = std::chrono::steady_clock::now();
            R result = model_->run(args...);
            result.algorithm = name();
            result.computing_time =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            return result;
        } else {
            return model_->run(args...);
        }
    }

    /// The steps of the algorithm, for the arguments of the operation. They refer to the
    /// arguments, which must outlive them.
    Steps<Set> start(Args... args) const { return model_->start(args...); }

  private:
    /// The struct (or variant) of the algorithm behind the interface.
    template <class A>
    class Model final : public Concept {
      public:
        /// The model of `algorithm`.
        explicit Model(A algorithm) : algorithm_(std::move(algorithm)) {}

        /// The name of the algorithm.
        std::string name() const override {
            return apply(
                [](const auto &a) { return std::string(std::decay_t<decltype(a)>::name); });
        }

        /// The checks of the fields, then the rules across options.
        void validate() const override { validate_options(algorithm_); }

        /// The checks of validate() under the name of the operation, with the bounds of the
        /// problem.
        void validate_call(const Problem &problem) const override {
            validate_options(algorithm_, problem);
        }

        /// The options of the fields, with the defaults of the struct.
        std::vector<OptionInfo> options() const override {
            return apply(
                [](const auto &a) { return describe_fields<std::decay_t<decltype(a)>>(); });
        }

        /// The function check of the struct, if it has one.
        void check(Args... args) const override {
            apply([&](const auto &a) { check_of(a, args...); });
        }

        /// The function run of the struct, or the steps of its start collected.
        R run(Args... args) const override {
            return apply([&](const auto &a) -> R { return run_algorithm(a, args...); });
        }

        /// The steps of the struct; refused for one with run only.
        Steps<Set> start(Args... args) const override {
            return apply([&](const auto &a) -> Steps<Set> {
                if constexpr (Stepwise<std::decay_t<decltype(a)>, Args...>) {
                    return Steps<Set>(a.start(args...));
                } else {
                    CORA_FAIL(Error::not_supported, std::string("the algorithm '") +
                                                        std::decay_t<decltype(a)>::name +
                                                        "' has no steps (it has run only)");
                }
            });
        }

      private:
        /// The function check of an alternative, if it has one (a function of its own: GCC 12
        /// cannot capture the pack of arguments in the requires-expression of a lambda).
        template <class Alternative>
        static void check_of(const Alternative &alternative, Args... args) {
            if constexpr (requires { alternative.check(args...); }) {
                alternative.check(args...);
            }
        }

        /// Calls f with the struct, or with the alternative that a variant holds.
        template <class F>
        decltype(auto) apply(F &&f) const {
            if constexpr (detail::IsVariant<A>::value) {
                return std::visit(std::forward<F>(f), algorithm_);
            } else {
                return std::forward<F>(f)(algorithm_);
            }
        }

        /// The algorithm of the user, or the library.
        A algorithm_;
    };

    /// The model, shared by the copies.
    std::shared_ptr<const Concept> model_;
};

/// An algorithm of an operation of the system Sys that takes a problem.
template <class R, class Sys, class Problem>
using AlgorithmOf = Algorithm<R(const Sys &, const Problem &)>;


// The aliases -------------------------------------------------------------------------------------

/// Whether A is no algorithm of the operation Target (an Algorithm<R(Args...)>): the constraint of
/// the overload that refuses it at compile time. A name is no such argument: it picks the overload
/// that takes the algorithm by name.
template <class A, class Target>
concept DoesNotFit =
    !std::convertible_to<const A &, Target> && !std::convertible_to<const A &, std::string_view>;

/// An algorithm of the reachable sets of the system Sys, for sets of the class S.
template <class Sys, class S = sets::Zonotope>
using ReachOf = Algorithm<ReachSet<S>(const Sys &, const ReachProblem<S> &)>;

/// The checks of the options of a struct and of a variant of algorithms, found in this namespace
/// as well, so that the one below does not hide them.
using cora::validate_options;

/// Refuses the values of the options of an algorithm, as validate_options does for a struct: the
/// checks of its fields, then its validate_across().
template <class Signature>
void validate_options(const Algorithm<Signature> &algorithm) {
    algorithm.validate();
}

/// The checks of validate_options(s, problem) for an algorithm without its type.
template <class Signature, class P>
void validate_options(const Algorithm<Signature> &algorithm, const P &problem) {
    algorithm.validate_call(problem);
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
