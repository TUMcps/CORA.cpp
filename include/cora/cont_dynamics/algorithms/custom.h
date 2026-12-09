// custom - an algorithm of one's own for reach, simulate, verify, conform and identify
//
// A struct with a name, a field list fields() (as the built-in algorithms: the options with their
// checks), an optional validate_across() for the rules across options, and a function run that
// computes the result of the operation from the arguments of the operation, the system first, or
// start and next that compute it step by step (steps.h). The
// struct is passed where a built-in algorithm goes, sys.reach(problem, MyAlgorithm{...}); the
// problem and the options are checked as for a built-in algorithm and run is called, so the library
// needs no change. Custom erases the type of such a struct; the built-in algorithms stay a
// std::variant, so their dispatch costs nothing more. An algorithm that is registered by name, as
// the Python ones, is a Custom made from a Concept of its own: the same entry runs it.
//
// See also: algorithms.h, common_options.h, options.h
//
// References: none (an interface of the library, not an algorithm)

// Authors:       Claude Sonnet 5.5
// Written:       08-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's algorithms are the fixed strings of its options.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/algorithms/steps.h"
#include "cora/global/options.h"

#include <concepts>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace cora::dynamics::alg {

/// What a struct needs to be an algorithm of an operation with the signature R(Args...): a name,
/// its fields, and either run(args...) that returns R, or start(args...) that returns the steps
/// whose collection is R; not both.
template <class A, class R, class... Args>
concept CustomAlgorithm =
    requires(const A &a, Args... args) {
        { A::name } -> std::convertible_to<const char *>;
        A::fields();
    } && !requires { A::built_in; } && !(Runnable<A, Args...> && Stepwise<A, Args...>) &&
    ((Runnable<A, Args...> && requires(const A &a, Args... args) {
         { a.run(args...) } -> std::convertible_to<R>;
     }) || (Stepwise<A, Args...> && requires(const A &a, Args... args) {
         { collect(a.start(args...)) } -> std::convertible_to<R>;
     }));

/// An algorithm of one's own for the operation with the signature R(Args...), without its type.
template <class Signature>
class Custom;

/// The algorithm of one's own for the operation R(Args...): the arguments are those of the
/// operation, the system first unless the operation is static.
template <class R, class... Args>
class Custom<R(Args...)> {
  public:
    /// What an algorithm of one's own does; an algorithm from another language implements it.
    class Concept {
      public:
        /// The model is deleted through this interface.
        virtual ~Concept() = default;

        /// The name of the algorithm.
        virtual std::string name() const = 0;

        /// Refuses invalid values of the options, as validate_options does for a struct.
        virtual void validate() const = 0;

        /// The options: names, types, limits, descriptions and defaults.
        virtual std::vector<OptionInfo> options() const = 0;

        /// Computes the result of the operation.
        virtual R run(Args... args) const = 0;
    };

    /// The algorithm of the struct `algorithm`, which has a name, fields() and run.
    template <class A>
        requires(!std::is_same_v<std::decay_t<A>, Custom> && CustomAlgorithm<A, R, Args...>)
    Custom(A algorithm) // NOLINT(google-explicit-constructor): a struct is passed as is
        : model_(std::make_shared<const Model<A>>(std::move(algorithm))) {}

    /// The algorithm of a model that is not a C++ struct (one registered from Python).
    explicit Custom(std::shared_ptr<const Concept> model) : model_(std::move(model)) {}

    /// The name of the algorithm.
    std::string name() const { return model_->name(); }

    /// Refuses invalid values of the options.
    void validate() const { model_->validate(); }

    /// The options of the algorithm.
    std::vector<OptionInfo> options() const { return model_->options(); }

    /// Computes the result of the operation with the arguments of the operation.
    R run(Args... args) const { return model_->run(args...); }

  private:
    /// The struct of the algorithm behind the interface.
    template <class A>
    class Model final : public Concept {
      public:
        /// The model of `algorithm`.
        explicit Model(A algorithm) : algorithm_(std::move(algorithm)) {}

        /// The name of the algorithm.
        std::string name() const override { return A::name; }

        /// The checks of the fields, then the rules across options.
        void validate() const override { validate_options(algorithm_); }

        /// The options of the fields, with the defaults of the struct.
        std::vector<OptionInfo> options() const override { return describe_fields<A>(); }

        /// The function run of the struct, or the steps of its start collected.
        R run(Args... args) const override { return run_algorithm(algorithm_, args...); }

      private:
        /// The algorithm of the user.
        A algorithm_;
    };

    /// The model, shared by the copies.
    std::shared_ptr<const Concept> model_;
};

/// An algorithm of one's own for an operation of the system Sys that takes a problem.
template <class R, class Sys, class Problem>
using CustomOf = Custom<R(const Sys &, const Problem &)>;

/// The checks of the options of a struct and of a variant of algorithms, found in this namespace
/// as well, so that the one below does not hide them.
using cora::validate_options;

/// Refuses the values of the options of an algorithm of one's own, as validate_options does for
/// a struct: the checks of its fields, then its validate_across().
template <class Signature>
void validate_options(const Custom<Signature> &algorithm) {
    algorithm.validate();
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
