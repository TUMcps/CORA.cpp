// current_reduction_scope - the reduction in force on this thread, and the scope that sets it
//
// See the header for what the scope covers and what a result in it means.
//
// Syntax:
//           ReductionScope scope(name);
//           ReductionScope scope(name, f);
//           scope = current_reduction_scope();
//           trust = end_of_run();
//
// Inputs:
//           name - a method of Zonotope::reduce that takes an order, the library's or an own one
//           f - an own reduction f(Z, order) that is not registered
//
// Outputs:
//           scope - the scope in force on this thread, null for none
//           trust - what the reduction means for the result of a run
//
// See also: Zonotope::reduce, cora/sets/zonotope/methods.h

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA fixes the reduction of a run by its option reductionTechnique.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/reduction_scope.h"

#include "cora/global/error.h"
#include "cora/sets/zonotope/methods.h"
#include "cora/sets/zonotope/zonotope.h"

#include <functional>
#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The scope in force on this thread, null for Girard's method.
thread_local const ReductionScope *aux_scope = nullptr;

/// Turns the scope off until it ends, also if the reduction raises.
class Pause {
  public:
    Pause() : paused_(aux_scope) { aux_scope = nullptr; }
    ~Pause() { aux_scope = paused_; }
    Pause(const Pause &) = delete;
    Pause &operator=(const Pause &) = delete;

  private:
    const ReductionScope *paused_;
};

/// The method of the name as a reduction to an order; raises for an unknown one, and for one that
/// takes a share instead.
std::function<Zonotope(const Zonotope &, int)> aux_by_name(const std::string &name) {
    methods::zonotope_reduce().require(name);
    if (methods::reduce_takes_fraction(name)) {
        CORA_FAIL(Error::wrong_value,
                  "the reduction '" + name + "' reduces to no order, as the algorithms need it");
    }
    return [name](const Zonotope &Z, int order) { return Z.reduce(name, order); };
}

/// An own reduction with the check of its result.
std::function<Zonotope(const Zonotope &, int)>
aux_own(const std::string &name, const std::function<Zonotope(const Zonotope &, int)> &f) {
    if (!f) {
        CORA_FAIL(Error::wrong_value, "the reduction '" + name + "' is an empty function");
    }
    return [name, f](const Zonotope &Z, int order) {
        const auto run = [&f](const Zonotope &S, int k, const methods::ReductionArguments & /*o*/) {
            return f(S, k);
        };
        return methods::zonotope_reduce().call_own(name, run, Z, order, {double(order), {}, {}, 1});
    };
}

} // namespace


// ===========================================  MAIN  =========================================== //

ReductionScope::ReductionScope(const std::string &name)
    : name_(name), run_(aux_by_name(name)), own_(!methods::zonotope_reduce().has_built_in(name)),
      previous_(aux_scope) {
    // 1. in force until the scope ends; Girard's method is the one without a scope, with its proofs
    aux_scope = name_ == "girard" ? nullptr : this;
}

ReductionScope::ReductionScope(std::string name,
                               const std::function<Zonotope(const Zonotope &, int)> &f)
    : name_(std::move(name)), run_(aux_own(name_, f)), own_(true), previous_(aux_scope) {
    // 1. in force until the scope ends
    aux_scope = this;
}

ReductionScope::~ReductionScope() { aux_scope = previous_; }

Zonotope ReductionScope::run(const Zonotope &Z, int order) const {
    // 1. one zonotope at a time, as the methods by name
    if (Z.center().ndim() != 1) {
        CORA_FAIL(Error::not_supported,
                  "the reduction '" + name_ + "' takes a single zonotope, not a batch");
    }
    // 2. the scope off, so that the reduction may reduce by Girard's method itself
    const Pause pause;
    // 3. the reduction, noted for the result of the run
    used_ = true;
    return run_(Z, order);
}

const ReductionScope *current_reduction_scope() { return aux_scope; }

ReductionTrust end_of_run() {
    // 1. no scope: nothing to say
    if (aux_scope == nullptr) {
        return {};
    }
    // 2. a reduction that no set was given to
    if (!aux_scope->take_used()) {
        warn(Warning::ignored_input,
             "the reduction '" + aux_scope->name() +
                 "' was not used: every set stayed below the order, or the algorithm has a "
                 "reduction of its own that cannot be replaced");
        return {};
    }
    // 3. the proof is gone; an own reduction is named
    return {false, aux_scope->own() ? aux_scope->name() : ""};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
