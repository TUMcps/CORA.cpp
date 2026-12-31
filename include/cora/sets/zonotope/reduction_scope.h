// reduction_scope - the reduction of every zonotope in a block, by another method or an own one
//
// Reach algorithms keep their sets small by Zonotope::reduce(order), Girard's method. In the scope
// it is the given one instead, for every algorithm and system, which can make the sets tighter or
// the run faster. The proofs of the library are for Girard's method: a run that another one served
// is not proven, and ReachSet::trusted names an own reduction, on which the sets rest. A run that
// it did not serve says so in a warning. The result of an
// own one is checked for its dimension and its number of generators, not that it holds the
// zonotope. While it runs, the scope is off, so that it may call Z.reduce(order) itself.
//
// A method that is called by its name, and the reductions with another rule than an order
// (reduce_adaptive), stay as they are; so do polynomial zonotopes, and threads that a computation
// starts.
//
// Syntax:
//           ReductionScope scope(name);
//           ReductionScope scope(name, f);
//           name = current_reduction();
//
// Inputs:
//           name - a method of Zonotope::reduce that takes an order, the library's or an own one
//           f - an own reduction f(Z, order) that is not registered, `name` in the errors
//
// See also: Zonotope::reduce, cora/sets/zonotope/methods.h, ReachSet

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA fixes the reduction of a run by its option reductionTechnique.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/zonotope.h"

#include <functional>
#include <string>
#include <utility>

namespace cora::sets {

/// The reduction of this thread until the scope ends (see the description of the file).
class ReductionScope {
  public:
    /// A reduction by its name; an unknown one, or one without an order, raises Error::wrong_value.
    /// "girard" is the default, as without a scope, also within another one.
    explicit ReductionScope(const std::string &name);

    /// An own reduction that is not registered; `name` stands for it in the errors and results.
    ReductionScope(std::string name, const std::function<Zonotope(const Zonotope &, int)> &f);

    /// Restores the reduction that was in force before.
    ~ReductionScope();

    /// A scope cannot be copied.
    ReductionScope(const ReductionScope &) = delete;

    /// A scope cannot be assigned.
    ReductionScope &operator=(const ReductionScope &) = delete;

    /// The name of the reduction.
    const std::string &name() const { return name_; }

    /// Whether it is no reduction of the library.
    bool own() const { return own_; }

    /// The reduction of Z to the order, with the scope off while it runs.
    Zonotope run(const Zonotope &Z, int order) const;

    /// Whether the reduction ran since the last call of this function.
    bool take_used() const { return std::exchange(used_, false); }

  private:
    std::string name_;
    std::function<Zonotope(const Zonotope &, int)> run_;
    bool own_;
    const ReductionScope *previous_;
    mutable bool used_ = false;
};

/// The scope in force on this thread; null for Girard's method.
const ReductionScope *current_reduction_scope();

/// What the reduction in force means for the result of a run that ends.
struct ReductionTrust {
    /// Whether a proof of the run still holds: no other reduction served it.
    bool keeps_proof = true;
    /// The own reduction that served the run; "" for none, and for one of the library.
    std::string trusted;
};

/// What the scope of this thread did for the run of the algorithm that ends here; warns if it
/// served no set of it.
ReductionTrust end_of_run();

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
