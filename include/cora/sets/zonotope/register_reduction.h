// register_reduction - an own order reduction of a zonotope, chosen by its name
//
// Zonotope::reduce(method, order) finds the method in one registry: the ones of the library, and
// every function registered here. What an own reduction returns is checked for its dimension and
// its number of generators, not that it contains the zonotope: a result made with it is only as
// right as the function. The algorithms of reach keep their built-in reduction, which is part of
// their proof.
//
// Syntax:
//           register_reduction(name, f);
//           register_reduction(name, f, doc);
//           register_reduction(name, f, doc, replace);
//           Zred = Z.reduce(name, order);
//
// Inputs:
//           name - the name of the method: letters, digits, '_', '-' and '.'
//           f - f(Z, order) returns a zonotope that contains Z with at most order * n generators
//           doc - its description for help and choices; optional
//           replace - whether an own method of this name is replaced; optional, default: false
//
// See also: Zonotope::reduce, global/registry.h, cora::help("register")

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA chooses its reductions by fixed strings.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/registry.h"
#include "cora/sets/zonotope/zonotope.h"

#include <functional>
#include <optional>
#include <string>

namespace cora::sets {

/// An order reduction: a zonotope that contains the given one, with at most `order` generators per
/// dimension.
using Reduction = std::function<Zonotope(const Zonotope &Z, int order)>;

/// Registers an own order reduction for Zonotope::reduce(name, order). The result is checked for
/// its dimension and its number of generators, not that it contains the zonotope.
void register_reduction(const std::string &name, const Reduction &f, const MethodDoc &doc = {},
                        bool replace = false);

namespace detail {

/// The arguments of Zonotope::reduce after the method.
struct ReductionArguments {
    /// The generators per dimension; for "adaptive" a share of the box.
    double order = 1;
    /// The length of the first filter.
    std::optional<int> filter_length1;
    /// The length of the second filter.
    std::optional<int> filter_length2;
    /// The method of clustering.
    int option = 1;
};

/// What the registry holds of a reduction.
struct ReductionEntry {
    /// The reduction.
    std::function<Zonotope(const Zonotope &, const ReductionArguments &)> run;
    /// Whether the order may be a fraction.
    bool fraction = false;
};

/// The reductions by name, the ones of the library first.
Registry<ReductionEntry> &reduction_registry();

/// What the reductions belong to: Zonotope.reduce.
Owner reduction_owner();

} // namespace detail
} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
