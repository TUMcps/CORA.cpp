// name_of - the name of the algorithm that a variant holds
//
// The name of the algorithm (its Python spelling) of the alternative that a variant of algorithms
// holds.
//
// See also: algorithms.h
//
// References: none (a helper of the algorithms, not a method)

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA.cpp only: the name of an algorithm

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <type_traits>
#include <variant>

namespace cora::dynamics::alg {
/// The name of the algorithm a variant holds.
template <class Variant>
const char *name_of(const Variant &alg) {
    return std::visit([](const auto &a) { return std::decay_t<decltype(a)>::name; }, alg);
}

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
