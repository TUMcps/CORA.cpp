// priv_dual_shadow - matrices that prove a bound of a spectrahedral shadow, or that it is empty
//
// See also: priv_dual_shadow.cpp

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the declarations of priv_dual_shadow.cpp.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "global/exact_rational.h"

#include <cstddef>
#include <optional>
#include <vector>

namespace cora::sets {

/// A symmetric matrix over the rationals, row by row.
using ShadowDual = std::vector<std::vector<ExactRational>>;

/// Y of priv_dual_shadow.cpp for the direction d of S (n), none if there is no proof.
std::optional<ShadowDual> priv_support_dual(const SpectraShadow &S, const std::vector<double> &d);

/// The same for sign times the variable l of S.
std::optional<ShadowDual> priv_variable_dual(const SpectraShadow &S, std::size_t l, double sign);

/// Y that proves the inequality A (m + 1, k, k) to have no solution, none if there is no proof.
std::optional<ShadowDual> priv_empty_dual(const Tensor &A);

/// The bound of d'x over S that Y proves, rounded up once.
double priv_support_bound(const SpectraShadow &S, const std::vector<double> &d,
                          const ShadowDual &Y);

/// The bound of sign times a variable of S that Y proves, rounded up once.
double priv_variable_bound(const SpectraShadow &S, const ShadowDual &Y);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
