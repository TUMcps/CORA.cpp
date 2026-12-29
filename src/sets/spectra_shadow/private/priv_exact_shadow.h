// priv_exact_shadow - verdicts on spectrahedral shadows that exact arithmetic proves
//
// See also: priv_exact_shadow.cpp

// Authors:       Claude Opus 5.6
// Written:       28-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv_program.h"

#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

/// Proposals for the variables of a point: beta itself and, with semidefinite blocks left, moved a
/// little into the inequality.
std::vector<std::vector<double>> priv_shadow_hints(const SpectraShadow &S, const ShadowRows &rows,
                                                   const std::vector<double> &beta);

/// How far from the set a point counts as in it: tol, at least the accuracy of the solver at p.
double priv_shadow_reach(const std::vector<double> &p, double tol);

/// Whether one of the variables `hints` proves a point of S at most `reach` from p.
bool priv_shadow_contains(const SpectraShadow &S, const ShadowRows &rows,
                          const std::vector<std::vector<double>> &hints,
                          const std::vector<double> &p, double reach);

/// Variables about the middle of the shadow; none without a point.
std::optional<std::vector<double>> priv_shadow_middle(const SpectraShadow &S,
                                                      const ShadowRows &rows);

/// Whether the variables `hint` prove an interior point of S, a set thicker than tol > 0.
bool priv_shadow_interior(const SpectraShadow &S, const ShadowRows &rows,
                          const std::vector<double> &hint, double tol);

/// Whether a shadow is proved to be p up to tol, with the variables of a point.
bool priv_shadow_point(const SpectraShadow &S, const ShadowRows &rows,
                       const std::vector<double> &hint, const std::vector<double> &p, double tol);

/// The center and the generators, row by row, of a zonotope that is proved to hold the
/// shadow; none without a proof that its variables are bounded.
std::optional<std::pair<std::vector<double>, std::vector<double>>>
priv_shadow_zonotope(const SpectraShadow &S, const ShadowRows &rows);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
