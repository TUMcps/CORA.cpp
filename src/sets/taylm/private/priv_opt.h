// priv_opt - the bounding methods of Taylm::interval other than the monomial bounds
//
// The bounding methods of a Taylor model other than the monomial bounds, which Taylm::interval
// chooses by name.
//
// See also: priv_opt_bnb.cpp, priv_opt_bnb_adv.cpp, priv_opt_lin_quad.cpp, priv_opt_bernstein.cpp,
//           priv_halve_box.cpp, priv_split_degree.cpp

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/taylm/taylm.h"
#include "global/scalar_interval.h"

#include <array>
#include <vector>

namespace cora::sets {

/// A box of the variables of a model: one interval per variable.
using TaylmBox = std::vector<cora::detail::ScalarInterval>;

/// The bounds by branch and bound on the polynomial part, plus the remainder ("bnb").
std::array<double, 2> priv_opt_bnb(const Taylm &T, double eps);

/// The bounds by branch and bound on the re-expanded models of the boxes ("bnbAdv").
std::array<double, 2> priv_opt_bnb_adv(const Taylm &T, double eps);

/// The bounds by linear and quadratic dominance on the re-expanded models ("linQuad").
std::array<double, 2> priv_opt_lin_quad(const Taylm &T, double eps);

/// The bounds of the Bernstein coefficients of the polynomial part, plus the remainder
/// ("bernstein").
std::array<double, 2> priv_opt_bernstein(const Taylm &T);

/// The box halved across its widest variable: the lower and the upper half.
std::array<TaylmBox, 2> priv_halve_box(const TaylmBox &box);

/// The terms of T of degree at most d (no remainder), and the other terms with the remainder.
std::array<Taylm, 2> priv_split_degree(const Taylm &T, int d);

/// T re-expanded on the box (Taylm::reexpand), the box given by its intervals.
Taylm priv_reexpand_box(const Taylm &T, const TaylmBox &box);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
