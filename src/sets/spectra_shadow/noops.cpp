// noops - the operations of a spectrahedral shadow that need a semidefinite program
//
// The points of the set, its bounds and all tests are semidefinite programs over the variables of
// its matrix inequality. There is no solver for them, so that each operation raises
// Error::not_supported with its name, instead of an answer that is not one.
//
// Syntax:
//           noops(S);
//           c = S.center();
//           rho = S.support_function(d);
//           sv = S.support_vector(d);
//           I = S.interval();
//           p = S.rand_point(num_samples, rng);
//           V = S.vertices();
//           inside = S.contains(p);
//           answer = S.representsa(type);
//           answer = S.is_bounded();
//           answer = S.is_full_dim();
//
// Inputs:
//           S - a spectrahedral shadow
//           d - a direction (n)
//           num_samples - the number of points
//           rng - the random number generator
//           p - points
//           type - the kind of set, such as "emptySet"
//
// Outputs:
//           error - Error::not_supported, always
//
// See also: spectra_shadow

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA hands these to YALMIP with MOSEK or SeDuMi

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv.h"

#include <cstdint>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

Tensor SpectraShadow::center_impl() const { priv_refuse("center"); }

Tensor SpectraShadow::support_function_impl(const Tensor &) const {
    // 1. refused
    priv_refuse("support_function");
}

SupportVector SpectraShadow::support_vector_impl(const Tensor &) const {
    // 1. refused
    priv_refuse("support_vector");
}

Interval SpectraShadow::interval_impl() const { priv_refuse("interval"); }

Tensor SpectraShadow::rand_point_impl(int64_t, Rng &) const { priv_refuse("rand_point"); }

Tensor SpectraShadow::vertices_impl() const { priv_refuse("vertices"); }

Mask SpectraShadow::contains_points_impl(const Tensor &, const std::string &, Tol) const {
    // 1. refused
    priv_refuse("contains");
}

bool SpectraShadow::representsa_impl(const std::string &type, Tol) const {
    // 1. refused
    priv_refuse("representsa(\"" + type + "\")");
}

bool SpectraShadow::is_bounded_impl() const { priv_refuse("is_bounded"); }

bool SpectraShadow::is_full_dim_impl(Tol) const { priv_refuse("is_full_dim"); }

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
