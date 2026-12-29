// priv_check_data - no verdict and no bound from data that is not finite
//
// priv_check_finite refuses a set that no test can answer on. The predicates, support functions and
// enclosures of the sets need a little more: a NaN point, a direction that is not finite and an
// infinite entry of the matrices of a polytope are refused as well, all with
// Error::reach_set_explosion. NaN and infinity compared read as "no" and "yes", and read bit for
// bit (ExactRational) as other numbers, so an answer would look proved.
//
// Syntax:
//           priv_check_data(S);
//           priv_check_points(points);
//           priv_check_direction(d);
//           double tol = priv_finite_tol(tol_arg, dtype, S);
//           bool empty = priv_infeasible_offset(b, be);
//
// Inputs:
//           S - a set of any class
//           points - points or function values: NaN is refused
//           d - a direction of a support function: NaN and infinity are refused
//           b - the offsets of the inequalities A x <= b
//           be - the offsets of the equalities Ae x = be
//
// Outputs:
//           empty - whether an offset alone leaves no point (b = -Inf, be = +-Inf)
//
// See also: priv_check_finite, linprog

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA takes the data as they are

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"

#include <initializer_list>
#include <vector>

namespace cora::sets {

/// Raises Error::wrong_value unless the tensors of the two sets share backend, device and dtype;
/// a set without tensors fits every other.
void priv_check_places(const ContSet &S1, const ContSet &S2);

/// priv_check_finite, and Error::reach_set_explosion for an infinite matrix of a polytope.
void priv_check_data(const ContSet &S);

/// Raises Error::reach_set_explosion if an entry is NaN.
void priv_check_points(const Tensor &points);

/// Raises Error::reach_set_explosion if an entry is not finite.
void priv_check_direction(const Tensor &d);

/// priv_check_data of S, then resolve_tol(tol, dtype).
double priv_finite_tol(Tol tol, DType dtype, const ContSet &S);

/// priv_check_data of S1 and S2, then resolve_tol(tol, dtype).
double priv_finite_tol(Tol tol, DType dtype, const ContSet &S1, const ContSet &S2);

/// priv_check_data of S and priv_check_points, then resolve_tol(tol, dtype).
double priv_finite_tol(Tol tol, DType dtype, const ContSet &S, const Tensor &points);

/// priv_check_points, then resolve_tol(tol, dtype).
double priv_finite_tol(Tol tol, DType dtype, const Tensor &points);

/// Unless the programs are checked: raises Error::reach_set_explosion for data whose largest finite
/// entry is beyond 2^60 or below 2^-60, where conversions and hulls lose points of a set.
void priv_check_range(std::initializer_list<Tensor> data);

/// Whether an offset alone leaves no point: an entry -Inf of b or an infinite entry of be.
bool priv_infeasible_offset(const std::vector<double> &b, const std::vector<double> &be);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
