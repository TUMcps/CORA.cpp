// priv_check_data - no verdict and no bound from data that is not finite
//
// See also: priv_check_data.h

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA takes the data as they are

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/cont_set/private/priv_check_data.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether S is no polytope in halfspace form, or its matrices are finite.
bool aux_finite_matrices(const ContSet &S) {
    if (S.class_id() != ClassId::polytope) {
        return true;
    }
    const Polytope &P = static_cast<const Polytope &>(S);
    return !P.is_h_rep() || (priv_all_finite(P.A()) && priv_all_finite(P.Ae()));
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_check_data(const ContSet &S) {
    // 1. NaN, and infinite centers and generators
    priv_check_finite(S);
    // 2. the matrices of a polytope
    if (aux_finite_matrices(S)) {
        return;
    }
    // 3. else nothing can be said of it
    CORA_FAIL(Error::reach_set_explosion, "the matrices of the polytope must be finite");
}

void priv_check_points(const Tensor &points) {
    // 1. numbers are fine; the infinite ones are ends of rays
    if (points.numel() == 0 || points.detach().isnan().max().item() == 0.0) {
        return;
    }
    // 2. else nothing can be said of them
    CORA_FAIL(Error::reach_set_explosion, "the values must not be NaN");
}

void priv_check_direction(const Tensor &d) {
    // 1. a finite direction is fine
    if (priv_all_finite(d)) {
        return;
    }
    // 2. else nothing can be said of it
    CORA_FAIL(Error::reach_set_explosion, "the direction must be finite");
}

double priv_finite_tol(Tol tol, DType dtype, const ContSet &S) {
    // 1. finite data
    priv_check_data(S);
    // 2. the tolerance
    return resolve_tol(tol, dtype);
}

double priv_finite_tol(Tol tol, DType dtype, const ContSet &S1, const ContSet &S2) {
    // 1. finite data
    priv_check_data(S1);
    priv_check_data(S2);
    // 2. the tolerance
    return resolve_tol(tol, dtype);
}

double priv_finite_tol(Tol tol, DType dtype, const ContSet &S, const Tensor &points) {
    // 1. finite data
    priv_check_data(S);
    priv_check_points(points);
    // 2. the tolerance
    return resolve_tol(tol, dtype);
}

double priv_finite_tol(Tol tol, DType dtype, const Tensor &points) {
    // 1. no NaN point
    priv_check_points(points);
    // 2. the tolerance
    return resolve_tol(tol, dtype);
}

bool priv_infeasible_offset(const std::vector<double> &b, const std::vector<double> &be) {
    // 1. no point has a'x <= -Inf, none a'x = +-Inf
    return std::any_of(b.begin(), b.end(), [](double x) { return std::isinf(x) && x < 0; }) ||
           std::any_of(be.begin(), be.end(), [](double x) { return std::isinf(x); });
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
