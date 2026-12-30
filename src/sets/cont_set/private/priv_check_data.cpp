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
#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/tensor/derived.h"
#include "sets/cont_set/private/priv_check_finite.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Parts of a set ----------------------------------------------------------------------------------

/// Whether S is no polytope in halfspace form, or its matrices are finite.
bool aux_finite_matrices(const ContSet &S) {
    if (S.class_id() != ClassId::polytope) {
        return true;
    }
    const Polytope &P = static_cast<const Polytope &>(S);
    return !P.is_h_rep() || (priv_all_finite(P.A()) && priv_all_finite(P.Ae()));
}


// The range of the data ---------------------------------------------------------------------------

/// The largest finite magnitude of the entries, 0 for none.
double aux_largest(std::initializer_list<Tensor> data) {
    double largest = 0;
    for (const Tensor &x : data) {
        for (const double v : x.defined() ? x.detach().data() : std::vector<double>{}) {
            largest = std::isfinite(v) ? std::max(largest, std::abs(v)) : largest;
        }
    }
    return largest;
}


// The place of a set ------------------------------------------------------------------------------

/// A tensor of the set, which says where its numbers lie; nothing for a set without one.
std::optional<Tensor> aux_tensor(const ContSet &S) {
    // by class: the center, a bound or a matrix
    switch (S.class_id()) {
    case ClassId::zonotope:
        return static_cast<const Zonotope &>(S).center();
    case ClassId::zono_bundle: {
        const auto &parts = static_cast<const ZonoBundle &>(S).zonotopes();
        return parts.empty() ? std::nullopt : std::optional<Tensor>(parts.front().center());
    }
    case ClassId::poly_zonotope:
        return static_cast<const PolyZonotope &>(S).center();
    case ClassId::con_zonotope:
        return static_cast<const ConZonotope &>(S).c();
    case ClassId::con_poly_zono:
        return static_cast<const ConPolyZono &>(S).c();
    case ClassId::spectra_shadow:
        return static_cast<const SpectraShadow &>(S).c();
    case ClassId::capsule:
        return static_cast<const Capsule &>(S).c();
    case ClassId::ellipsoid:
        return static_cast<const Ellipsoid &>(S).q();
    // an interval by a bound, a polytope by a matrix, a polygon by its first piece
    case ClassId::interval:
        return static_cast<const Interval &>(S).inf();
    case ClassId::polytope: {
        const auto &P = static_cast<const Polytope &>(S);
        return P.is_h_rep() ? P.A() : P.V();
    }
    case ClassId::polygon: {
        const auto &pieces = static_cast<const Polygon &>(S).pieces();
        return pieces.empty() ? std::nullopt : aux_tensor(pieces.front());
    }
    default:
        return std::nullopt;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

void priv_check_places(const ContSet &S1, const ContSet &S2) {
    // 1. a tensor of each set
    const std::optional<Tensor> a = aux_tensor(S1), b = aux_tensor(S2);
    // 2. the two on one backend, device and dtype
    if (a && b) {
        cora::detail::check_pair(*a, *b);
    }
}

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

void priv_check_range(std::initializer_list<Tensor> data) {
    // 1. checked programs refuse what they cannot prove
    if (linprog_checked()) {
        return;
    }
    // 2. the largest finite entry of the data
    const double largest = aux_largest(data);
    // 3. within the range
    if (largest > 0x1p60 || (largest > 0 && largest < 0x1p-60)) {
        CORA_FAIL(Error::reach_set_explosion,
                  std::string("the data is beyond 2^60 or below 2^-60, where this operation "
                              "loses points of the set; scale the problem"));
    }
}

bool priv_infeasible_offset(const std::vector<double> &b, const std::vector<double> &be) {
    // 1. no point has a'x <= -Inf, none a'x = +-Inf
    return std::any_of(b.begin(), b.end(), [](double x) { return std::isinf(x) && x < 0; }) ||
           std::any_of(be.begin(), be.end(), [](double x) { return std::isinf(x); });
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
