// plus - the Minkowski sum of an ellipsoid with a vector or an ellipsoid
//
// A vector shifts the center. Two ellipsoids give the enclosure of Halder (2018), (1 + 1/b) Q1 + (1
// + b) Q2 for the fixed point b of the eigenvalues of Q1^-1 Q2; points and dimension 1 are exact.
// With directions L the sum is enclosed by the ellipsoids that touch it in these directions
// (lplus): their intersection ("outer") or the ellipsoid of the first direction ("inner"). The
// methods that need a semidefinite program are Error::not_supported. Two degenerate ellipsoids
// are not supported either. A sum with the empty set is empty.
//
// Syntax:
//           Eres = E.plus(v);
//           Eres = E.plus(S);
//           Eres = E.plus(S, method);
//           Eres = E.plus(S, method, L);
//
// Inputs:
//           E - ellipsoid of dimension n
//           v - vector (..., n)
//           S - ellipsoid of dimension n, single
//           L - directions (k, n), one per row; optional, default none
//           method - how two ellipsoids are enclosed (optional):
//             "outer:halder" (default)   the enclosure of Halder
//             "outer", "inner"           with L: the intersection of the ellipsoids of the
//                                        directions, resp. the one of the first; without L:
//                                        Error::not_supported (a semidefinite program)
//
// Outputs:
//           Eres - an ellipsoid that contains the sum
//
// Guarantee: outer
//
// Gradients:
//           the sum with a vector is differentiable; the weight of Halder is a host number
//
// See also: mink_diff, Zonotope::plus
//
// References:
//    [1] A. A. Kurzhanskiy, P. Varaiya. "Ellipsoidal toolbox (ET)", CDC 2006, pp. 1498-1503.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   17-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann, Mark Wetzlinger
// CORA: contSet/@ellipsoid/plus.m
// CORA: contSet/@ellipsoid/private/priv_plusEllipsoid.m
// CORA: contSet/@ellipsoid/private/priv_plusEllipsoidOA_halder.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/set.h"
#include "global/format.h"
#include "sets/ellipsoid/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::plus are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tensor &v) {
    if (!(v.defined() && is_vector(v, self.dim()))) {
        CORA_FAIL(Error::dimension_mismatch, "the vector must be (..., " +
                                                 std::to_string(self.dim()) + "), got the shape " +
                                                 (v.defined() ? shape_text(v.shape()) : "()"));
    }
}

/// Raises if the method of plus is unknown, or the ellipsoids differ in dimension.
void aux_check_inputs(const Ellipsoid &self, const Ellipsoid &S, const std::string &method) {
    if (!(method == "outer" || method == "outer:halder" || method == "inner")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'outer', 'outer:halder' or 'inner', got '" + method + "'");
    }
    if (!(S.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the ellipsoids differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(S.dim()));
    }
}

/// Raises if the inputs of Ellipsoid::plus are wrong: a batch of ellipsoids.
void aux_check_inputs(const Ellipsoid &self, const Ellipsoid &S, const std::string &method,
                      bool single) {
    aux_check_inputs(self, S, method);
    if (!(single)) {
        CORA_FAIL(Error::not_supported, std::string("it supports single ellipsoids, not a batch"));
    }
}

/// The weight beta of Halder's enclosure: the fixed point of the eigenvalues l of Q1^-1 Q2. It
/// needs the method 'outer:halder' and full-dimensional ellipsoids; an algorithm that cannot go on
/// fails, checks or not.
double aux_halder_weight(const Ellipsoid &self, const Ellipsoid &S, const std::string &method,
                         double tol) {
    if (!(method == "outer:halder")) {
        CORA_FAIL(Error::not_supported,
                  "the method '" + method + "' needs an SDP solver; use 'outer:halder'");
    }
    if (!(priv_is_full_dim_tolerance(self, self.tol()) && priv_is_full_dim_tolerance(S, S.tol()))) {
        CORA_FAIL(Error::not_supported,
                  std::string("the enclosure of two degenerate ellipsoids is not supported"));
    }
    // the eigenvalues l of Q1^-1 Q2, from the simultaneous diagonalization
    const std::vector<double> l = priv_simdiag(self.Q(), S.Q(), tol).second.diagonal().data();
    // the fixed point of the weight
    double beta = 0.5, next = beta;
    for (int step = 0;; ++step) {
        double numerator = 0.0, denominator = 0.0;
        for (const double li : l) {
            numerator += 1.0 / (1.0 + beta * li);
            denominator += li / (1.0 + beta * li);
        }
        next = std::sqrt(numerator / denominator);
        if (within_tol(beta, next, tol)) {
            break;
        }
        if (step >= numerics::kFixedPointSteps) {
            CORA_FAIL(Error::not_supported,
                      std::string("the fixed point of Halder did not converge"));
        }
        beta = next;
    }
    if (!(next > 0.0 && !within_tol(next, 0.0, tol))) {
        CORA_FAIL(Error::special_error, std::string("the weight of Halder is almost zero"));
    }
    return next;
}

/// The enclosure of the sum of two ellipsoids by Halder's weight.
Ellipsoid aux_enclosure(const Ellipsoid &self, const Ellipsoid &S, const std::string &method) {
    const double tol = std::min(self.tol(), S.tol());
    const double beta = aux_halder_weight(self, S, method, tol);
    return {self.q() + S.q(), self.Q() * (1.0 + 1.0 / beta) + S.Q() * (1.0 + beta), tol};
}

/// The sum of two proper ellipsoids by the directions L: the intersection of the outer ellipsoids
/// of the directions, or the inner one of the first.
Ellipsoid aux_by_directions(const Ellipsoid &self, const Ellipsoid &S, const std::string &method,
                            const Tensor &L) {
    const std::vector<Ellipsoid> list = Ellipsoid::lplus({self, S}, L, method);
    Ellipsoid out = list.front();
    for (std::size_t i = 1; method == "outer" && i < list.size() && !priv_is_empty(out); ++i) {
        out = out.intersect(list[i], "outer");
    }
    return out;
}

/// The sum with a point: the other ellipsoid shifted by it (E if S is the point).
Ellipsoid aux_shift(const Ellipsoid &E, const Ellipsoid &S) {
    const Ellipsoid &shape = priv_is_point(S) ? E : S;
    return {E.q() + S.q(), shape.Q(), shape.tol()};
}

} // namespace


// ===========================================  MAIN  =========================================== //


// The sum -----------------------------------------------------------------------------------------

Ellipsoid Ellipsoid::plus(const Tensor &v) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, v);
    }

    // 1. the sum with an empty set is empty
    if (priv_is_empty(*this)) {
        return *this;
    }
    // 2. shifted
    return {q_ + v, Q_, tol_};
}

Ellipsoid Ellipsoid::plus(const Ellipsoid &S, const std::string &method, const Tensor &L) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S, method, Q_.ndim() == 2 && S.Q().ndim() == 2);
    }

    // 1. the sum with an empty set is empty
    if (priv_is_empty(*this) || priv_is_empty(S)) {
        return Ellipsoid::empty(dim());
    }
    // 2. a point adds exactly: a shift
    if (priv_is_point(S) || priv_is_point(*this)) {
        return aux_shift(*this, S);
    }
    // 3. in one dimension the sum of the intervals is the sum of the radii
    if (dim() == 1) {
        return {q_ + S.q_, (Q_.sqrt() + S.Q_.sqrt()).square(), std::min(tol_, S.tol_)};
    }
    // 4. with directions: the ellipsoids that touch the sum there
    if (L.defined() && L.shape()[0] > 0) {
        return aux_by_directions(*this, S, method, L);
    }
    // 5. otherwise the enclosure of the sum
    return aux_enclosure(*this, S, method);
}

Set Ellipsoid::translate_impl(const Tensor &v) const { return plus(v); }


} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
