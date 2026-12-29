// priv_exact_shape - verdicts on ellipsoids that exact arithmetic proves
//
// See also: priv_exact_shape.cpp

// Authors:       Claude Opus 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "global/exact_rational.h"

#include <optional>
#include <vector>

namespace cora::sets {

/// A set for priv_exact_contains: a zonotope (a point without generators), or with a shape matrix
/// S an ellipsoid.
struct ExactBody {
    std::vector<ExactRational> c;
    std::vector<std::vector<ExactRational>> G;
    std::optional<Tensor> S;
};

/// The doubles read exactly.
std::vector<ExactRational> priv_exact_vector(const std::vector<double> &v);

/// The product a' b.
ExactRational priv_exact_dot(const std::vector<ExactRational> &a,
                             const std::vector<ExactRational> &b);

/// The value v' M v.
ExactRational priv_exact_form(const std::vector<std::vector<ExactRational>> &M,
                              const std::vector<ExactRational> &v);

/// The shape matrix of an ellipsoid and, if it is positive definite, its inverse.
struct ExactShape {
    std::vector<std::vector<ExactRational>> S;
    std::vector<std::vector<ExactRational>> inverse;
};

/// The shape S (n, n) made symmetric and grown by the tolerance, with its inverse.
ExactShape priv_exact_shape(const Tensor &S, double tol);

/// The zonotope of the center c (n) and the generators G (m, n), one per row.
ExactBody priv_exact_body(const Tensor &c, const Tensor &G);

/// The box between two finite corners.
ExactBody priv_exact_box(const Tensor &lower, const Tensor &upper);

/// An ellipsoid.
ExactBody priv_exact_body(const Ellipsoid &S);

/// Whether E is proved to hold B, at a tolerance of rounding size.
bool priv_exact_contains(const Ellipsoid &E, const ExactBody &B, double tol);

/// The same for a zonotope by weights of its offset and its generators.
bool priv_exact_contains(const Ellipsoid &E, const ExactBody &B, const std::vector<double> &weights,
                         double tol);

/// Whether E1 and E2 meet, false only if they are proved more than tol apart.
bool priv_exact_meets(const Ellipsoid &E1, const Ellipsoid &E2, double tol);

/// Whether the direction l is proved bad for the difference of E1 and E2.
bool priv_exact_bad_dir(const Ellipsoid &E1, const Ellipsoid &E2, const std::vector<double> &l,
                        double tol);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
