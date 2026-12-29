// priv_image - a proof that a box lies in the image of a polynomial map, and containment by it
//
// Syntax:
//           bool proven = priv_image_contains(f, lower, upper);
//           auto [first, second] = priv_halves(pZ);
//
// Inputs:
//           f - the map x -> c + sum_i G_i x^E_i from p factors to n values
//           lower - the lower corner of the box (n)
//           upper - its upper corner (n)
//           pZ - a polynomial zonotope
//
// Outputs:
//           proven - true only if every point of the box is a value of f on [-1, 1]^p
//           first - one half of pZ
//           second - the other; together they cover pZ
//
// See also: cora/sets/poly_zonotope/poly_zonotope.h
//
// References: none (the Krawczyk operator, see priv_image.cpp)

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/contains_.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/mask.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

/// The polynomial map x -> c + sum_i G_i x^E_i with n values and p factors.
struct PolyMap {
    int64_t n = 0, p = 0;
    std::vector<double> c;              ///< the offset (n)
    std::vector<std::vector<double>> G; ///< one coefficient vector (n) per monomial
    Exponents E;                        ///< one exponent vector (p) per monomial
};

/// A candidate for a point x of [-1, 1]^p with f(x) = y: x itself, n factors with independent
/// slopes and an approximate inverse of these slopes.
struct ImageHint {
    std::vector<double> x;    ///< the factors (p)
    std::vector<int64_t> ind; ///< the factors that are free (n), none if there are not as many
    std::vector<double> C;    ///< the approximate inverse (n, n), row by row
};

/// The candidates of the search for x with f(x) = y: zero first, then one per start that converged.
std::vector<ImageHint> priv_image_hints(const PolyMap &f, const std::vector<double> &y);

/// Whether exact arithmetic proves, from the candidate, an x of [-1, 1]^p with f(x) = y.
bool priv_image_proved(const PolyMap &f, const std::vector<double> &y, const ImageHint &hint);

/// Whether every point of the box [lower, upper] is proven to be a value of f on [-1, 1]^p; the
/// search for a preimage starts at `start` (p) first, if given.
bool priv_image_contains(const PolyMap &f, const std::vector<double> &lower,
                         const std::vector<double> &upper, const std::vector<double> &start = {});

/// A box that holds f over the box [lower, upper] of factors: the natural interval extension met
/// with the mean value form.
std::pair<std::vector<double>, std::vector<double>>
priv_image_bounds(const PolyMap &f, const std::vector<double> &lower,
                  const std::vector<double> &upper);

/// The map of a polynomial zonotope: c + sum_i G_i alpha^E_i + sum_k GI_k beta_k over (alpha,
/// beta).
PolyMap priv_poly_map(const PolyZonotope &S);

/// The rows -b + A alpha^EC appended to the values of the map, whose zeros are the set.
void priv_add_constraints(PolyMap &f, const Tensor &A, const Tensor &b, const Exponents &EC);

/// Whether each point of p (..., N, n) is proven to lie in the set of the map f, whose rows after
/// the first n are constraints with target zero.
Mask priv_contains_points(const PolyMap &f, int64_t n, const Tensor &p, const std::string &method,
                          Tol tol);

/// Whether the set of the map f (n values, then constraints) holds S, and whether that is certain;
/// method "approx" only (the exact cases are the caller's).
std::pair<bool, bool> priv_contains_set(const PolyMap &f, int64_t n, const ContSet &S, Tol tol);

/// The halves of a polynomial zonotope: along the longest dependent generator, else the longest
/// independent one.
std::pair<PolyZonotope, PolyZonotope> priv_halves(const PolyZonotope &S);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
