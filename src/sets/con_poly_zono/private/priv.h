// priv - the private functions of con_poly_zono
//
// Not for callers of the class: the block layouts of the ConPolyZono operations, shared by the
// operation files. Exponents are one column per generator, as in PolyZonotope.
//
// Syntax:
//           ConPolyZono S = priv_set(c, G, GI, E, cons);
//           std::optional<Interval> dom = priv_contract_poly(A, b, EC, p, method);
//           std::vector<Tensor> V = priv_constrained_plane_pieces(set);
//           ConPolyZono C = priv_compact_all(S, tol);
//           RandomFactors r = priv_rand_factors(S, N, extreme, rng);
//           bool res = priv_factors_proved(S, r);
//
// See also: con_poly_zono.h

// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   10-December-2026
// Reviewed:      ---

// CORA.cpp only: the block layouts of CORALean's ConPolyZono (genBlockDiag, the identifiers 1..p)

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_level_set/poly_level_set.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

/// The identity exponents of h generators on h factors.
Exponents priv_identity_exponents(int64_t h);

/// The set of the parts, stored as given, with the new identifiers of cons's factors.
ConPolyZono priv_set(const Tensor &c, const Tensor &G, const Tensor &GI, Exponents E,
                     PolyLevelSet cons);

/// The zonotope of an interval: the center (inf + sup) / 2 and one
/// generator per side, of the radius max(sup - c, c - inf) (none dropped).
Zonotope priv_box_zonotope(const Interval &I);

/// Random points, n values each, and the factors of each, the dependent ones first.
struct RandomFactors {
    std::vector<double> points;
    std::vector<std::vector<double>> factors;
};

/// At most N random points of the set, of the type "extreme" or "standard", from up to 10 N starts.
RandomFactors priv_rand_factors(const ConPolyZono &S, int64_t N, bool extreme, Rng &rng);

/// Whether the factors lie in the unit box, on every constraint and give the points, up to
/// kPointsProved (a constraint in the size of its row), in exact arithmetic.
bool priv_factors_proved(const ConPolyZono &S, const RandomFactors &r);

/// The factor domain dom (none: [-1, 1]^p) contracted by the rows -b + A x^EC = 0 in one pass, by
/// the method
/// ("forwardBackward", "linearize", "interval", "polynomial" or "all"); none if it is empty.
std::optional<Interval> priv_contract_poly(const Tensor &A, const Tensor &b, const Exponents &EC,
                                           int64_t p, const std::string &method,
                                           const std::optional<Interval> &dom = std::nullopt);

/// The zonotope of the set on the factor domain that the constraints leave by the method ("none":
/// the whole domain); none if nothing is left (priv_contracted_zonotope.cpp).
std::optional<Zonotope> priv_contracted_zonotope(const ConPolyZono &S, const std::string &method);

/// An interval enclosure of the range of d'x over the set for one direction d (n) by the method
/// ("conZonotope", "interval" or "split", in `splits` halvings); empty if the set is proved empty.
Interval priv_direction_range(const ConPolyZono &S, const Tensor &d, const std::string &method,
                              int splits);

/// "quadProg" of priv_direction_range: the range of the line (priv_range_quadprog.cpp).
Interval priv_range_quadprog(const ConPolyZono &line);

/// Raises Error::wrong_value unless the method of the interval or of the support function is
/// known.
void priv_check_range_method(const std::string &method, bool known);

/// Raises Error::wrong_value unless method is "all", "extend" or "linearize" and contraction
/// is a contractor of rescale or "none".
void priv_check_enclosure_methods(const std::string &method, const std::string &contraction);

/// The set with the independent generators of norm below tol dropped, equal exponents merged, zero
/// generators dropped, constants moved to the center and to b, and unread factors removed.
ConPolyZono priv_compact_all(const ConPolyZono &S, double tol);

/// x with every -0 made +0 (x + 0): the oracle's wire has no -0, so a zero computed as -0 is
/// compared as +0.
Tensor priv_plus_zero(const Tensor &x);

/// The vertices (p, 2) of the zonotopes of the pieces of a planar set after four halvings, the
/// pieces that cannot hold dropped: their union keeps its shape
/// (priv_constrained_plane_pieces.cpp).
std::vector<Tensor> priv_constrained_plane_pieces(const ConPolyZono &set);

/// Sets whose union holds the set, with the factors fixed that a constraint row determines by
/// itself (priv_analytical_elimination.cpp); none for a set shown to be empty.
std::vector<ConPolyZono> priv_analytical_elimination(const ConPolyZono &set);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
