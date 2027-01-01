// priv_restructure - the restructurings of a polynomial zonotope by a reduction method
//
// One function per family of methods of PolyZonotope::restructure(method, order, gen_order); each
// returns a set that contains the given one. `name` is a method of Zonotope::reduce, n the
// dimension, p the number of factors. A removed factor or generator is enclosed by a zonotope
// that the method reduces to order 1; the generators of that zonotope get factors of their own,
// above those of the set, and the kept factors keep their identifiers.
//
// Syntax:
//           T = priv_restructure_zono(S, name, order);
//           T = priv_restructure_reduce(S, name, order, gen_order);
//           T = priv_restructure_reduce_full(S, name, order);
//           T = priv_restructure_reduce_part(S, name, order);
//           T = priv_restructure_reduce_di(S, name, order, gen_order);
//
// See also: restructure

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/restructure.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <string>

namespace cora::sets {

/// The reduced zonotope enclosure, every generator on a new factor.
PolyZonotope priv_restructure_zono(const PolyZonotope &S, const std::string &name, double order);

/// The generators that cost the least go: factors until at most order * n of them are left
/// (with the new ones), and generators until at most gen_order * n.
PolyZonotope priv_restructure_reduce(const PolyZonotope &S, const std::string &name, double order,
                                     double gen_order);

/// Of the factors and the independent generators the order * n of largest volume stay as factors,
/// the others become independent generators.
PolyZonotope priv_restructure_reduce_full(const PolyZonotope &S, const std::string &name,
                                          double order);

/// The independent generators become factors as far as the order allows.
PolyZonotope priv_restructure_reduce_part(const PolyZonotope &S, const std::string &name,
                                          double order);

/// The independent generators become factors, then factors and generators go until there are at
/// most order * n factors and gen_order * n generators.
PolyZonotope priv_restructure_reduce_di(const PolyZonotope &S, const std::string &name,
                                        double order, double gen_order);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
