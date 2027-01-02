// poly_zonotope_support_function - the upper bounds of a polynomial zonotope by name
//
// support_function of a PolyZonotope and the ellipsoid of a PolyZonotope and of a ConPolyZono
// choose among them. A method is given the set, one direction d and the number of splits, and
// returns an upper bound of d'x.
//
// Syntax:
//           table = methods::poly_zonotope_support_function();
//
// Outputs:
//           table - the methods of the operation, the default first
//
// See also: cora/global/methods.h

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/poly_zonotope/methods.h"

#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Bound = Methods<double(const PolyZonotope &, const Tensor &, int)>;

/// The method `name` of the library.
Bound::BuiltIn aux_bound(const std::string &name, const std::string &description) {
    return {name, description, [name](const PolyZonotope &S, const Tensor &d, int splits) {
                return priv_support_bound(S, d, name, splits);
            }};
}

/// Raises if the own method `name` returned no upper bound of d'x at the factors 0.
void aux_check_bound(const std::string &name, const double &bound, const PolyZonotope &S,
                     const Tensor &d, const int & /*splits*/) {
    // the point of the set at the factors 0, along the direction
    const PolyZonotope line = priv_vectors(S).linear_map(d.reshape({1, S.dim()}));
    const std::vector<double> G = line.generators().data();
    double value = line.center().data()[0];
    for (std::size_t j = 0; j < line.exponents().size(); ++j) {
        const std::vector<int> &e = line.exponents()[j];
        value += std::all_of(e.begin(), e.end(), [](int x) { return x == 0; }) ? G[j] : 0.0;
    }
    // without independent generators it is a point of the set; a NaN fails the comparison
    const double tol = default_tol(S.center().dtype());
    priv_require_result(bound >= value - tol * (1.0 + std::abs(value)), name,
                        "a bound below the value at a point of the set, or NaN");
}

/// The table with the methods of the library, shared by the operations that bound a polynomial set.
Bound &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    auto &table = *new Bound(
        {typeid(PolyZonotope), "PolyZonotope", "support_function"},
        {"an upper bound of a polynomial zonotope along a direction",
         "  @cora.register(PolyZonotope.support_function, \"box\")\n"
         "  def box(S, d): return float(S.zonotope().support_function(d))",
         "  cora::sets::methods::poly_zonotope_support_function().add(\"name\", f);"},
        {aux_bound("interval", "the interval enclosure; the fastest and the loosest"),
         aux_bound("split", "halving `splits` times; tight, slower"),
         aux_bound("bnb", "Taylor model with branch and bound; tight"),
         aux_bound("bnbAdv", "Taylor model with re-expansion; tight"),
         aux_bound("bernstein", "Taylor model in the Bernstein basis; tight for low degrees")},
        aux_check_bound);
    return table.share({typeid(PolyZonotope), "PolyZonotope", "ellipsoid"}, "method", "bernstein")
        .share({typeid(ConPolyZono), "ConPolyZono", "ellipsoid"}, "method", "split");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Bound &poly_zonotope_support_function() {
    // 1. made with the methods of the library on the first call
    static Bound &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
