// con_poly_zono_interval - the methods of ConPolyZono::interval by name
//
// A method is given the set and returns an interval that contains it.
//
// Syntax:
//           table = methods::con_poly_zono_interval();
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
// CORA: contSet/@conPolyZono/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_poly_zono/methods.h"

#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_poly_zono/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The product of the ranges of the coordinates by the method of a direction; empty if one is.
Interval aux_coordinate_box(const ConPolyZono &S, const std::string &method) {
    const Tensor I = S.c().eye_like(S.dim());
    Interval box = priv_direction_range(S, I.slice(0, 0, 1), method, 8);
    for (int64_t i = 1; i < S.dim() && !box.is_empty(); ++i) {
        const Interval side = priv_direction_range(S, I.slice(0, i, i + 1), method, 8);
        box = side.is_empty() ? side : box.cart_prod(side);
    }
    return box.is_empty() ? Interval::empty(S.dim()) : box;
}


// The table ---------------------------------------------------------------------------------------

using Box = Methods<Interval(const ConPolyZono &)>;

/// The interval of the zonotope on the contracted domain, or of the constrained zonotope.
Interval aux_contracted_box(const ConPolyZono &S, bool zonotope) {
    // the zonotope on the domain that the constraints leave; none: the set is empty
    const std::optional<Zonotope> Z = priv_contracted_zonotope(S, "linearize");
    if (!Z) {
        return Interval::empty(S.dim());
    }
    return zonotope ? Z->interval() : S.con_zonotope().interval();
}

/// Raises if the own method `name` returned no interval of the set's dimension.
void aux_check_box(const std::string &name, const Interval &box, const ConPolyZono &S) {
    priv_require_result(box.dim() == S.dim() &&
                            (box.is_empty() || (box.inf().isnan().max().item() == 0 &&
                                                box.sup().isnan().max().item() == 0)),
                        name, "an interval of another dimension than the set, or with NaN");
}

/// The table with the methods of the library.
Box &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Box(
        {typeid(ConPolyZono), "ConPolyZono", "interval"},
        {"an interval enclosure of a constrained polynomial zonotope",
         "  @cora.register(ConPolyZono.interval, \"loose\")\n"
         "  def loose(S): return S.zonotope(\"drop\").interval()",
         "  cora::sets::methods::con_poly_zono_interval().add(\"name\", f);"},
        {{"conZonotope", "the box of the constrained zonotope; linear programs",
          [](const ConPolyZono &S) { return aux_contracted_box(S, false); }},
         {"interval", "the box of the zonotope on the contracted domain; fast and loose",
          [](const ConPolyZono &S) { return aux_contracted_box(S, true); }},
         {"split", "each coordinate by halving 8 times; the tightest, slow",
          [](const ConPolyZono &S) { return aux_coordinate_box(S, "split"); }},
         {"quadProg", "each coordinate by a convex quadratic program",
          [](const ConPolyZono &S) { return aux_coordinate_box(S, "quadProg"); }}},
        aux_check_box);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Box &con_poly_zono_interval() {
    // 1. made with the methods of the library on the first call
    static Box &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
