// con_poly_zono_support_function - the methods of ConPolyZono::support_function by name
//
// A method is given the set, one direction d and the number of splits, and returns the range of
// d'x.
//
// Syntax:
//           table = methods::con_poly_zono_support_function();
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
// CORA: contSet/@conPolyZono/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_poly_zono/methods.h"

#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "sets/con_poly_zono/private/priv.h"

#include <string>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Range = Methods<Interval(const ConPolyZono &, const Tensor &, int)>;

/// The method `name` of the library.
Range::BuiltIn aux_range(const std::string &name, const std::string &description) {
    return {name, description, [name](const ConPolyZono &S, const Tensor &d, int splits) {
                return priv_direction_range(S, d, name, splits);
            }};
}

/// Raises if the own method `name` returned no range.
void aux_check_range(const std::string &name, const Interval &range, const ConPolyZono & /*S*/,
                     const Tensor & /*d*/, const int & /*splits*/) {
    priv_require_result(range.is_empty() ||
                            (range.dim() == 1 && range.inf().isnan().max().item() == 0 &&
                             range.sup().isnan().max().item() == 0),
                        name, "an interval that is no range: not of dimension 1, or with NaN");
}

/// The table with the methods of the library.
Range &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Range(
        {typeid(ConPolyZono), "ConPolyZono", "support_function"},
        {"a range of a constrained polynomial zonotope along a direction",
         "  @cora.register(ConPolyZono.support_function, \"box\")\n"
         "  def box(S, d): return S.interval().linear_map(d[None])",
         "  cora::sets::methods::con_poly_zono_support_function().add(\"name\", f);"},
        {aux_range("conZonotope", "the constrained zonotope on the contracted domain; a linear "
                                  "program, tighter than interval"),
         aux_range("interval", "the box of the zonotope on the contracted domain; fast and loose"),
         aux_range("split", "the set halved `splits` times; the tightest for many splits, slow"),
         aux_range("quadProg", "a convex quadratic program, the constraints by multipliers")},
        aux_check_range);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Range &con_poly_zono_support_function() {
    // 1. made with the methods of the library on the first call
    static Range &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
