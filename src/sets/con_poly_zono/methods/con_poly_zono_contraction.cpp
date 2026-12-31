// con_poly_zono_contraction - the contractions of the factors of a ConPolyZono by name
//
// rescale, con_zonotope, polytope, zonotope and is_empty_by_contraction choose among them. A method
// is given the constraints -b + A a^EC = 0 and a part D of the domain [-1, 1]^p of the factors, and
// returns the part of D that may still hold a solution, or none. That no solution is lost is not
// checked for an own one.
//
// Syntax:
//           table = methods::con_poly_zono_contraction();
//
// Outputs:
//           table - the methods of the operation, the default first
//
// See also: cora/global/methods.h

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/rescale.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_poly_zono/methods.h"

#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "sets/con_poly_zono/private/priv.h"

#include <optional>
#include <string>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Contraction = Methods<std::optional<Interval>(const Tensor &, const Tensor &,
                                                    const Exponents &, const Interval &)>;

/// The contractor `name` of the library.
Contraction::BuiltIn aux_contractor(const std::string &name, const std::string &description) {
    return {name, description,
            [name](const Tensor &A, const Tensor &b, const Exponents &EC, const Interval &D) {
                return priv_contract_poly(A, b, EC, D.dim(), name, D);
            }};
}

/// Raises if the own contractor `name` returned no part of the domain that it was given.
void aux_check_part(const std::string &name, const std::optional<Interval> &part,
                    const Tensor & /*A*/, const Tensor & /*b*/, const Exponents & /*EC*/,
                    const Interval &D) {
    if (!part) {
        return;
    }
    priv_require_result(part->inf().shape() == D.inf().shape(), name,
                        "an interval of another dimension than the domain");
    // a NaN fails the comparisons
    const bool inside = D.dim() == 0 || (part->inf().greater_equal(D.inf()).min().item() != 0 &&
                                         part->sup().less_equal(D.sup()).min().item() != 0);
    priv_require_result(inside, name,
                        "an interval that is not inside the domain that it was given");
}

/// The table with the methods of the library, shared by the operations that contract the factors.
Contraction &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    auto &table = *new Contraction(
        {typeid(ConPolyZono), "ConPolyZono", "rescale"},
        {"a contraction of the factors of a constrained polynomial zonotope by its constraints",
         "  @cora.register(ConPolyZono.rescale, \"keep\")\n"
         "  def keep(A, b, EC, D): return D",
         "  cora::sets::methods::con_poly_zono_contraction().add(\"name\", f);"},
        {aux_contractor("forwardBackward", "solves each constraint for each factor; fast"),
         aux_contractor("linearize", "linearizes the constraints and contracts the linear system"),
         aux_contractor("polynomial", "solves for one factor at a time, by the roots of its "
                                      "polynomial"),
         aux_contractor("interval", "halves each factor and drops the parts without a solution"),
         aux_contractor("all", "forwardBackward, linearize and polynomial one after the other; "
                               "the tightest of them, the slowest")},
        aux_check_part);
    return table
        .share({typeid(ConPolyZono), "ConPolyZono", "con_zonotope"}, "contraction", "linearize")
        .share({typeid(ConPolyZono), "ConPolyZono", "polytope"}, "contraction", "linearize")
        .share({typeid(ConPolyZono), "ConPolyZono", "is_empty_by_contraction"}, "method",
               "linearize")
        .share({typeid(ConPolyZono), "ConPolyZono", "zonotope"}, "method", "linearize");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Contraction &con_poly_zono_contraction() {
    // 1. made with the methods of the library on the first call
    static Contraction &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
