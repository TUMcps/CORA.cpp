// con_zonotope_contains - the methods of ConZonotope::contains by name
//
// A method is given the set, what is asked about (points (..., n), a zonotope or an interval) and
// the tolerance; it returns one flag per point, or one for a set.
//
// Syntax:
//           table = methods::con_zonotope_contains();
//
// Outputs:
//           table - the methods of the operation, the default first
//
// See also: cora/global/methods.h
//
// References: none (a table of names; the papers are with the methods it calls)

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Matthias Althoff, Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@conZonotope/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_zonotope/methods.h"

#include "cora/global/methods.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_check_flags.h"

#include <string>
#include <variant>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Contains = Methods<Mask(const ConZonotope &, const ConZonotopeOperand &, double)>;


/// The exact test of the library: the factors of the points, or of the corners of a set.
Mask aux_exact(const ConZonotope &cz, const ConZonotopeOperand &S, double tol) {
    return priv_contains_by(cz, S, tol);
}

/// A sufficient linear program for a set; points as "exact".
Mask aux_approx(const ConZonotope &cz, const ConZonotopeOperand &S, double tol) {
    return priv_contains_approx(cz, S, tol);
}

/// The test against the halfspaces of the set.
Mask aux_polymax(const ConZonotope &cz, const ConZonotopeOperand &S, double tol) {
    return priv_contains_polymax(cz, S, tol);
}

/// "approx" for a set; points have no "approx:st".
Mask aux_approx_st(const ConZonotope &cz, const ConZonotopeOperand &S, double tol) {
    return priv_contains_approx(cz, S, tol);
}

/// The search for a counterexample among the samples of the name.
template <int Kind>
Mask aux_sampling(const ConZonotope &cz, const ConZonotopeOperand &S, double tol) {
    return priv_contains_sampled(cz, S, Kind == 0 ? "sampling:primal" : "sampling:dual", tol);
}

/// Raises if the own method `name` returned no answer that fits the call.
void aux_check(const std::string &name, const Mask &flags, const ConZonotope &cz,
               const ConZonotopeOperand &S, const double &tol) {
    // the box of the set without its constraints
    const Interval box = Zonotope(cz.c(), cz.generators()).interval();
    if (const ConZonotope *const *other = std::get_if<const ConZonotope *>(&S)) {
        priv_check_flags(name, flags, (*other)->interval(), box.inf(), box.sup(), tol);
    } else if (const Tensor *const *p = std::get_if<const Tensor *>(&S)) {
        priv_check_operand_flags(name, flags, *p, box, tol);
    } else if (const Zonotope *const *Z = std::get_if<const Zonotope *>(&S)) {
        priv_check_operand_flags(name, flags, *Z, box, tol);
    } else {
        priv_check_operand_flags(name, flags, std::get<const Interval *>(S), box, tol);
    }
}

/// The table with the methods of the library, the default first.
Contains &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Contains(
        {typeid(ConZonotope), "ConZonotope", "contains"},
        {"a containment test: whether the set holds points or another set",
         "  @cora.register(ConZonotope.contains, \"same\")\n"
         "  def same(cz, S): return cz.contains(S, \"exact\")",
         "  cora::sets::methods::con_zonotope_contains().add(\"name\", f);"},
        {{"exact", "linear programs; a set by its corners, up to 12 generators", aux_exact},
         {"exact:venum", "the same as exact", aux_exact},
         {"approx", "a sufficient linear program for a set, polynomial; may say no wrongly",
          aux_approx},
         {"approx:st", "the same for a zonotope or a constrained zonotope", aux_approx_st},
         {"exact:polymax", "the support of the inner set along the facets of the set", aux_polymax},
         {"sampling", "boundary points of a constrained zonotope: only a no is certain",
          aux_sampling<0>},
         {"sampling:primal", "the same as sampling", aux_sampling<0>},
         {"sampling:dual", "supports along facet normals: only a no is certain", aux_sampling<1>}},
        aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Contains &con_zonotope_contains() {
    // 1. made with the methods of the library on the first call
    static Contains &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
