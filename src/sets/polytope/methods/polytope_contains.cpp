// polytope_contains - the methods of Polytope::contains by name
//
// A method is given the polytope, what is asked about (points (..., n) or a set) and the tolerance;
// it returns one flag per point, or one for a set.
//
// Syntax:
//           table = methods::polytope_contains();
//
// Outputs:
//           table - the methods of the operation, the default first
//
// See also: cora/global/methods.h

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Viktor Kotsev, Adrian Kulmburg, Mark Wetzlinger, Tobias Ladner
// CORA: contSet/@polytope/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/polytope/methods.h"

#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/mask.h"
#include "cora/sets/polytope/polytope.h"
#include "sets/cont_set/private/priv_check_flags.h"
#include "sets/polytope/private/priv.h"

#include <string>
#include <variant>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Contains = Methods<Mask(const Polytope &, const PolytopeOperand &, double)>;


/// The test of the library; venum and polymax choose the form that decides for a set.
Contains::BuiltIn aux_test(const std::string &name, const std::string &description) {
    return {name, description, [name](const Polytope &P, const PolytopeOperand &S, double tol) {
                return priv_contains_by(P, S, name, tol);
            }};
}

/// Raises if the own method `name` returned no answer that fits the call; the box of a polytope
/// needs programs, so only the number of flags is checked.
void aux_check(const std::string &name, const Mask &flags, const Polytope & /*P*/,
               const PolytopeOperand &S, const double &tol) {
    if (const Tensor *const *p = std::get_if<const Tensor *>(&S)) {
        priv_check_flags(name, flags, **p, Tensor(), Tensor(), tol);
    } else {
        priv_require_result(flags.tensor().ndim() == 0, name, "more than one flag for one set");
    }
}

/// The table with the methods of the library, the default first.
Contains &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Contains(
        {typeid(Polytope), "Polytope", "contains"},
        {"a containment test: whether the set holds points or another set",
         "  @cora.register(Polytope.contains, \"quick\")\n"
         "  def quick(P, S): return P.contains(S, \"approx\")",
         "  cora::sets::methods::polytope_contains().add(\"name\", f);"},
        {aux_test("exact", "by the rows where there are halfspaces, else by the form of the set"),
         aux_test("exact:venum", "every vertex of the inner set; for few generators"),
         aux_test("exact:polymax", "the facets of a zonotope; for low dimensions"),
         aux_test("approx", "a sufficient condition for a zonotope or an interval")},
        aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Contains &polytope_contains() {
    // 1. made with the methods of the library on the first call
    static Contains &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
