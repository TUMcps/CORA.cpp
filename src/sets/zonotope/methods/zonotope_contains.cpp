// zonotope_contains - the methods of Zonotope::contains by name
//
// A method is given the zonotope Z, what is asked about (points (..., n), a zonotope or an
// interval) and the tolerance; it returns one flag per point, or one for a set.
//
// Syntax:
//           table = methods::zonotope_contains();
//
// Outputs:
//           table - the methods of the operation, the default first
//
// See also: cora/global/methods.h
//
// References: none (a table of names; the papers are with the methods it calls)

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@zonotope/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/methods.h"

#include "cora/global/methods.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "sets/cont_set/private/priv_check_flags.h"
#include "sets/zonotope/private/priv.h"

#include <string>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Contains = Methods<Mask(const Zonotope &, const ContainsOperand &, double)>;


/// The test of the library that goes the route `route`.
Contains::BuiltIn aux_test(const std::string &name, const std::string &description,
                           ContainsRoute route) {
    return {name, description, [route](const Zonotope &Z, const ContainsOperand &S, double tol) {
                return priv_contains_by(Z, S, route, tol);
            }};
}

/// Raises if the own method `name` returned no answer that fits the call.
void aux_check(const std::string &name, const Mask &flags, const Zonotope &Z,
               const ContainsOperand &S, const double &tol) {
    // the points of a matrix zonotope are matrices: only their number of flags is known to fit
    if (Z.elem_rank() == 1) {
        priv_check_operand_flags(name, flags, S, Z.interval(), tol);
    }
}

/// The table with the methods of the library, the default first.
Contains &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Contains(
        {typeid(Zonotope), "Zonotope", "contains"},
        {"a containment test: whether the set holds points or another set",
         "  @cora.register(Zonotope.contains, \"quick\")\n"
         "  def quick(Z, S): return Z.contains(S, \"approx\")",
         "  cora::sets::methods::zonotope_contains().add(\"name\", f);"},
        {aux_test("exact", "linear programs, exact where there is a proof; may be slow for sets",
                  ContainsRoute::exact),
         aux_test("exact:venum", "every vertex of the inner set; for few generators",
                  ContainsRoute::venum),
         aux_test("exact:polymax", "the facets of the outer set; for low dimensions",
                  ContainsRoute::polymax),
         aux_test("approx",
                  "a sufficient condition; polynomial, may say no where the answer is "
                  "yes",
                  ContainsRoute::approx),
         aux_test("approx:st", "as approx, the criterion of Sadraddini and Tedrake; for sets",
                  ContainsRoute::approx)},
        aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Contains &zonotope_contains() {
    // 1. made with the methods of the library on the first call
    static Contains &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
