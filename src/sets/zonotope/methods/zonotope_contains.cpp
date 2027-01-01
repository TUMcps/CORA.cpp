// zonotope_contains - the methods of Zonotope::contains by name
//
// A method is given the zonotope Z, what is asked about (points (..., n), a zonotope, an
// interval or an ellipsoid) and the tolerance; it returns one flag per point, or one for a set.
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
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@zonotope/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/methods.h"

#include "cora/global/methods.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "sets/cont_set/private/priv_check_flags.h"
#include "sets/zonotope/private/priv.h"

#include <string>
#include <variant>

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

/// A search of the library for a counterexample, with a fresh Rng(kSeed).
Contains::BuiltIn aux_search(const std::string &name, const std::string &description) {
    return {
        name, description, [name](const Zonotope &Z, const ContainsOperand &S, double tol) {
            Rng rng(kSeed);
            return Mask(Tensor::like(
                Z.center(), {priv_containment_search(Z, S, name, rng, {}, tol) ? 1.0 : 0.0}, {}));
        }};
}

/// What is asked about, without the ellipsoid.
std::variant<const Tensor *, const Zonotope *, const Interval *>
aux_polytopic(const ContainsOperand &S) {
    if (const Tensor *const *p = std::get_if<const Tensor *>(&S)) {
        return *p;
    }
    if (const Zonotope *const *other = std::get_if<const Zonotope *>(&S)) {
        return *other;
    }
    return std::get<const Interval *>(S);
}

/// Raises if the own method `name` returned no answer that fits the call.
void aux_check(const std::string &name, const Mask &flags, const Zonotope &Z,
               const ContainsOperand &S, const double &tol) {
    // the points of a matrix zonotope are matrices: only their number of flags is known to fit
    if (Z.elem_rank() == 1) {
        const Interval box = Z.interval();
        if (const Ellipsoid *const *E = std::get_if<const Ellipsoid *>(&S)) {
            priv_check_flags(name, flags, (*E)->interval(), box.inf(), box.sup(), tol);
        } else {
            priv_check_operand_flags(name, flags, aux_polytopic(S), box, tol);
        }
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
        // the tests, then the searches for a counterexample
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
                  ContainsRoute::approx),
         aux_test("approx:stDual", "the dual program of approx:st, with the same answer",
                  ContainsRoute::approx),
         aux_search("sampling", "random corners or boundary points; only a false is certain"),
         aux_search("sampling:primal", "as sampling"),
         aux_search("sampling:dual", "random facets of the outer set; only a false is certain"),
         aux_search("opt", "a search for the farthest corner; only a false is certain")},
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
