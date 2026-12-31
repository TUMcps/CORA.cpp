// zono_bundle_contains - the methods of ZonoBundle::contains by name
//
// A method is given the bundle, what is asked about (points (..., n), a zonotope, an interval or a
// bundle) and the tolerance; it returns one flag per point, or one for a set.
//
// Syntax:
//           table = methods::zono_bundle_contains();
//
// Outputs:
//           table - the methods of the operation, the default first
//
// See also: cora/global/methods.h

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@zonoBundle/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zono_bundle/methods.h"

#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/mask.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "sets/cont_set/private/priv_check_flags.h"
#include "sets/zono_bundle/private/priv.h"

#include <string>
#include <variant>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Contains = Methods<Mask(const ZonoBundle &, const BundleOperand &, double)>;


/// The test of the library that decides with the polytope of the bundle, or for points with each
/// member, or else with the intersection of the members.
Contains::BuiltIn aux_test(const std::string &name, const std::string &description, bool polytope,
                           bool members) {
    return {name, description,
            [polytope, members](const ZonoBundle &Z, const BundleOperand &S, double tol) {
                return priv_contains_by(Z, S, polytope, members, tol);
            }};
}

/// Raises if the own method `name` returned no answer that fits the call.
void aux_check(const std::string &name, const Mask &flags, const ZonoBundle &Z,
               const BundleOperand &S, const double &tol) {
    const Interval box = Z.interval();
    const Tensor lower = box.is_empty() ? Tensor() : box.inf();
    const Tensor upper = box.is_empty() ? Tensor() : box.sup();
    if (const Tensor *const *p = std::get_if<const Tensor *>(&S)) {
        priv_check_flags(name, flags, **p, lower, upper, tol);
    } else if (const Zonotope *const *other = std::get_if<const Zonotope *>(&S)) {
        priv_check_flags(name, flags, (*other)->interval(), lower, upper, tol);
    } else if (const Interval *const *I = std::get_if<const Interval *>(&S)) {
        priv_check_flags(name, flags, **I, lower, upper, tol);
    } else {
        const Interval inner = std::get<const ZonoBundle *>(S)->interval();
        priv_check_flags(name, flags, inner, lower, upper, tol);
    }
}

/// The table with the methods of the library, the default first.
Contains &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Contains(
        {typeid(ZonoBundle), "ZonoBundle", "contains"},
        {"a containment test: whether the set holds points or another set",
         "  @cora.register(ZonoBundle.contains, \"quick\")\n"
         "  def quick(zB, S): return zB.contains(S, \"approx\")",
         "  cora::sets::methods::zono_bundle_contains().add(\"name\", f);"},
        {aux_test("exact", "linear programs over the intersection; every member for a set", false,
                  false),
         aux_test("exact:zonotope",
                  "points against every member; faster than one program over "
                  "all of them",
                  false, true),
         aux_test("exact:polytope", "the halfspaces of the bundle; for low dimensions", true,
                  false),
         aux_test("approx", "for points only, as exact", false, false)},
        aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Contains &zono_bundle_contains() {
    // 1. made with the methods of the library on the first call
    static Contains &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
