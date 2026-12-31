// ellipsoid_plus - the methods of Ellipsoid::plus by name
//
// A method is given the ellipsoid, the list of the others and the directions, which may be
// undefined. That an own ellipsoid lies around or inside the sum is not checked.
//
// Syntax:
//           table = methods::ellipsoid_plus();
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

// CORA authors: Victor Gassmann, Mark Wetzlinger
// CORA: contSet/@ellipsoid/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/ellipsoid/methods.h"

#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/cont_set/private/priv_check_set.h"
#include "sets/ellipsoid/private/priv.h"

#include <string>
#include <vector>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Table = Methods<Ellipsoid(const Ellipsoid &, const std::vector<Ellipsoid> &, const Tensor &)>;

/// Raises if the own method `name` returned no result that fits the call.
void aux_check(const std::string &name, const Ellipsoid &R, const Ellipsoid &E,
               const std::vector<Ellipsoid> &, const Tensor &) {
    priv_check_set(name, R, E.dim());
}

/// The table with the methods of the library, the default first.
Table &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Table({typeid(Ellipsoid), "Ellipsoid", "plus"},
                      {"an enclosure of the Minkowski sum of ellipsoids",
                       "  @cora.register(Ellipsoid.plus, \"own\")\n"
                       "  def own(E, others): return E.plus(others, \"outer\")",
                       "  cora::sets::methods::ellipsoid_plus().add(\"name\", f);"},
                      {{"outer:halder", "Halder's enclosure, one after the other; fast",
                        [](const Ellipsoid &E, const std::vector<Ellipsoid> &list,
                           const Tensor &L) { return priv_plus_by(E, list, "outer:halder", L); }},
                       {"outer", "the least of the family around the sum; with L the directions",
                        [](const Ellipsoid &E, const std::vector<Ellipsoid> &list,
                           const Tensor &L) { return priv_plus_by(E, list, "outer", L); }},
                       {"inner", "with directions L an ellipsoid inside the sum",
                        [](const Ellipsoid &E, const std::vector<Ellipsoid> &list,
                           const Tensor &L) { return priv_plus_by(E, list, "inner", L); }}},
                      aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Table &ellipsoid_plus() {
    // 1. made with the methods of the library on the first call
    static Table &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
