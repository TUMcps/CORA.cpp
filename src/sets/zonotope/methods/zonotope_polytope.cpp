// zonotope_polytope - the methods of Zonotope::polytope by name
//
// A method is given the zonotope and returns a polytope around it. That an own one holds it is not
// checked.
//
// Syntax:
//           table = methods::zonotope_polytope();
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

// CORA authors: Niklas Kochdumper, Matthias Althoff
// CORA: contSet/@zonotope/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/methods.h"

#include "cora/global/methods.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_set.h"
#include "sets/zonotope/private/priv.h"

#include <string>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Table = Methods<Polytope(const Zonotope &)>;

/// Raises if the own method `name` returned no result that fits the call.
void aux_check(const std::string &name, const Polytope &R, const Zonotope &Z) {
    priv_check_set(name, R, Z.dim());
}

/// The table with the methods of the library, the default first.
Table &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Table({typeid(Zonotope), "Zonotope", "polytope"},
                      {"a polytope of a zonotope",
                       "  @cora.register(Zonotope.polytope, \"own\")\n"
                       "  def own(Z): return Z.interval().polytope()",
                       "  cora::sets::methods::zonotope_polytope().add(\"name\", f);"},
                      {{"exact", "the facets of the zonotope; exact, many for many generators",
                        [](const Zonotope &Z) { return priv_polytope_by(Z, "exact"); }},
                       {"outer:tight", "the intersection of two boxes; fast and loose",
                        [](const Zonotope &Z) { return priv_polytope_by(Z, "outer:tight"); }},
                       {"outer:volume", "the box of less volume; the fewest halfspaces",
                        [](const Zonotope &Z) { return priv_polytope_by(Z, "outer:volume"); }}},
                      aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Table &zonotope_polytope() {
    // 1. made with the methods of the library on the first call
    static Table &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
