// zonotope_intersect - the methods of Zonotope::intersect by name
//
// A method is given both zonotopes and returns one around their intersection. That an own one
// contains it is not checked.
//
// Syntax:
//           table = methods::zonotope_intersect();
//
// Outputs:
//           table - the methods of the operation, the default first
//
// See also: cora/global/methods.h

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Amr Alanwar
// CORA: contSet/@zonotope/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/methods.h"

#include "cora/global/methods.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_set.h"
#include "sets/zonotope/private/priv.h"

#include <string>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Table = Methods<Zonotope(const Zonotope &, const Zonotope &)>;

/// Raises if the own method `name` returned no result that fits the call.
void aux_check(const std::string &name, const Zonotope &R, const Zonotope &Z1, const Zonotope &) {
    priv_check_set(name, R, Z1.dim());
}

/// The table with the methods of the library, the default first.
Table &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Table({typeid(Zonotope), "Zonotope", "intersect"},
                      {"an enclosure of the intersection of zonotopes",
                       "  @cora.register(Zonotope.intersect, \"own\")\n"
                       "  def own(Z1, Z2): return Z1",
                       "  cora::sets::methods::zonotope_intersect().add(\"name\", f);"},
                      {{"conZonotope", "through a constrained zonotope; tight",
                        [](const Zonotope &Z1, const Zonotope &Z2) {
                            return priv_intersect_by(Z1, Z2, "conZonotope");
                        }},
                       {"averaging", "the weighted average of the zonotopes; fast",
                        [](const Zonotope &Z1, const Zonotope &Z2) {
                            return priv_intersect_by(Z1, Z2, "averaging");
                        }}},
                      aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Table &zonotope_intersect() {
    // 1. made with the methods of the library on the first call
    static Table &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
