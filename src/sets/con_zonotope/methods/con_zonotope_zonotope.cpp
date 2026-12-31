// con_zonotope_zonotope - the methods of ConZonotope::zonotope by name
//
// A method is given the set, which has constraints and points, and returns a zonotope around it.
//
// Syntax:
//           table = methods::con_zonotope_zonotope();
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
// CORA: contSet/@conZonotope/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_zonotope/methods.h"

#include "cora/global/methods.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_check_set.h"

#include <string>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Table = Methods<Zonotope(const ConZonotope &)>;

/// Raises if the own method `name` returned no result that fits the call.
void aux_check(const std::string &name, const Zonotope &R, const ConZonotope &cz) {
    priv_check_set(name, R, cz.dim());
}

/// The table with the methods of the library, the default first.
Table &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Table({typeid(ConZonotope), "ConZonotope", "zonotope"},
                      {"a zonotope around a constrained zonotope",
                       "  @cora.register(ConZonotope.zonotope, \"own\")\n"
                       "  def own(cz): return cz.zonotope()",
                       "  cora::sets::methods::con_zonotope_zonotope().add(\"name\", f);"},
                      {{"nullSpace", "the range of the free factors; tight",
                        [](const ConZonotope &cz) { return priv_zonotope_by(cz, true); }},
                       {"reduce", "Girard's reduction of the lifted set; fast and loose",
                        [](const ConZonotope &cz) { return priv_zonotope_by(cz, false); }}},
                      aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Table &con_zonotope_zonotope() {
    // 1. made with the methods of the library on the first call
    static Table &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
