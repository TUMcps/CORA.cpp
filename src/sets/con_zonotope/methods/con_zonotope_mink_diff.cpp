// con_zonotope_mink_diff - the methods of ConZonotope::mink_diff by name
//
// A method is given the minuend and the subtrahend as a zonotope. That an own result lies inside
// the difference is not checked.
//
// Syntax:
//           table = methods::con_zonotope_mink_diff();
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

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@conZonotope/minkDiff.m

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

using Table = Methods<ConZonotope(const ConZonotope &, const Zonotope &)>;

/// Raises if the own method `name` returned no result that fits the call.
void aux_check(const std::string &name, const ConZonotope &R, const ConZonotope &cz,
               const Zonotope &) {
    priv_check_set(name, R, cz.dim());
}

/// The table with the methods of the library, the default first.
Table &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Table(
        {typeid(ConZonotope), "ConZonotope", "mink_diff"},
        {"the Minkowski difference of a constrained zonotope and a zonotope",
         "  @cora.register(ConZonotope.mink_diff, \"own\")\n"
         "  def own(cz, S): return cz.mink_diff(S, \"inner:vertices\")",
         "  cora::sets::methods::con_zonotope_mink_diff().add(\"name\", f);"},
        {{"exact", "the intersection of the translates by the corners; up to 12 generators",
          [](const ConZonotope &cz, const Zonotope &S) {
              return priv_difference_by(cz, S, "exact");
          }},
         {"inner:vertices", "an inner approximation by the generators of S; fast",
          [](const ConZonotope &cz, const Zonotope &S) {
              return priv_difference_by(cz, S, "inner:vertices");
          }},
         {"inner:Vinod", "an inner approximation by scaling the factors; fast",
          [](const ConZonotope &cz, const Zonotope &S) {
              return priv_difference_by(cz, S, "inner:Vinod");
          }}},
        aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Table &con_zonotope_mink_diff() {
    // 1. made with the methods of the library on the first call
    static Table &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
