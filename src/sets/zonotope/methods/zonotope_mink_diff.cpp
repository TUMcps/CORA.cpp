// zonotope_mink_diff - the methods of Zonotope::mink_diff by name
//
// A method is given the minuend and the subtrahend. An own one is not proved, inner or outer.
//
// Syntax:
//           table = methods::zonotope_mink_diff();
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

// CORA authors: Matthias Althoff, Niklas Kochdumper, Tobias Ladner
// CORA: contSet/@zonotope/minkDiff.m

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
void aux_check(const std::string &name, const Zonotope &R, const Zonotope &Z, const Zonotope &) {
    priv_check_set(name, R, Z.dim());
}

/// The table with the methods of the library, the default first.
Table &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Table(
        {typeid(Zonotope), "Zonotope", "mink_diff"},
        {"the Minkowski difference of zonotopes",
         "  @cora.register(Zonotope.mink_diff, \"own\")\n"
         "  def own(Z, S): return Z.mink_diff(S, \"inner\")",
         "  cora::sets::methods::zonotope_mink_diff().add(\"name\", f);"},
        {{"inner", "a linear program: the result plus S lies in Z; proved",
          [](const Zonotope &Z, const Zonotope &S) { return priv_difference_by(Z, S, "inner"); }},
         {"exact", "the same linear program; in 2 dimensions or for aligned generators exact",
          [](const Zonotope &Z, const Zonotope &S) { return priv_difference_by(Z, S, "exact"); }},
         {"outer", "a zonotope that contains the difference",
          [](const Zonotope &Z, const Zonotope &S) { return priv_difference_by(Z, S, "outer"); }},
         {"outer:coarse", "a coarser outer enclosure; faster",
          [](const Zonotope &Z, const Zonotope &S) {
              return priv_difference_by(Z, S, "outer:coarse");
          }},
         {"inner:conZonotope", "inside the exact difference as a constrained zonotope",
          [](const Zonotope &Z, const Zonotope &S) {
              return priv_difference_by(Z, S, "inner:conZonotope");
          }}},
        aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Table &zonotope_mink_diff() {
    // 1. made with the methods of the library on the first call
    static Table &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
