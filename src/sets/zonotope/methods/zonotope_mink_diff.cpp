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
// Last update:   01-January-2027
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

/// The method of the library of that name, as an entry of the table.
auto aux_difference_entry(const char *method) {
    return
        [method](const Zonotope &Z, const Zonotope &S) { return priv_difference_by(Z, S, method); };
}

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
          aux_difference_entry("inner")},
         {"exact", "the same linear program; in 2 dimensions or for aligned generators exact",
          aux_difference_entry("exact")},
         {"outer", "a zonotope that contains the difference", aux_difference_entry("outer")},
         {"outer:coarse", "a coarser outer enclosure; faster",
          aux_difference_entry("outer:coarse")},
         {"inner:conZonotope", "inside the exact difference as a constrained zonotope",
          aux_difference_entry("inner:conZonotope")},
         {"inner:RaghuramanKoeln", "one program for the scaled generators of both; inner",
          aux_difference_entry("inner:RaghuramanKoeln")},
         {"outer:scaling", "contains the difference with a box: the dimensions scaled",
          aux_difference_entry("outer:scaling")}},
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
