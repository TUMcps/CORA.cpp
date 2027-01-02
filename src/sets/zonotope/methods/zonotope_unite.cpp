// zonotope_unite - the methods of Zonotope::unite by name
//
// A method is given the zonotopes, at least two, and the order, and returns a zonotope around all
// of them. Of an own one it is checked that its box holds theirs.
//
// Syntax:
//           table = methods::zonotope_unite();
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

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: contSet/@zonotope/or.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/methods.h"

#include "cora/global/methods.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_set.h"
#include "sets/zonotope/private/priv.h"

#include <optional>
#include <string>
#include <vector>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Table = Methods<Zonotope(const std::vector<Zonotope> &, std::optional<int>)>;

/// Raises if the own method `name` returned no result that fits the call.
void aux_check(const std::string &name, const Zonotope &R, const std::vector<Zonotope> &all,
               const std::optional<int> &) {
    priv_check_set(name, R, all.front().dim());
    for (const Zonotope &Z : all) {
        priv_check_set_holds(name, R, Z.interval());
    }
}

/// The table with the methods of the library, the default first.
Table &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Table(
        {typeid(Zonotope), "Zonotope", "unite"},
        {"an enclosure of the union of zonotopes",
         "  @cora.register(Zonotope.unite, \"own\")\n"
         "  def own(sets, order): return functools.reduce(lambda A, B: A.enclose(B), sets)",
         "  cora::sets::methods::zonotope_unite().add(\"name\", f);"},
        {{"linprog", "the pairwise enclosure tightened by a linear program; the tightest",
          [](const std::vector<Zonotope> &all, std::optional<int> order) {
              return priv_unite_by(all, "linprog", order);
          }},
         {"tedrake", "the pairwise enclosure tightened by the containment conditions of [1]",
          [](const std::vector<Zonotope> &all, std::optional<int> order) {
              return priv_unite_by(all, "tedrake", order);
          }},
         {"iterative", "the pairwise enclosure; fast",
          [](const std::vector<Zonotope> &all, std::optional<int> order) {
              return priv_unite_by(all, "iterative", order);
          }},
         {"parallelotope", "the box in the frame of the principal axes; fast and loose",
          [](const std::vector<Zonotope> &all, std::optional<int> order) {
              return priv_unite_by(all, "parallelotope", order);
          }}},
        aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Table &zonotope_unite() {
    // 1. made with the methods of the library on the first call
    static Table &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
