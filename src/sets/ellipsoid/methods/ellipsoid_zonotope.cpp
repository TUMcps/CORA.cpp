// ellipsoid_zonotope - the methods of Ellipsoid::zonotope by name
//
// A method is given the ellipsoid and the number of generators that was asked for, or none. That an
// own zonotope lies around or inside E is not checked.
//
// Syntax:
//           table = methods::ellipsoid_zonotope();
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

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/ellipsoid/methods.h"

#include "cora/global/methods.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_set.h"
#include "sets/ellipsoid/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Table = Methods<Zonotope(const Ellipsoid &, std::optional<int64_t>)>;

/// Raises if the own method `name` returned no result that fits the call.
void aux_check(const std::string &name, const Zonotope &R, const Ellipsoid &E,
               const std::optional<int64_t> &) {
    priv_check_set(name, R, E.dim());
}

/// The table with the methods of the library, the default first.
Table &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Table({typeid(Ellipsoid), "Ellipsoid", "zonotope"},
                      {"a zonotope of an ellipsoid",
                       "  @cora.register(Ellipsoid.zonotope, \"own\")\n"
                       "  def own(E, m): return E.zonotope()",
                       "  cora::sets::methods::ellipsoid_zonotope().add(\"name\", f);"},
                      {{"outer:box", "the parallelotope around E; fast",
                        [](const Ellipsoid &E, std::optional<int64_t> m) {
                            return priv_zonotope_by(E, "outer:box", m);
                        }},
                       {"inner:box", "the parallelotope inside E; fast",
                        [](const Ellipsoid &E, std::optional<int64_t> m) {
                            return priv_zonotope_by(E, "inner:box", m);
                        }},
                       // those that take the number of generators
                       {"outer:norm", "around, by the distance to the boundary; more generators",
                        [](const Ellipsoid &E, std::optional<int64_t> m) {
                            return priv_zonotope_by(E, "outer:norm", m);
                        }},
                       {"inner:norm", "inside, by the exact norm; at most 24 generators",
                        [](const Ellipsoid &E, std::optional<int64_t> m) {
                            return priv_zonotope_by(E, "inner:norm", m);
                        }},
                       {"inner:norm_bnd", "inside, by an upper bound of the norm",
                        [](const Ellipsoid &E, std::optional<int64_t> m) {
                            return priv_zonotope_by(E, "inner:norm_bnd", m);
                        }}},
                      aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Table &ellipsoid_zonotope() {
    // 1. made with the methods of the library on the first call
    static Table &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
