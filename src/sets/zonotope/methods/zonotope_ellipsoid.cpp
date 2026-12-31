// zonotope_ellipsoid - the methods of Zonotope::ellipsoid by name
//
// A method is given the zonotope. That an own ellipsoid lies around or inside it is not checked.
//
// Syntax:
//           table = methods::zonotope_ellipsoid();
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

// CORA authors: Victor Gassmann, Matthias Althoff
// CORA: contSet/@zonotope/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/methods.h"

#include "cora/global/methods.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_set.h"
#include "sets/zonotope/private/priv.h"

#include <string>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Table = Methods<Ellipsoid(const Zonotope &)>;

/// Raises if the own method `name` returned no result that fits the call.
void aux_check(const std::string &name, const Ellipsoid &R, const Zonotope &Z) {
    priv_check_set(name, R, Z.dim());
}

/// The table with the methods of the library, the default first.
Table &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Table(
        {typeid(Zonotope), "Zonotope", "ellipsoid"},
        {"an ellipsoid of a zonotope",
         "  @cora.register(Zonotope.ellipsoid, \"own\")\n"
         "  def own(Z): return Z.ellipsoid()",
         "  cora::sets::methods::zonotope_ellipsoid().add(\"name\", f);"},
        {{"outer:norm_bnd", "around, by an upper bound of the norm; fast",
          [](const Zonotope &Z) { return priv_ellipsoid_by(Z, "outer:norm_bnd"); }},
         {"outer:exact", "around, of least volume; a semidefinite program over the vertices",
          [](const Zonotope &Z) { return priv_ellipsoid_by(Z, "outer:exact"); }},
         {"outer:norm", "around, by the exact norm; at most 24 generators",
          [](const Zonotope &Z) { return priv_ellipsoid_by(Z, "outer:norm"); }},
         {"inner:exact", "inside, of greatest volume",
          [](const Zonotope &Z) { return priv_ellipsoid_by(Z, "inner:exact"); }},
         {"inner:norm", "inside, by the distance to the boundary",
          [](const Zonotope &Z) { return priv_ellipsoid_by(Z, "inner:norm"); }}},
        aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Table &zonotope_ellipsoid() {
    // 1. made with the methods of the library on the first call
    static Table &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
