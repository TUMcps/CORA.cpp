// polytope_ellipsoid - the methods of Polytope::ellipsoid by name
//
// A method is given the polytope. That an own ellipsoid lies around or inside it is not checked.
//
// Syntax:
//           table = methods::polytope_ellipsoid();
//
// Outputs:
//           table - the methods of the operation, the default first
//
// See also: cora/global/methods.h

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Victor Gassmann, Mark Wetzlinger
// CORA: contSet/@polytope/ellipsoid.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/polytope/methods.h"

#include "cora/global/methods.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "sets/cont_set/private/priv_check_set.h"
#include "sets/polytope/private/priv.h"

#include <string>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Table = Methods<Ellipsoid(const Polytope &)>;

/// Raises if the own method `name` returned no result that fits the call.
void aux_check(const std::string &name, const Ellipsoid &R, const Polytope &P) {
    priv_check_set(name, R, P.dim());
}

/// The table with the methods of the library, the default first.
Table &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Table({typeid(Polytope), "Polytope", "ellipsoid"},
                      {"an ellipsoid of a polytope",
                       "  @cora.register(Polytope.ellipsoid, \"own\")\n"
                       "  def own(P): return P.ellipsoid()",
                       "  cora::sets::methods::polytope_ellipsoid().add(\"name\", f);"},
                      {{"outer", "the covariance ellipsoid of the vertices; fast",
                        [](const Polytope &P) { return priv_ellipsoid_by(P, "outer"); }},
                       {"outer:min-vol", "of least volume around the set; a semidefinite program",
                        [](const Polytope &P) { return priv_ellipsoid_by(P, "outer:min-vol"); }},
                       {"inner", "of greatest volume inside the set",
                        [](const Polytope &P) { return priv_ellipsoid_by(P, "inner"); }}},
                      aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Table &polytope_ellipsoid() {
    // 1. made with the methods of the library on the first call
    static Table &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
