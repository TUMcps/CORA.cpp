// con_zonotope_intersect_strip - the methods of ConZonotope::intersect_strip by name
//
// A method is given the set and the strips. That an own result holds the intersection is not
// checked.
//
// Syntax:
//           table = methods::con_zonotope_intersect_strip();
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

// CORA authors: Matthias Althoff
// CORA: contSet/@conZonotope/intersectStrip.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/con_zonotope/methods.h"

#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_check_set.h"

#include <string>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Table =
    Methods<ConZonotope(const ConZonotope &, const Tensor &, const Tensor &, const Tensor &)>;

/// Raises if the own method `name` returned no result that fits the call.
void aux_check(const std::string &name, const ConZonotope &R, const ConZonotope &cz, const Tensor &,
               const Tensor &, const Tensor &) {
    priv_check_set(name, R, cz.dim());
}

/// The table with the methods of the library, the default first.
Table &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Table({typeid(ConZonotope), "ConZonotope", "intersect_strip"},
                      {"an enclosure of a constrained zonotope cut by strips |C x - y| <= phi",
                       "  @cora.register(ConZonotope.intersect_strip, \"own\")\n"
                       "  def own(cz, C, phi, y): return cz",
                       "  cora::sets::methods::con_zonotope_intersect_strip().add(\"name\", f);"},
                      // the entries: the name, what cora.help says of it, and the method
                      {{"normGen", "the gain from the lengths of the generators; fast",
                        [](const ConZonotope &cz, const Tensor &C, const Tensor &phi,
                           const Tensor &y) { return priv_strip_by(cz, C, phi, y, "normGen"); }},
                       {"alamo-FRad", "the gain of least F-radius; one strip",
                        [](const ConZonotope &cz, const Tensor &C, const Tensor &phi,
                           const Tensor &y) { return priv_strip_by(cz, C, phi, y, "alamo-FRad"); }},
                       {"bravo", "a zonotope without the constraints; one set, one strip",
                        [](const ConZonotope &cz, const Tensor &C, const Tensor &phi,
                           const Tensor &y) { return priv_strip_by(cz, C, phi, y, "bravo"); }},
                       // the gains by semidefinite programs
                       {"svd", "the gain of least sum of singular values, by a program",
                        [](const ConZonotope &cz, const Tensor &C, const Tensor &phi,
                           const Tensor &y) { return priv_strip_by(cz, C, phi, y, "svd"); }},
                       {"radius", "the gain of least ball radius, by programs",
                        [](const ConZonotope &cz, const Tensor &C, const Tensor &phi,
                           const Tensor &y) { return priv_strip_by(cz, C, phi, y, "radius"); }}},
                      aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Table &con_zonotope_intersect_strip() {
    // 1. made with the methods of the library on the first call
    static Table &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
