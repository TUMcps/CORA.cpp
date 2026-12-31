// zonotope_intersect_strip - the methods of Zonotope::intersect_strip by name
//
// A method is given the zonotope and the strips. That an own result holds the intersection is not
// checked; a method that only chooses a gain calls intersect_strip with it, which always encloses.
//
// Syntax:
//           table = methods::zonotope_intersect_strip();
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

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/intersectStrip.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/methods.h"

#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/cont_set/private/priv_check_set.h"
#include "sets/zonotope/private/priv.h"

#include <string>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Table = Methods<Zonotope(const Zonotope &, const Tensor &, const Tensor &, const Tensor &)>;

/// Raises if the own method `name` returned no result that fits the call.
void aux_check(const std::string &name, const Zonotope &R, const Zonotope &Z, const Tensor &,
               const Tensor &, const Tensor &) {
    priv_check_set(name, R, Z.dim());
}

/// The table with the methods of the library, the default first.
Table &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Table(
        {typeid(Zonotope), "Zonotope", "intersect_strip"},
        {"an enclosure of a zonotope cut by strips |C x - y| <= phi",
         "  @cora.register(Zonotope.intersect_strip, \"own\")\n"
         "  def own(Z, C, phi, y): return Z",
         "  cora::sets::methods::zonotope_intersect_strip().add(\"name\", f);"},
        {{"normGen", "the gain from the lengths of the generators; fast",
          [](const Zonotope &Z, const Tensor &C, const Tensor &phi, const Tensor &y) {
              return priv_strip_by(Z, C, phi, y, "normGen");
          }},
         {"alamo-FRad", "the gain of least F-radius; one strip",
          [](const Zonotope &Z, const Tensor &C, const Tensor &phi, const Tensor &y) {
              return priv_strip_by(Z, C, phi, y, "alamo-FRad");
          }},
         {"alamo-volume", "the gain of least volume bound, by linear programs; one strip, slow",
          [](const Zonotope &Z, const Tensor &C, const Tensor &phi, const Tensor &y) {
              return priv_strip_by(Z, C, phi, y, "alamo-volume");
          }},
         {"bravo", "the zonotope of least volume among one per generator; one strip",
          [](const Zonotope &Z, const Tensor &C, const Tensor &phi, const Tensor &y) {
              return priv_strip_by(Z, C, phi, y, "bravo");
          }}},
        aux_check);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Table &zonotope_intersect_strip() {
    // 1. made with the methods of the library on the first call
    static Table &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
