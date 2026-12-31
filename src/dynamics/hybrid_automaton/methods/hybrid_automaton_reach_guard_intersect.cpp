// hybrid_automaton_reach_guard_intersect - the guard intersections of HybridAutomaton.reach
//
// The table holds the methods of the library and those a program adds. A method is given the
// neighbouring sets that meet a guard, a polytope, and encloses their states in it; guards that are
// level sets have a method of their own (priv_guard_intersect_level_set).
//
// Syntax:
//           table = methods::hybrid_automaton_reach_guard_intersect();
//           table.add("my_cut", f, {"what it does"});
//
// Inputs:
//           f - S = f(sets, guard, crossing), or the first of these arguments
//
// Outputs:
//           table - the methods by name
//
// See also: priv_guard_intersect, algorithms/own_guard.h
//
// References: none (priv_guard_intersect cites the papers of the methods)

// Authors:       Claude Opus 5.6
// Written:       31-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: hybridDynamics/@location/guardIntersect.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/algorithms/con_zonotope_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/guard_intersect.h"
#include "cora/dynamics/hybrid_automaton/algorithms/hyperplane_map.h"
#include "cora/dynamics/hybrid_automaton/algorithms/nondet_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/own_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/pancake.h"
#include "cora/dynamics/hybrid_automaton/algorithms/polytope_guard.h"
#include "cora/dynamics/hybrid_automaton/algorithms/zono_girard.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/methods.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/global/error.h"
#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"

#include <optional>
#include <string>
#include <variant>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Cuts =
    Methods<std::optional<Set>(const std::vector<Set> &, const Polytope &, const GuardCrossing &)>;


// The methods of the library ----------------------------------------------------------------------

/// The options M of the method, and the bases of its enclosure.
template <class M>
std::vector<Tensor> aux_bases(const M &m, const std::vector<Set> &sets, const Polytope &guard,
                              const GuardCrossing &c) {
    return priv_calc_basis(c.location, sets, guard, m.enclose, c.input);
}

std::optional<Set> aux_zono_girard(const std::vector<Set> &sets, const Polytope &guard,
                                   const GuardCrossing &c) {
    const auto &m = std::get<alg::ZonoGirard>(c.method);
    return priv_guard_intersect_zono_girard(sets, guard, aux_bases(m, sets, guard, c), c.dense);
}

std::optional<Set> aux_nondet_guard(const std::vector<Set> &sets, const Polytope &guard,
                                    const GuardCrossing &c) {
    const auto &m = std::get<alg::NondetGuard>(c.method);
    return priv_guard_intersect_nondet_guard(sets, guard, aux_bases(m, sets, guard, c), m.box,
                                             m.fm_passes, c.dense);
}

std::optional<Set> aux_con_zonotope(const std::vector<Set> &sets, const Polytope &guard,
                                    const GuardCrossing &c) {
    const auto &m = std::get<alg::ConZonotopeGuard>(c.method);
    return priv_guard_intersect_con_zonotope(sets, guard, aux_bases(m, sets, guard, c),
                                             m.guard_order, m.box, m.fm_passes, c.dense);
}

/// The cut of the constrained zonotopes without a reduction.
std::optional<Set> aux_polytope(const std::vector<Set> &sets, const Polytope &guard,
                                const GuardCrossing &c) {
    const auto &m = std::get<alg::PolytopeGuard>(c.method);
    const alg::ConZonotopeGuard cut = m.cut();
    return priv_guard_intersect_con_zonotope(sets, guard, aux_bases(m, sets, guard, c),
                                             cut.guard_order, cut.box, cut.fm_passes, c.dense);
}

std::optional<Set> aux_hyperplane_map(const std::vector<Set> & /*sets*/, const Polytope &guard,
                                      const GuardCrossing &c) {
    return priv_guard_intersect_hyperplane_map(c.location, *c.start, guard, c.input,
                                               std::get<alg::HyperplaneMap>(c.method));
}

std::optional<Set> aux_pancake(const std::vector<Set> & /*sets*/, const Polytope &guard,
                               const GuardCrossing &c) {
    return priv_guard_intersect_pancake(c.location, *c.start, guard, c.input,
                                        std::get<alg::Pancake>(c.method));
}


// The table ---------------------------------------------------------------------------------------

/// Raises if the own method `name` returned a set of another dimension.
void aux_check(const std::string &name, const std::optional<Set> &S,
               const std::vector<Set> & /*sets*/, const Polytope &guard,
               const GuardCrossing & /*crossing*/) {
    priv_require_result(!S || (*S)->dim() == guard.dim(), name,
                        "a set of the dimension " + std::to_string(S ? (*S)->dim() : 0) +
                            " for a guard of the dimension " + std::to_string(guard.dim()));
}

/// The table with the methods of the library, the default first.
Cuts &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    Cuts &table = *new Cuts(
        {typeid(HybridAutomaton), "HybridAutomaton", "reach"},
        {"an enclosure of the sets that meet a guard, inside the guard",
         "  @cora.register(HybridAutomaton.reach, \"whole\", argument=\"guard_intersect\")\n"
         "  def whole(sets, guard):  # the box of all sets, not cut\n"
         "      return functools.reduce(lambda I, S: I.unite(S.interval()), sets[1:],\n"
         "                              sets[0].interval()).zonotope()",
         "  cora::dynamics::methods::hybrid_automaton_reach_guard_intersect().add(\"name\", f);"},
        {{alg::ZonoGirard::name, "cuts by the hyperplane of the guard along each axis; proved",
          aux_zono_girard},
         {alg::NondetGuard::name, "one box of all sets, then cut; for large uncertain guards",
          aux_nondet_guard},
         {alg::ConZonotopeGuard::name, "each set cut as a constrained zonotope; tight",
          aux_con_zonotope},
         {alg::PolytopeGuard::name, "as con_zonotope, without a reduction before", aux_polytope},
         {alg::HyperplaneMap::name, "maps the set before the guard onto it; no intersection",
          aux_hyperplane_map},
         {alg::Pancake::name, "flattens the set before the guard, then one step across",
          aux_pancake}},
        aux_check, "guard_intersect");
    // the other operations that jump through guards
    table.share({typeid(HybridAutomaton), "HybridAutomaton", "verify"}, "guard_intersect");
    table.share({typeid(ParallelHybridAutomaton), "ParallelHybridAutomaton", "reach"},
                "guard_intersect");
    return table.share({typeid(ParallelHybridAutomaton), "ParallelHybridAutomaton", "verify"},
                       "guard_intersect");
}

} // namespace


// ===========================================  MAIN  =========================================== //

namespace methods {

Cuts &hybrid_automaton_reach_guard_intersect() {
    // 1. made with the methods of the library on the first call
    static Cuts &table = aux_table();
    // 2. result
    return table;
}

} // namespace methods


void alg::OwnGuard::validate_across() const {
    // 1. the table of the methods
    const auto &table = methods::hybrid_automaton_reach_guard_intersect();
    // 2. a method of the library has options of its own
    if (table.has_built_in(method)) {
        CORA_FAIL(Error::wrong_value, "'" + method +
                                          "' is a guard intersection of the library; give its "
                                          "struct, such as alg::ZonoGirard");
    }
    // 3. an unknown name is refused with those there are
    table.require(method);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
