// test_lean_location_guard_cut - the cut of the proven hybrid reach by a polytope guard
//
// priv_sound_cut against CORALean's Location.guardCutFloat (`location.guardCut`), per basis the
// member bit for bit, in the three methods: sets that reach the guard fully, by a hair, at a corner
// or not at all, alone, as a union and as the members of one bundle, and guards that each row
// reaches and no point meets. The cut is empty in both or in neither.

// Authors:       Claude Sonnet 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/location/box_cut
// ORACLE: coracpp/conZonotope/interval_cert

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/global/oracle/location.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_con_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_crossing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// priv_sound_cut against location.guardCut: empty in both, else member by member.
void aux_certified(const std::string &name, const std::vector<std::vector<Zonotope>> &sets,
                   const Polytope &guard, const alg::GuardIntersect &method) {
    // 1. the bundles and the rows as the proven reach holds them
    std::vector<FloatBundle> bundles;
    for (const std::vector<Zonotope> &bundle : sets) {
        bundles.emplace_back();
        for (const Zonotope &Z : bundle) {
            bundles.back().push_back(priv_float_from(Z));
        }
    }
    const HostRows rows = priv_float_rows(guard);
    const std::optional<HostPlane> plane =
        rows.A.empty() && rows.Ae.size() == 1
            ? std::optional(HostPlane{rows.Ae.front(), rows.be.front()})
            : std::nullopt;
    // 2. both cuts
    const std::optional<FloatBundle> mine = priv_sound_cut(bundles, rows, plane, method);
    const auto theirs = lean::guard_cut(sets, guard, method);
    const bool none = std::any_of(theirs.begin(), theirs.end(),
                                  [](const auto &member) { return !member.has_value(); });
    test::check(mine.has_value() == !none, name + ": empty in both or in neither");
    if (!mine || none) {
        return;
    }
    test::check(mine->size() == theirs.size(), name + ": a member per basis");
    for (std::size_t i = 0; i < mine->size() && i < theirs.size(); ++i) {
        const Set Z = priv_float_set({(*mine)[i]}, sets.front().front().center());
        test::oracle::check(Z.as<Zonotope>(), theirs[i]->Z);
    }
}

/// The three methods of a guard cut, each in the box of the sets and their principal axes.
std::vector<std::pair<std::string, alg::GuardIntersect>> aux_methods(bool equality) {
    const std::vector<alg::Enclose> both{alg::Enclose::box, alg::Enclose::pca};
    std::vector<std::pair<std::string, alg::GuardIntersect>> out{
        {"nondet", alg::NondetGuard{both, alg::CutBox::fm, 2}},
        {"nondet, no pass", alg::NondetGuard{both, alg::CutBox::fm, 0}},
        {"nondet, certificates", alg::NondetGuard{both, alg::CutBox::cert, 0}},
        {"con zonotope", alg::ConZonotopeGuard{both, 1, alg::CutBox::fm, 2}},
        {"con zonotope, certificates", alg::ConZonotopeGuard{both, 1, alg::CutBox::cert, 0}}};
    if (equality) {
        out.emplace_back("girard", alg::ZonoGirard{both});
    }
    return out;
}

/// Sets that reach the guard x_1 <= b (or x_1 = b) to different extent: by a hair, at a corner,
/// not at all; alone, as a union and as the members of one bundle.
void aux_certified_cuts() {
    const auto zono = [](double x, double y, double r) {
        return Zonotope(Tensor::from_data({x, y}, {2}),
                        Tensor::from_data({r, 0.0, r / 2, r}, {2, 2}));
    };
    const Zonotope low = zono(0.0, 0.0, 0.25), mid = zono(0.5, 0.25, 0.25),
                   far = zono(2.0, 0.0, 0.25);
    test::oracle::run("location.guardCut", [&](test::oracle::Random &) {
        // a halfspace and a segment at offsets around the end of the first set
        for (const double b : {-0.375, -0.375 - 1e-12, -0.375 + 1e-12, 0.0, 0.3}) {
            for (const bool equality : {false, true}) {
                const Tensor row = Tensor::from_data({1.0, 0.0}, {1, 2}),
                             off = Tensor::from_data({b}, {1});
                const Polytope guard = equality
                                           ? Polytope(Tensor::from_data({0.0, 1.0}, {1, 2}),
                                                      Tensor::from_data({0.125}, {1}), row, off)
                                           : Polytope(row, off);
                for (const auto &[what, method] : aux_methods(equality)) {
                    // the duals of an infeasible program are not unique: either may keep a box
                    if (b < -0.375 && what == "nondet, certificates") {
                        continue;
                    }
                    const std::string at = what + " at " + std::to_string(b);
                    aux_certified(at + " alone", {{low}}, guard, method);
                    aux_certified(at + " union", {{low}, {mid}, {far}}, guard, method);
                    aux_certified(at + " missing first", {{far}, {low}}, guard, method);
                    aux_certified(at + " bundle", {{low, mid}}, guard, method);
                    aux_certified(at + " disjoint bundle", {{low, far}, {mid}}, guard, method);
                    aux_certified(at + " none", {{far}}, guard, method);
                }
            }
        }
        // rows that each reach the box of the set but not together: the factors have no range
        const Polytope corner(Tensor::from_data({1.0, 1.0, -1.0, 1.0}, {2, 2}),
                              Tensor::from_data({-0.3, -0.3}, {2}));
        // x_1 <= -0.1 and x_1 >= 0.1: the set reaches either row, no point of it both
        const Polytope strip(Tensor::from_data({1.0, 0.0, -1.0, 0.0}, {2, 2}),
                             Tensor::from_data({-0.1, -0.1}, {2}));
        for (const auto &[what, method] : aux_methods(false)) {
            aux_certified(what + " strip", {{low}}, strip, method);
            aux_certified(
                what + " strip on a line", {{low}},
                Polytope(Tensor::from_data({1.0, 0.0}, {1, 2}), Tensor::from_data({-0.1}, {1}),
                         Tensor::from_data({1.0, 0.0}, {1, 2}), Tensor::from_data({0.1}, {1})),
                method);
            aux_certified(what + " corner", {{low}}, corner, method);
            aux_certified(what + " corner union", {{low}, {mid}}, corner, method);
        }
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    aux_certified_cuts();
    return test::finish("lean location guardCut");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
