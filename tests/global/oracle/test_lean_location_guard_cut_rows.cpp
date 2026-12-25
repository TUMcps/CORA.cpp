// test_lean_location_guard_cut_rows - Girard's cut where other rows of the guard leave no state
//
// The guard intersection zonoGirard boxes the cut of a set by the hyperplane of the guard, and then
// narrows the generator factors by every other row; a factor without a value left tells that no
// state of the set is in the guard, so there is no jump. Against location.guardCut, bit for bit at
// nearest: rows that a set clears, touches and misses, from either side and by one factor or two,
// and two rows that each leave a part but not together.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: hybridDynamics/@location/guardIntersect_zonoGirard.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/global/oracle/location.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_con_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_crossing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The cut of Z by x_1 = 0.125 and the rows A x <= b: empty in both, or the same members; whether
/// there is one.
bool aux_cut(const std::string &name, const Zonotope &Z, const std::vector<double> &A,
             const std::vector<double> &b) {
    const auto rows = static_cast<int64_t>(b.size());
    const Polytope guard(Tensor::from_data(A, {rows, 2}), Tensor::from_data(b, {rows}),
                         Tensor({{1.0, 0.0}}), Tensor({0.125}));
    const alg::GuardIntersect method = alg::ZonoGirard{{alg::Enclose::box, alg::Enclose::pca}};
    // CORA.cpp's cut and the oracle's, one member per basis
    const std::optional<FloatBundle> mine =
        priv_sound_cut({{priv_float_from(Z)}}, priv_float_rows(guard), std::nullopt, method);
    const auto theirs = lean::guard_cut({{Z}}, guard, method);
    bool found = theirs.size() == 2;
    for (const auto &member : theirs) {
        found = found && member.has_value();
    }
    test::check(mine.has_value() == found, name + ": a cut in both or in neither");
    // the members bit for bit
    for (std::size_t i = 0; mine && found && i < mine->size(); ++i) {
        const Set member = priv_float_set({(*mine)[i]}, Z.center());
        test::oracle::check(name, member.as<Zonotope>(), theirs[i]->Z);
    }
    return found;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("location.guardCut", [](test::oracle::Random &) {
        // x_2 of the set reaches from -0.25 to 0.25 on the plane, more or less
        const Zonotope Z(Tensor({0.0, 0.0}), Tensor({{0.25, 0.125}, {0.0, 0.125}}));
        int cuts = 0, none = 0;
        for (const double side : {1.0, -1.0}) {
            for (const double b : {1.0, 0.125, 0.0, -0.0625, -0.5, -2.0}) {
                const std::string at = " at " + std::to_string(side * b);
                (aux_cut("one row" + at, Z, {0.0, side}, {b}) ? cuts : none) += 1;
                (aux_cut("a row across" + at, Z, {side, side}, {b}) ? cuts : none) += 1;
                // the row that leaves nothing before and after one that clears the set
                (aux_cut("first" + at, Z, {0.0, side, 0.0, side}, {b, 3.0}) ? cuts : none) += 1;
                (aux_cut("second" + at, Z, {0.0, side, 0.0, side}, {3.0, b}) ? cuts : none) += 1;
            }
            // x_2 <= -b and x_2 >= b: each leaves a part of the set
            for (const double b : {-0.0625, 0.03125}) {
                const bool cut = aux_cut("strip " + std::to_string(side * b), Z,
                                         {0.0, side, 0.0, -side}, {-b, -b});
                (cut ? cuts : none) += 1;
            }
        }
        test::check(cuts > 5 && none > 5, "guard rows that leave a cut and that leave none");
    });
    return test::finish("lean location guard cut rows");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
