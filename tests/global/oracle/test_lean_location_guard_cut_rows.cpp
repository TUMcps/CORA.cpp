// test_lean_location_guard_cut_rows - Girard's cut where other rows of the guard leave no state
//
// The guard intersection zonoGirard boxes the cut of a set by the hyperplane of the guard, and then
// narrows the generator factors by every other row; a factor without a value left tells that no
// state of the set is in the guard, so there is no jump. Against location.guardCut, bit for bit at
// nearest: rows that a set clears, touches and misses, from either side and by one factor or two,
// two rows that each leave a part but not together, sets with an error box, and three states.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: hybridDynamics/@location/guardIntersect_zonoGirard.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/location.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_con_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_float_zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv_sound_crossing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The cut of Z, enlarged by the error box [-e, e], by x_1 = 0.125 and the rows A x <= b: empty in
/// both, or the same members; whether there is one.
bool aux_cut(const std::string &name, const Zonotope &Z, const std::vector<double> &A,
             const std::vector<double> &b, const std::vector<double> &e = {}) {
    const int64_t rows = int64_t(b.size()), n = Z.dim();
    const std::vector<double> error = e.empty() ? std::vector<double>(std::size_t(n), 0.0) : e;
    std::vector<double> first(std::size_t(n), 0.0);
    first[0] = 1.0;
    const Polytope guard(Tensor::from_data(A, {rows, n}), Tensor::from_data(b, {rows}),
                         Tensor::from_data(first, {1, n}), Tensor({0.125}));
    const alg::GuardIntersect method = alg::ZonoGirard{{alg::Enclose::box, alg::Enclose::pca}};
    // 1. CORA.cpp's cut
    FloatZono set = priv_float_from(Z);
    set.e = {priv_float_negated(error), error};
    const std::optional<FloatBundle> mine =
        priv_sound_cut({{set}}, priv_float_rows(guard), std::nullopt, method);
    // 2. the oracle's, one member per basis
    const Tensor radius = Tensor::from_data(error, {n, 1});
    const lean::Wire member(lean::Zonotope(lean::Tensor(Z.center().expand_dims(-1)),
                                           lean::Tensor(Z.generators().matrix_transpose()),
                                           lean::Interval(-radius, radius)));
    Json bundle = Json::object(), members = Json::array(), bundles = Json::array();
    members.push(member.json);
    bundles.push(std::move(bundle.set("Zs", std::move(members))));
    std::vector<lean::Operand> fields{{"n", n},
                                      {"guard", lean::Polytope(guard)},
                                      {"R", lean::Wire(std::move(bundles), member.dtype)}};
    lean::guard_method_fields(method, fields);
    const std::vector<lean::Reply> theirs = lean::ask("location.guardCut", fields).list("members");
    const bool found = std::none_of(theirs.begin(), theirs.end(),
                                    [](const lean::Reply &m) { return m.has("empty"); });
    test::check(mine.has_value() == found && theirs.size() == 2,
                name + ": a cut in both or in neither");
    // 3. the members bit for bit
    for (std::size_t i = 0; mine && found && i < mine->size(); ++i) {
        const Set part = priv_float_set({(*mine)[i]}, Z.center());
        test::oracle::check(name, part.as<Zonotope>(), theirs[i].get<lean::Zonotope>("Z"));
    }
    return found;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("location.guardCut", [](test::oracle::Random &rnd) {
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
        // an error box, that alone reaches the plane or the row
        for (const std::vector<double> &e :
             {std::vector<double>{0.0, 0.25}, {0.25, 0.0}, {0.5, 0.125}}) {
            const std::string at = " error " + std::to_string(e[0]) + " " + std::to_string(e[1]);
            aux_cut("beside the plane" + at,
                    Zonotope(Tensor({-0.375, 0.0}), Tensor({{0.125, 0.0}})), {0.0, 1.0}, {0.5}, e);
            aux_cut("one row" + at, Z, {0.0, 1.0}, {-0.25}, e);
        }
        // three states: a basis of the principal axes with a defect of rounding size in every row
        for (int k = 0; k < 8; ++k) {
            const Zonotope R(Tensor({0.1, 0.0, 0.0}), rnd.matrix(4, 3));
            aux_cut("three states " + std::to_string(k), R, {0.0, 1.0, 0.5}, {0.25});
        }
        test::check(cuts > 5 && none > 5, "guard rows that leave a cut and that leave none");
    });
    return test::finish("lean location guard cut rows");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
