// test_lean_location_check_flow - checkFlow against the CORALean oracle
//
// The sets whose flow may leave through a hyperplane.
// A set is dropped only if the flow at the center of its projection onto the hyperplane and the
// upper bound of the flow set along the normal are both not positive (`location.checkFlow`), with
// the input set B U + c. The normal is the unit outward normal the caller chose.

// Authors:       Claude Sonnet 5.5
// Written:       09-November-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: hybridDynamics/@location/checkFlow.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/global/oracle/location.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("location.checkFlow", [](test::oracle::Random &rnd) {
        int kept = 0, total = 0;
        for (const int64_t n : {2, 3}) {
            for (int trial = 0; trial < 6; ++trial) {
                // a flow with an input and a constant, and a hyperplane x'n = d with a unit normal
                const Tensor A = rnd.matrix(n, n), B = rnd.matrix(n, 2), c = rnd.vector(n);
                const Zonotope U = rnd.zonotope(2, 2);
                Tensor normal = rnd.vector(n);
                normal = normal / normal.square().sum().sqrt().item();
                const double d = rnd.uniform(-1, 1);
                const Location loc("l", Polytope::inf(n), {}, LinearSys(A, B), c.squeeze(-1));
                std::vector<Zonotope> sets;
                std::vector<Set> reach;
                for (int k = 0; k < 6; ++k) {
                    sets.push_back(rnd.zonotope(n, n + 2));
                    reach.emplace_back(sets.back());
                }
                const Zonotope V = priv_state_input(loc, U);
                std::vector<int64_t> mine, theirs;
                // the steps of one set at a time: a hyperplane through the set carries its flow
                for (std::size_t k = 0; k < sets.size(); ++k) {
                    if (!priv_check_flow_outward(loc, normal, d, {reach[k]}, V).empty()) {
                        mine.push_back(int64_t(k));
                    }
                }
                theirs = lean::Location::check_flow({A, B, c, U}, normal, d, sets);
                test::oracle::check(mine, theirs);
                kept += int(theirs.size());
                total += int(sets.size());
            }
        }
        test::check(kept > 0 && kept <= total, "location.checkFlow: some sets are kept");
        // x_1' = x_2 on x_1 = 0: no flow at the center, x_2 up to 0.25 crosses slowly: kept
        const Tensor A({{0.0, 1.0}, {0.0, 0.0}}), B = Tensor::zeros({2, 2});
        const Tensor c = Tensor::zeros({2, 1}), normal({{1.0}, {0.0}});
        const Zonotope U(Tensor({0.0, 0.0}), Tensor::zeros({1, 2}));
        const Location slow("l", Polytope::inf(2), {}, LinearSys(A, B), c.squeeze(-1));
        const std::vector<Zonotope> on{Zonotope(Tensor({0.0, 0.0}), Tensor::eye(2) * 0.25)};
        const std::vector<Set> one{Set(on.front())};
        const bool mine =
            !priv_check_flow_outward(slow, normal, 0.0, one, priv_state_input(slow, U)).empty();
        const std::vector<int64_t> theirs =
            lean::Location::check_flow({A, B, c, U}, normal, 0.0, on);
        test::oracle::check(mine ? std::vector<int64_t>{0} : std::vector<int64_t>{}, theirs);
        test::check(mine, "location.checkFlow: the slow crossing is kept");
        // a rotation at (0, 1): the flow at the center points back, so the set is dropped
        const Tensor R({{0.0, -1.0}, {1.0, 0.0}});
        const Location turn("l", Polytope::inf(2), {}, LinearSys(R, B), c.squeeze(-1));
        const std::vector<Zonotope> above{Zonotope(Tensor({0.0, 1.0}), Tensor::eye(2) * 0.02)};
        const std::vector<Set> single{Set(above.front())};
        const bool kept_above =
            !priv_check_flow_outward(turn, normal, 0.0, single, priv_state_input(turn, U)).empty();
        test::oracle::check(kept_above ? std::vector<int64_t>{0} : std::vector<int64_t>{},
                            lean::Location::check_flow({R, B, c, U}, normal, 0.0, above));
        test::check(!kept_above, "location.checkFlow: the set of an inward flow is dropped");
    });
    return test::finish("lean location checkFlow");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
