// test_lean_location_guard_intersect_zono_girard - zonoGirard against the CORALean oracle
//
// The box of the cut by a hyperplane.
// For each basis the cuts of the sets are joined as the box [-U(-l), U(l)] of the dual bounds,
// and the box is mapped back by the basis, plus the interval enclosure of (I - B B') x where B
// B' is not exactly the identity (a random basis, the pca basis): CORALean's
// `Location.guardIntersectZonoGirardFloat`. The bounds of the guard's inequalities are applied
// afterwards by CORA.cpp and are not compared.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       09-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// ORACLE: hybridDynamics/@location/guardIntersect_zonoGirard.m
// ORACLE: coracpp/location/defect

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/location.h"
#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("location.guardIntersect_zonoGirard", [](test::oracle::Random &rnd) {
        for (const int64_t n : {2, 3}) {
            for (int trial = 0; trial < 4; ++trial) {
                // sets centered near the hyperplane x'normal = gamma so that it cuts them
                Tensor normal = rnd.vector(n);
                normal = normal / normal.square().sum().sqrt().item();
                const double gamma = rnd.uniform(-0.2, 0.2);
                std::vector<Zonotope> sets;
                std::vector<Set> reach;
                for (int k = 0; k < 4; ++k) {
                    sets.push_back(rnd.zonotope(n, n + 2));
                    reach.emplace_back(sets.back());
                }
                // two bases: the identity and a random one
                const Polytope guard(Tensor::zeros({0, n}), Tensor::zeros({0}),
                                     normal.matrix_transpose(), normal.full_like({1}, gamma));
                // and the pca basis of the sets, orthogonal up to rounding
                const Location loc("l", Polytope::inf(n), {}, LinearSys(rnd.matrix(n, n)));
                const Tensor pca =
                    priv_calc_basis(loc, reach, guard, {alg::Enclose::pca},
                                    Zonotope(loc.c(), loc.c().zeros_like({0, n})))[0];
                const std::vector<Tensor> bases = {Tensor::eye(n), rnd.matrix(n, n), pca};
                const std::optional<Set> mine =
                    priv_guard_intersect_zono_girard(reach, guard, bases, true);
                const lean::ZonoBundle theirs = lean::Location::guard_intersect_zono_girard(
                    bases, sets.front(), sets, normal, gamma);
                // an empty cut is the dropped part, which CORALean does not define
                if (!mine) {
                    continue;
                }
                test::oracle::check(mine->as<ZonoBundle>(), theirs);
            }
        }
    });
    return test::finish("lean location guardIntersect_zonoGirard");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
