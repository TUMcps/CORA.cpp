// test_lean_location_calc_basis - the box and pca bases against the CORALean oracle
//
// The `box` basis is the identity of the state dimension, one per entry of `enclose`. The `pca`
// basis is CORALean's eigenvectors of the generators' covariance (ten Jacobi sweeps, the generators
// projected on a hyperplane guard), bit for bit; the oracle has no float definition of `flow`,
// which stays CORA's.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       09-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ORACLE: hybridDynamics/@location/calcBasis.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/oracle/location.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "dynamics/hybrid_automaton/location/private/priv.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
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
    test::oracle::run("location.calcBasis", [](test::oracle::Random &rnd) {
        for (const int64_t n : {2, 5}) {
            const Location loc("l", Polytope::inf(n), {}, LinearSys(rnd.matrix(n, n)));
            const Polytope guard = Polytope::inf(n);
            const std::vector<Set> R = {rnd.zonotope(n, n)};
            const std::vector<Tensor> mine =
                priv_calc_basis(loc, R, guard, {alg::Enclose::box, alg::Enclose::box},
                                Zonotope(loc.c(), loc.c().zeros_like({0, n})));
            const std::vector<Tensor> theirs = lean::Location::calc_basis(n, {"box", "box"});
            for (std::size_t k = 0; k < mine.size(); ++k) {
                test::oracle::check(mine[k], theirs[k]);
            }
        }
        // pca: the sets of a crossing, with and without a hyperplane guard
        for (const int64_t n : {2, 3, 5}) {
            const Location loc("l", Polytope::inf(n), {}, LinearSys(rnd.matrix(n, n)));
            const Zonotope U(loc.c(), loc.c().zeros_like({0, n}));
            std::vector<Zonotope> sets;
            std::vector<Set> R;
            for (int k = 0; k < 3; ++k) {
                sets.push_back(rnd.zonotope(n, n + 2));
                R.emplace_back(sets.back());
            }
            // free guard
            const std::vector<Tensor> mine = priv_calc_basis(
                loc, R, Polytope::inf(n), {alg::Enclose::box, alg::Enclose::pca}, U);
            const std::vector<Tensor> theirs =
                lean::Location::calc_basis(n, {"box", "pca"}, sets, std::nullopt);
            for (std::size_t k = 0; k < mine.size(); ++k) {
                test::oracle::check(mine[k], theirs[k]);
            }
            // a hyperplane guard
            Tensor normal = rnd.vector(n);
            const Polytope guard(Tensor::zeros({0, n}), Tensor::zeros({0}),
                                 normal.matrix_transpose(), normal.full_like({1}, 0.1));
            const std::vector<Tensor> mine_h =
                priv_calc_basis(loc, R, guard, {alg::Enclose::pca}, U);
            const std::vector<Tensor> theirs_h =
                lean::Location::calc_basis(n, {"pca"}, sets, normal);
            test::oracle::check(mine_h[0], theirs_h[0]);
        }
    });
    // more than the 500 generators that the pca takes: the longest, ties in their order
    test::oracle::run("location.calcBasis", [](test::oracle::Random &rnd) {
        const int64_t n = 3;
        const Location loc("l", Polytope::inf(n), {}, LinearSys(rnd.matrix(n, n)));
        const Zonotope U(loc.c(), loc.c().zeros_like({0, n}));
        const Zonotope many = rnd.zonotope(n, 300);
        // every generator twice, scaled so that lengths repeat
        const Zonotope twice(many.center(),
                             Tensor::concat({many.generators(), many.generators()}, 0));
        const std::vector<Zonotope> sets{twice};
        const std::vector<Set> R = {twice};
        const std::vector<Tensor> mine =
            priv_calc_basis(loc, R, Polytope::inf(n), {alg::Enclose::pca}, U);
        const std::vector<Tensor> theirs =
            lean::Location::calc_basis(n, {"pca"}, sets, std::nullopt);
        test::oracle::check(mine[0], theirs[0]);
    });
    return test::finish("lean location calcBasis");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
