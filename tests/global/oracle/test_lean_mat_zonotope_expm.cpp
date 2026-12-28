// test_lean_mat_zonotope_expm - the exponential of a matrix zonotope
//
// expm and expm_independent, bit for bit against CORALean's matZonotope.expmSum: center and
// generators; expm_independent_mixed against matZonotope.expmIndMixedSum.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: matrixSet/@matZonotope/expm.m
// ORACLE: matrixSet/@matZonotope/expmInd.m
// ORACLE: matrixSet/@matZonotope/expmIndMixed.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/oracle/mat_zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <array>
#include <cstdint>
#include <string>
#include <utility>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;

namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // small entries, one and two generators, several orders
    oracle::run("matZonotope.expmSum", [](oracle::Random &rnd) {
        for (const auto &[n, h] : {std::array<int64_t, 2>{1, 1}, {2, 2}, {3, 1}}) {
            const Zonotope drawn = rnd.mat_zonotope(n, n, h);
            const Zonotope A = Zonotope::matrix(drawn.center() * 0.2, drawn.generators() * 0.1);
            for (const int64_t order : {1, 2, 4}) {
                const lean::MatZonotope theirs = lean::MatZonotope(A).expm_sum(order);
                const std::string what =
                    "expm n=" + std::to_string(n) + " order=" + std::to_string(order);
                oracle::check(what, mat_exp::expm(A, order), theirs);
                oracle::check(what + " independent", mat_exp::expm_independent(A, order), theirs);
            }
        }
    });
    // the series split at an order: the matrix zonotope part and the tail as an interval
    oracle::run("matZonotope.expmIndMixedSum", [](oracle::Random &rnd) {
        for (const auto &[n, h] : {std::array<int64_t, 2>{1, 1}, {2, 2}, {3, 1}}) {
            const Zonotope drawn = rnd.mat_zonotope(n, n, h);
            const Zonotope A = Zonotope::matrix(drawn.center() * 0.2, drawn.generators() * 0.1);
            for (const auto &[order, max_order] : {std::pair<int64_t, int64_t>{1, 2}, {2, 5}}) {
                const auto mine = mat_exp::expm_independent_mixed(A, order, max_order);
                const auto [first, rest] = lean::MatZonotope(A).expm_split(order, max_order);
                oracle::check("expmIndMixed first", mine.enclosure, first);
                oracle::check(mine.enclosure_rest, rest);
            }
        }
    });
    return test::finish("lean mat zonotope expm");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
