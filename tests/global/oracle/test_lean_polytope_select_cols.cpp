// test_lean_polytope_select_cols - Polytope::select_cols against CORALean
//
// The rows of a polytope in some of its columns are CORALean's HPolytope.selectCols
// (`polytope.selectCols`) bit for bit: random halfspaces and equalities, columns all, reordered,
// repeated and none.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/polytope/select_cols

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("polytope.selectCols", [](oracle::Random &rnd) {
        const int64_t n = 4, m = 5, me = 2;
        std::vector<double> A(20), b(5), Ae(8), be(2);
        for (std::vector<double> *v : {&A, &b, &Ae, &be}) {
            for (double &x : *v) {
                x = rnd.uniform(-2.0, 2.0);
            }
        }
        const Polytope P(Tensor::from_data(A, {m, n}), Tensor::from_data(b, {m}),
                         Tensor::from_data(Ae, {me, n}), Tensor::from_data(be, {me}));
        // all columns, some reordered, one repeated and none
        for (const std::vector<int64_t> &cols :
             {std::vector<int64_t>{0, 1, 2, 3}, {3, 1}, {2, 2, 0}, {}}) {
            const std::string what = "columns " + std::to_string(cols.size());
            const Polytope::Constraints mine = P.select_cols(cols).constraints();
            const Polytope::Constraints theirs =
                lean::Polytope(P).select_cols(cols).gather().constraints();
            test::check(oracle::agree(what + " A", mine.A, theirs.A) &&
                            oracle::agree(what + " b", mine.b, theirs.b) &&
                            oracle::agree(what + " Ae", mine.Ae, theirs.Ae) &&
                            oracle::agree(what + " be", mine.be, theirs.be),
                        what + ": the rows");
        }
    });
    // the empty set keeps its emptiness under a choice of columns
    oracle::run("polytope.selectCols", [](oracle::Random &) {
        test::check(Polytope::empty(2).select_cols({0}).empty_mask().all(), "selectCols: empty");
    });
    return test::finish("lean polytope select cols");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
