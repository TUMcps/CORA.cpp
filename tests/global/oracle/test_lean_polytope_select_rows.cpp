// test_lean_polytope_select_rows - Polytope::select_rows against the CORALean oracle
//
// The oracle's polytope.selectRows (HPolytope.selectRows, any choice of rows is a superset): the
// halfspaces and equalities at the positions, repeated, reordered or none, bit for bit.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/polytope/select_rows

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <limits>
#include <vector>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("polytope.selectRows", [&](oracle::Random &rnd) {
        const int64_t n = 3, m = 5, me = 2;
        // 5 halfspaces and 2 equalities of R^3
        std::vector<double> A(15), b(5), Ae(6), be(2);
        for (std::vector<double> *v : {&A, &b, &Ae, &be}) {
            for (double &x : *v) {
                x = rnd.uniform(-2.0, 2.0);
            }
        }
        const Polytope P(Tensor::from_data(A, {m, n}), Tensor::from_data(b, {m}),
                         Tensor::from_data(Ae, {me, n}), Tensor::from_data(be, {me}));
        // choices of rows: all, reordered, repeated and none
        const std::vector<std::vector<int64_t>> rows{{0, 1, 2, 3, 4}, {4, 1}, {2, 2, 0}, {}};
        const std::vector<std::vector<int64_t>> eq{{0, 1}, {1}, {}, {0, 0}};
        for (std::size_t k = 0; k < rows.size(); ++k) {
            const Polytope mine = P.select_rows(rows[k], eq[k]);
            const Polytope theirs = lean::Polytope(P).select_rows(rows[k], eq[k]).gather();
            const std::string at = "choice " + std::to_string(k);
            const Polytope::Constraints a = mine.constraints(), c = theirs.constraints();
            test::check(oracle::agree(at + " A", a.A, c.A) && oracle::agree(at + " b", a.b, c.b) &&
                            oracle::agree(at + " Ae", a.Ae, c.Ae) &&
                            oracle::agree(at + " be", a.be, c.be),
                        at + ": the rows");
        }
    });
    // the cached emptiness goes with a subset of the rows: none of the contradiction of empty(2)
    oracle::run("polytope.selectRows", [](oracle::Random &) {
        const Polytope none = Polytope::empty(2);
        const Polytope theirs = lean::Polytope(none).select_rows({}, {}).gather();
        test::check(!theirs.empty_mask().all() && !none.select_rows({}, {}).empty_mask().all(),
                    "no row of the empty set: not empty");
        // all inequalities, no equality, of a set empty by an infinite equality offset (no lean
        // value: the oracle selects the rows of the finite one)
        const double kInf = std::numeric_limits<double>::infinity();
        const Tensor A({{1.0, 0.0}}), b({1.0}), Ae({{0.0, 1.0}});
        const Polytope odd(A, b, Ae, Tensor({kInf})), finite(A, b, Ae, Tensor({0.0}));
        const Polytope kept = odd.select_rows({0}, {});
        const Polytope same = lean::Polytope(finite).select_rows({0}, {}).gather();
        test::check(odd.empty_mask().all() && !kept.empty_mask().all() &&
                        oracle::agree("rows", kept.A(), same.A()),
                    "the inequalities without the equalities: not empty");
    });
    return test::finish("lean polytope select rows");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
