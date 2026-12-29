// test_lean_polytope_compact_checked - compacted rows that are proved to give the same polytope
//
// While the programs are checked, Polytope::compact keeps the rows of the input unless both sets of
// rows are proved to follow from each other. CORALean proves the same of the rows that are returned
// (LinProg.equalCertified_within).
//
// See also: Polytope::compact, Polytope::isequal

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polytope/compact_.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "sets/cont_set/private/priv_require_proved.h"
#include "testing.h"
#include "verdict_testing.h"

#include <cstdint>
#include <string>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The verdict of the oracle on the rows of both sets.
bool aux_equal(const Polytope &P, const Polytope &S) {
    return oracle::verdict("polytope.isequalRows",
                           {{"P", oracle::rows_of(P)}, {"S", oracle::rows_of(S)}}, kPointsProved);
}

/// The box |x_i| <= 1 cut by 3 random rows, one of them twice, and by a row that cuts nothing.
void aux_compact(oracle::Random &rnd, int64_t n, double scale) {
    const Tensor eye = Tensor::eye(n), C = rnd.matrix(3, n);
    const Polytope P(
        Tensor::concat({eye, eye * -1.0, C, C.slice(0, 0, 1) * 2.0, Tensor::ones({1, n})}, 0),
        Tensor::concat({Tensor::ones({2 * n}), Tensor({0.5, 0.75, 1.0, 1.5, 9.0})}, 0) * scale);
    const std::string at = std::to_string(n) + "D";
    for (const std::string method : {"all", "A", "aligned", "zeros"}) {
        const Polytope R = P.compact(method);
        test::check(aux_equal(P, R), at + ", " + method + ": the same set");
        test::check(method == "zeros" || R.A().size(0) < P.A().size(0),
                    at + ", " + method + ": fewer rows");
    }
    // a moved offset is no equal set
    const Polytope R = P.compact();
    test::check(!aux_equal(P, Polytope(R.A(), R.b() * 1.01)), at + ": another set");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (oracle::available() && oracle::serves("polytope.isequalRows")) {
        // the proofs on the backend pass too, where they are off by default
        const LinProgCheckScope checked("on");
        oracle::run("polytope.isequalRows", [](oracle::Random &rnd) {
            for (const int64_t n : {1, 2, 3, 4}) {
                for (const double scale : {0.01, 1.0, 100.0}) {
                    aux_compact(rnd, n, scale);
                }
            }
        });
    }
    return test::finish("test_lean_polytope_compact_checked");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
