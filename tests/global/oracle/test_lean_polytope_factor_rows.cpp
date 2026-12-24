// test_lean_polytope_factor_rows - the factor rows of a constrained zonotope against CORALean
//
// Polytope::stack_rows and rescale_cols are CORALean's HPolytope.stackRows and rescaleCols
// (`polytope.stackRows`, `polytope.rescaleCols`) bit for bit at nearest, and scale_cols is
// rescale_cols at the center 0. Random halfspaces and equalities.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/polytope/factor_rows

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// count random numbers in [-2, 2].
std::vector<double> aux_values(oracle::Random &rnd, int64_t count) {
    std::vector<double> v(static_cast<std::size_t>(count));
    for (double &x : v) {
        x = rnd.uniform(-2.0, 2.0);
    }
    return v;
}

/// m halfspaces and me equalities of R^n.
Polytope aux_polytope(oracle::Random &rnd, int64_t n, int64_t m, int64_t me) {
    return Polytope(Tensor::from_data(aux_values(rnd, m * n), {m, n}),
                    Tensor::from_data(aux_values(rnd, m), {m}),
                    Tensor::from_data(aux_values(rnd, me * n), {me, n}),
                    Tensor::from_data(aux_values(rnd, me), {me}));
}

/// CORA.cpp's rows against the oracle's.
void aux_check(const std::string &what, const Polytope &mine, const Polytope &theirs) {
    const Polytope::Constraints a = mine.constraints(), c = theirs.constraints();
    test::check(oracle::agree(what + " A", a.A, c.A) && oracle::agree(what + " b", a.b, c.b) &&
                    oracle::agree(what + " Ae", a.Ae, c.Ae) &&
                    oracle::agree(what + " be", a.be, c.be),
                what + ": the rows");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("polytope.stackRows", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 3, 5}) {
            const Polytope P = aux_polytope(rnd, n, 4, 1), P2 = aux_polytope(rnd, n, 2, 2);
            aux_check("stack_rows", P.stack_rows(P2),
                      lean::Polytope(P).stack_rows(lean::Polytope(P2)).gather());
        }
    });
    oracle::run("polytope.rescaleCols", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 3, 5}) {
            const Polytope P = aux_polytope(rnd, n, 5, 2);
            const Tensor c = Tensor::from_data(aux_values(rnd, n), {n});
            const Tensor r = Tensor::from_data(aux_values(rnd, n), {n});
            aux_check("rescale_cols", P.rescale_cols(c, r),
                      lean::Polytope(P).rescale_cols(c, r).gather());
            aux_check("scale_cols", P.scale_cols(r),
                      lean::Polytope(P).rescale_cols(c.zeros_like(), r).gather());
        }
    });
    // an empty second polytope: the stack is empty
    oracle::run("polytope.stackRows", [](oracle::Random &rnd) {
        const Polytope P = aux_polytope(rnd, 2, 3, 1), none = Polytope::empty(2);
        const Polytope both = P.stack_rows(none);
        aux_check("stack_rows with the empty set", both,
                  lean::Polytope(P).stack_rows(lean::Polytope(none)).gather());
        test::check(both.empty_mask().all(), "stack_rows: empty");
    });
    return test::finish("lean polytope factor rows");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
