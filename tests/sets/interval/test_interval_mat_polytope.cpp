// test_interval_mat_polytope - an interval matrix as the matrix polytope of its corners
//
// By hand and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@intervalMatrix/matPolytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The corner matrices.
void aux_corners() {
    const Interval I = Interval::matrix(Tensor({{0.0, 1.0}}), Tensor({{1.0, 1.0}}));
    check(close(I.mat_polytope().vertex_matrices(), Tensor::from_data({0, 1, 1, 1}, {2, 1, 2})),
          "corners of an interval matrix");
    check(
        raises([] { Interval(Tensor({0.0}), Tensor({1.0})).mat_polytope(); }, Error::not_supported),
        "a vector interval");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_corners(); });
    ChecksScope off(false);
    check(Interval::matrix(Tensor({{0.0}}), Tensor({{1.0}})).mat_polytope().V().size(0) == 2,
          "the same with the checks off");
    return test::finish("interval mat_polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
