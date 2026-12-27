// test_polytope_interval_matrix - the interval matrix around a matrix polytope
//
// By hand, a batch, on random sets every member lies in it, and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matPolytope/intervalMatrix.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The two matrices [1 2; 0 1] and [1 3; -1 2] of CORA's example.
Polytope aux_example() {
    return Polytope::matrix(Tensor::from_data({1, 2, 0, 1, 1, 3, -1, 2}, Shape{2, 2, 2}));
}

/// p random matrices (p, r, c) of entries in [-1, 1].
Tensor aux_random(Rng &rng, int64_t p, int64_t r, int64_t c) {
    std::vector<double> values(static_cast<std::size_t>(p * r * c));
    rng.uniform(values.data(), values.size(), -1.0, 1.0);
    return Tensor::from_data(values, Shape{p, r, c});
}

/// A random convex combination (r, c) of the vertex matrices of A.
Tensor aux_member(Rng &rng, const Polytope &A) {
    const Tensor W = A.vertex_matrices();
    std::vector<double> weights(static_cast<std::size_t>(W.size(0)));
    rng.uniform(weights.data(), weights.size(), 0.0, 1.0);
    double total = 0.0;
    for (const double x : weights) {
        total += x;
    }
    Tensor sum = W.slice(0, 0, 1).squeeze(0) * (weights[0] / total);
    for (std::size_t k = 1; k < weights.size(); ++k) {
        sum = sum + W.slice(0, int64_t(k), int64_t(k) + 1).squeeze(0) * (weights[k] / total);
    }
    return sum;
}

/// The least and the largest value of every entry.
void aux_bounds() {
    const Polytope A = aux_example();
    const Interval I = A.interval_matrix();
    check(I.elem_rank() == 2 && close(I.inf(), Tensor({{1.0, 2.0}, {-1.0, 1.0}})) &&
              close(I.sup(), Tensor({{1.0, 3.0}, {0.0, 2.0}})),
          "intervalMatrix");
    check(A.interval().elem_rank() == 1 && A.interval().dim() == 4, "interval() stays stacked");
    // a batch
    const Polytope batch = Polytope::matrix(A.vertex_matrices().expand_dims(0));
    check(batch.interval_matrix().inf().shape() == Shape{1, 2, 2}, "a batch");
    // every member lies in it
    Rng rng(5);
    const Polytope R = Polytope::matrix(aux_random(rng, 4, 2, 3));
    check(R.interval_matrix().contains(aux_member(rng, R), "exact", 1e-9).all(), "a member");
    check(raises([] { Polytope(Tensor({{1.0, 2.0}})).interval_matrix(); }, Error::not_supported),
          "a polytope of vectors");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_bounds(); });
    ChecksScope off(false);
    check(aux_example().interval_matrix().dim(2) == 2, "the same with the checks off");
    return test::finish("polytope interval_matrix");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
