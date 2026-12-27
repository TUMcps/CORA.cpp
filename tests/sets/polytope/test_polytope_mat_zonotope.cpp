// test_polytope_mat_zonotope - a matrix zonotope that holds a matrix polytope
//
// One vertex, on random sets every member lies in the result, and the refused inputs.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: matrixSet/@matPolytope/matZonotope.m
// PROPERTY: matrixSet/@matPolytope/matZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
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

/// The matrix zonotope holds the set.
void aux_holds_set() {
    const Polytope A = aux_example();
    const Zonotope Z = A.mat_zonotope();
    check(Z.elem_rank() == 2 && Z.center().shape() == Shape{2, 2}, "a matrix zonotope");
    // one vertex: a matrix zonotope without generators
    const Zonotope p = Polytope::matrix(A.vertex_matrices().slice(0, 0, 1)).mat_zonotope();
    check(p.nr_generators() == 0 && close(p.center(), Tensor({{1.0, 2.0}, {0.0, 1.0}})), "point");
    // random members
    Rng rng(7);
    for (int trial = 0; trial < 5; ++trial) {
        const Polytope R = Polytope::matrix(aux_random(rng, 4, 2, 2));
        check(R.mat_zonotope().contains(aux_member(rng, R), "exact", 1e-9).all(), "a member");
    }
    check(raises([] { Polytope(Tensor({{1.0, 2.0}})).mat_zonotope(); }, Error::not_supported),
          "a polytope of vectors");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_holds_set(); });
    ChecksScope off(false);
    check(aux_example().mat_zonotope().dim(1) == 2, "the same with the checks off");
    return test::finish("polytope mat_zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
