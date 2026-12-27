// test_mat_exp_polytope - powers and exponentials of matrix polytopes
//
// A diagonal set by hand, one vertex, 1 x 1 matrices, the refused inputs, and on random sets:
// powers and exponentials of members lie in the results.

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper
// CORA: matrixSet/@matPolytope/mpower.m
// CORA: matrixSet/@matPolytope/expm.m
// CORA: matrixSet/@matPolytope/expmInd.m
// CORA: matrixSet/@matPolytope/expmIndMixed.m
// PROPERTY: matrixSet/@matPolytope/mpower.m
// PROPERTY: matrixSet/@matPolytope/expm.m
// PROPERTY: matrixSet/@matPolytope/expmInd.m
// PROPERTY: matrixSet/@matPolytope/expmIndMixed.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "testing.h"

#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// exp(X) by the series to order 30 (the entries are small).
Tensor aux_expm(const Tensor &X) {
    Tensor term = X.eye_like(X.size(0)), sum = term;
    for (int i = 1; i <= 30; ++i) {
        term = term.matmul(X) * (1.0 / i);
        sum = sum + term;
    }
    return sum;
}

/// The stacked matrix X as a point.
Tensor aux_stack(const Tensor &X) {
    return X.matrix_transpose().reshape({1, X.numel()}).squeeze(0);
}

void aux_powers() {
    const Polytope A = Polytope::matrix(Tensor::from_data({1, 1, 0, 1, 0, 1, 1, 0}, {2, 2, 2}));
    check(close(mat_exp::matrix_power(A, 0).vertex_matrices(),
                Tensor::from_data({1, 0, 0, 1}, {1, 2, 2})),
          "the power 0 is the identity");
    check(close(mat_exp::matrix_power(A, 1).V(), A.V()), "the power 1 is the set");
    check(mat_exp::matrix_power(A, 3).V().size(0) == 8, "all products");
    check(close(mat_exp::matrix_power(A, 2).vertex_matrices().slice(0, 0, 1),
                Tensor::from_data({1, 2, 0, 1}, {1, 2, 2})),
          "the first vertex squared");
    const Polytope R = Polytope::matrix(Tensor::from_data({1, 2, 3}, {1, 1, 3}));
    check(close(mat_exp::matrix_power(R, 0).vertex_matrices(),
                Tensor::from_data({1, 0, 0}, {1, 1, 3})) &&
              mat_exp::matrix_power(R, 1).dim(2) == 3,
          "0 and 1 of a set that is not square, as CORA");
    check(raises([&] { mat_exp::matrix_power(R, 2); }, Error::dimension_mismatch), "not square");
    check(raises([&] { mat_exp::matrix_power(A, -1); }, Error::wrong_value), "negative");
}

void aux_exponentials() {
    // 1 x 1: the hull of exp over the interval
    const Polytope a = Polytope::matrix(Tensor::from_data({0.0, 0.5}, {2, 1, 1}));
    const Interval box = mat_exp::expm(a).interval_matrix();
    check(box.inf().item() <= 1.0 + 1e-12 && box.sup().item() >= std::exp(0.5) - 1e-12 &&
              box.sup().item() < 1.7,
          "exp of numbers");
    Rng rng(5);
    for (int trial = 0; trial < 3; ++trial) {
        std::vector<double> values(8);
        rng.uniform(values.data(), values.size(), -0.3, 0.3);
        const Polytope A = Polytope::matrix(Tensor::from_data(values, {2, 2, 2}));
        const Tensor W = A.vertex_matrices();
        const Tensor X = (W.slice(0, 0, 1) * 0.3 + W.slice(0, 1, 2) * 0.7).squeeze(0);
        const Polytope E = mat_exp::expm(A, 4);
        check(E.elem_rank() == 2 && E.contains(aux_stack(aux_expm(X)), "exact", 1e-9).all(),
              "exp of a member");
        check(close(mat_exp::expm_independent(A, 4).V(), E.V()), "expm is expm_independent");
        const auto parts = mat_exp::expm_independent_mixed(A, 2, 6);
        const Polytope sum = parts.enclosure.plus(parts.remainder.mat_polytope());
        check(sum.contains(aux_stack(aux_expm(X)), "exact", 1e-9).all(), "the two parts");
    }
    // the zero matrix and the refused inputs
    const Polytope zero = Polytope::matrix(Tensor::zeros({1, 2, 2}));
    check(close(mat_exp::expm(zero).interval_matrix().center(), Tensor({{1.0, 0.0}, {0.0, 1.0}})),
          "exp of zero");
    check(raises([] { mat_exp::expm(Polytope::matrix(Tensor::zeros({1, 2, 3}))); },
                 Error::dimension_mismatch),
          "expm: not square");
    check(raises([&] { mat_exp::expm(zero, -1); }, Error::wrong_value), "expm: order");
    check(raises([&] { mat_exp::expm_independent_mixed(zero, -1, 3); }, Error::wrong_value),
          "mixed: order");
    ChecksScope off(false);
    check(mat_exp::expm(zero, 2).V().size(-1) == 4, "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_powers();
        aux_exponentials();
    });
    return test::finish("mat_exp polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
