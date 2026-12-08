// test_interval_matrix_power_matrix - Interval matrix_power: the power of a square set

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/mpower.m
// PROPERTY: matrixSet/@intervalMatrix/mpower.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/interval_matrix_testing.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A = [[[1, 2], [0, 1]], [0, 1]]: the powers by the hull of the corner products.
void powers_of_a_triangular_matrix(const std::string &b) {
    const Interval A = test::interval_matrix(
        Interval::matrix(test::matrix({1, 0, 0, 1}, 2, 2), test::matrix({2, 1, 0, 1}, 2, 2)));
    const Interval P0 = A.matrix_power(0);
    check(close(P0.inf(), std::vector<double>{1, 0, 0, 1}) && close(P0.sup(), P0.inf()),
          b + ": A^0 = I");
    check(close(A.matrix_power(1).sup(), A.sup()), b + ": A^1 = A");
    check(close(A.matrix_power(2).sup(), std::vector<double>{4, 3, 0, 1}), b + ": A^2");
    check(close(A.matrix_power(3).sup(), std::vector<double>{8, 7, 0, 1}), b + ": A^3");
    // the product of intervals, not the power of an interval: [-1, 1]^2 is [-1, 1] here
    const Interval S = Interval::matrix(test::matrix({-1}, 1, 1), test::matrix({1}, 1, 1));
    check(close(S.matrix_power(2).inf(), std::vector<double>{-1}), b + ": a 1 x 1 matrix");
}

/// The powers of members are in the powers of the set, and a point matrix is its power.
void powers_enclose_the_members(const std::string &b) {
    Rng rng(11);
    const Interval A = test::random_matrix(rng, 3, 0.2);
    for (const int k : {2, 3, 4}) {
        const Interval P = A.matrix_power(k);
        bool inside = true;
        for (int trial = 0; trial < 30; ++trial) {
            Tensor M = test::member(A, rng), power = M;
            for (int i = 1; i < k; ++i) {
                power = power.matmul(M);
            }
            inside = inside && P.contains(power, "exact", 1e-12);
        }
        check(inside, b + ": members, k = " + std::to_string(k));
    }
    const Tensor M = test::member(A, rng);
    check(close(test::interval_matrix(M).matrix_power(3).center(), M.matmul(M).matmul(M), 1e-12),
          b + ": a point matrix");
}

/// A matrix that is not square and a negative exponent are refused; the checks off give the same.
void checks_and_their_switch() {
    const Interval wide = test::interval_matrix(test::matrix({1, 2, 3}, 1, 3));
    check(test::raises([&] { wide.matrix_power(2); }, Error::dimension_mismatch),
          "matrix_power: a matrix that is not square");
    check(test::raises([&] { test::example().matrix_power(-1); }, Error::wrong_value),
          "matrix_power: a negative exponent");
    const Tensor on = test::example().matrix_power(3).sup();
    ChecksScope off(false);
    check(close(test::example().matrix_power(3).sup(), on, 0),
          "matrix_power: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend_and_lean([](const std::string &b) {
        powers_of_a_triangular_matrix(b);
        powers_enclose_the_members(b);
    });
    checks_and_their_switch();
    return test::finish("interval_matrix matrix_power");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
