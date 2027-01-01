// test_taylm_mrdivide - Taylm::mrdivide, the quotient of a matrix of Taylor models by a square one
//
// The quotient encloses A B^-1 at random points of the variables.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk
// CORA: contSet/@taylm/mrdivide.m
// PROPERTY: contSet/@taylm/private/priv_minverse.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "taylm_testing.h"
#include "testing.h"

#include <array>
#include <cstddef>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

/// Matrices: A / B = A B^-1 encloses at random points of the variables.
void matrix_quotient() {
    Rng rng(17);
    const Interval box(Tensor::from_data({-0.2, -0.2}, {2}), Tensor::from_data({0.2, 0.2}, {2}));
    const std::vector<Taylm> x = Taylm::from_interval(box);
    const Taylm one = Taylm::constant(1.0, 2), zero = Taylm::constant(0.0, 2);
    // entries without a constant term
    const std::vector<std::vector<Taylm>> B = {{one.times(3.0).plus(x[0]), x[1]},
                                               {zero.plus(x[0]), one.times(2.0).plus(x[1])}};
    const std::vector<std::vector<Taylm>> A = {{one.plus(x[1]), x[0]}, {x[1], one}};
    const auto Q = Taylm::mrdivide(A, B);
    bool inside = true;
    for (int s = 0; s < 200; ++s) {
        const std::vector<double> a = rng.uniform(2, -1.0, 1.0);
        const auto at = [&](const Taylm &T) { return test::taylm_value(T, a); };
        const double det = at(B[0][0]) * at(B[1][1]) - at(B[0][1]) * at(B[1][0]);
        const double inv[2][2] = {{at(B[1][1]) / det, -at(B[0][1]) / det},
                                  {-at(B[1][0]) / det, at(B[0][0]) / det}};
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                const double v =
                    at(A[std::size_t(i)][0]) * inv[0][j] + at(A[std::size_t(i)][1]) * inv[1][j];
                const Taylm &q = Q[std::size_t(i)][std::size_t(j)];
                inside = inside && v >= at(q) + q.remainder()[0] - 1e-9 &&
                         v <= at(q) + q.remainder()[1] + 1e-9;
            }
        }
    }
    // PROPERTY: contSet/@taylm/private/priv_minverse.m
    check(inside, "mrdivide: encloses the quotient");
    const auto q1 = Taylm::mrdivide(A, {{one.times(2.0)}});
    check(close(q1[0][0].bounds()[1], A[0][0].bounds()[1] / 2), "mrdivide: 1 by 1");
    check(test::raises([&] { Taylm::mrdivide(A, {{one, one}, {one, one}}); }, Error::wrong_value),
          "mrdivide: a singular constant matrix");
    check(test::raises([&] { Taylm::mrdivide({{one}}, B); }, Error::dimension_mismatch),
          "mrdivide: the columns");
}


// ===========================================  MAIN  =========================================== //

int main() {
    matrix_quotient();
    ChecksScope off(false);
    const Taylm one = Taylm::constant(1.0, 1);
    check(close(Taylm::mrdivide({{one}}, {{one.times(2.0)}})[0][0].bounds()[0], 0.5),
          "mrdivide: valid with checks off");
    return test::finish("taylm mrdivide");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
