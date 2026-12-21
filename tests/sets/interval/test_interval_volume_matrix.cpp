// test_interval_volume_matrix - Interval volume: the product of the entry widths

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@intervalMatrix/volume.m
// PROPERTY: matrixSet/@intervalMatrix/volume.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "sets/interval/interval_matrix_testing.h"
#include "sets/interval/private/priv_vec.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The widths of [0, 1], [0, 2], [0, 3], [0, 4] multiply to 24; a width 0 gives 0.
void volume_of_boxes(const std::string &b) {
    const Interval box = test::interval_matrix(
        Interval::matrix(test::matrix({0, 0, 0, 0}, 2, 2), test::matrix({1, 2, 3, 4}, 2, 2)));
    check(close(box.volume(), std::vector<double>{24}), b + ": 1 * 2 * 3 * 4");
    check(close(test::example().volume(), std::vector<double>{0}), b + ": a degenerate entry");
    check(close(test::interval_matrix(test::matrix({1, 2}, 1, 2)).volume(), std::vector<double>{0}),
          b + ": a point matrix");
    const Interval tall =
        test::interval_matrix(test::matrix({1, 2, 3}, 3, 1), test::matrix({0.5, 1, 1.5}, 3, 1));
    check(close(tall.volume(), std::vector<double>{6}), b + ": 1 * 2 * 3");
}

/// The volume scales by s^(entries) with the radii, and a batch is per member.
void volume_scales_and_batches(const std::string &b) {
    Rng rng(16);
    const Interval A = test::random_matrix(rng, 3, 1.0);
    const Tensor C = A.center();
    const Interval half = test::interval_matrix(C, A.half_width() * 0.5);
    check(close(half.volume() * 512.0, A.volume(), 1e-9), b + ": 2^9 for halved widths");
    const Interval box = test::interval_matrix(
        Interval::matrix(test::matrix({0, 0, 0, 0}, 2, 2), test::matrix({1, 2, 3, 4}, 2, 2)));
    const Tensor v = (Interval::stack({box, test::example()})).volume();
    check(close(v.reshape({2}), std::vector<double>{24, 0}), b + ": batch");
}

/// volume has no input to refuse; with the checks off the result is the same.
void checks_and_their_switch() {
    const Interval box = Interval::matrix(test::matrix({0, 0}, 1, 2), test::matrix({1, 2}, 1, 2));
    const Tensor on = box.volume();
    ChecksScope off(false);
    check(close(box.volume(), on, 0), "volume: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend_and_lean([](const std::string &b) {
        volume_of_boxes(b);
        volume_scales_and_batches(b);
    });
    checks_and_their_switch();
    // an interval of dimension n is its own column; a matrix is its columns one after the other
    const Interval v(Tensor::from_data({0.0, 1.0, 2.0}, {3}),
                     Tensor::from_data({1.0, 2.0, 3.0}, {3}));
    check(test::close(priv_vec(v).inf(), v.inf(), 0.0) &&
              test::close(priv_vec(v).sup(), v.sup(), 0.0),
          "priv_vec: an interval vector is itself");
    const Interval M =
        Interval::matrix(test::matrix({0, 1, 2, 3}, 2, 2), test::matrix({1, 2, 3, 4}, 2, 2));
    check(test::close(priv_vec(M).inf(), Tensor::from_data({0.0, 2.0, 1.0, 3.0}, {4}), 0.0),
          "priv_vec: a matrix by columns");
    return test::finish("interval_matrix volume");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
