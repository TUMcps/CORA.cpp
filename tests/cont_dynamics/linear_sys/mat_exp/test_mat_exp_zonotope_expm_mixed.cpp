// test_mat_exp_zonotope_expm_mixed - the exponential of a matrix zonotope in two parts

// Authors:       Claude Sonnet 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: matrixSet/@matZonotope/expmMixed.m
// PROPERTY: matrixSet/@matZonotope/expmMixed.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/matrix_zonotope_testing.h"
#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>
#include <tuple>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The exponential of every member is in the sum of the two parts' intervals, for several orders
/// and steps; the lists have the powers of orders 1 to the intermediate order and of the rest.
void expm_mixed_encloses_the_exponentials(const std::string &b) {
    Rng rng(81);
    const Zonotope A = test::random_set(rng, 3, 2, 0.3);
    const std::vector<std::tuple<double, int, int>> cases{{1.0, 2, 8}, {0.5, 3, 9}, {2.0, 4, 10}};
    for (const auto &[r, intermediate, maximum] : cases) {
        const auto R = mat_exp::expm_mixed(A, r, intermediate, maximum);
        const Interval total = R.enclosure.interval() + R.enclosure_rest;
        bool inside = true;
        for (int trial = 0; trial < 20; ++trial) {
            inside = inside &&
                     total.contains(test::exponential(test::member(A, test::coefficients(rng, 2))),
                                    1e-12);
        }
        check(inside, b + ": exp(M) of every member is inside, r = " + std::to_string(r));
        check(int(R.powers.size()) == intermediate &&
                  int(R.powers2.size()) == maximum - intermediate,
              b + ": the lists of powers");
    }
    const auto R = mat_exp::expm_mixed(A, 1.0, 2, 6);
    // the powers start with A and the square
    check(test::same_set(R.powers[1], mat_exp::dependent_terms(A, 1.0).first, 1e-12) &&
              test::same_set(R.powers[0], A, 0),
          b + ": the powers start with A and the square");
    check(test::same_set(R.enclosure, mat_exp::dependent_terms(A, 1.0).second, 1e-12),
          b + ": the first part of the order 2 is the dependent terms");
    const auto batch = mat_exp::expm_mixed(test::batch_of(A, A), 1.0, 3, 6);
    check(test::same_set(test::batch_member(batch.enclosure, 1),
                         mat_exp::expm_mixed(A, 1.0, 3, 6).enclosure, 1e-12),
          b + ": a batch");
}

/// A non-square set, a step of 0 or less, an intermediate order below 2 and a negative maximum are
/// refused; with the checks off the same result.
void checks_and_their_switch() {
    const Zonotope A = test::example();
    check(
        test::raises(
            [&] { mat_exp::expm_mixed(test::point_set(test::matrix({1, 2, 3}, 1, 3)), 1.0, 2, 5); },
            Error::dimension_mismatch),
        "expm_mixed: a non-square set");
    check(test::raises([&] { mat_exp::expm_mixed(A, 0.0, 2, 5); }, Error::wrong_value),
          "expm_mixed: the step 0");
    check(test::raises([&] { mat_exp::expm_mixed(A, 1.0, 1, 5); }, Error::wrong_value),
          "expm_mixed: the order 1");
    check(test::raises([&] { mat_exp::expm_mixed(A, 1.0, 2, -1); }, Error::wrong_value),
          "expm_mixed: a negative maximum");
    const Tensor on = mat_exp::expm_mixed(A, 1.0, 2, 4).enclosure.center();
    ChecksScope off(false);
    check(close(mat_exp::expm_mixed(A, 1.0, 2, 4).enclosure.center(), on, 0),
          "expm_mixed: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(expm_mixed_encloses_the_exponentials);
    checks_and_their_switch();
    return test::finish("mat_zonotope expm_mixed");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
