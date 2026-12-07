// test_interval_infimum_matrix - Interval infimum: the lower bound matrix

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: matrixSet/@intervalMatrix/infimum.m
// PROPERTY: matrixSet/@intervalMatrix/infimum.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/interval/interval_matrix_testing.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void infimum_of_the_example(const std::string &b) {
    check(close(test::example().infimum(), std::vector<double>{1, -1, 0, 2}),
          b + ": the lower bound");
}

/// The infimum is a member below every other one; a batch is per member.
void infimum_is_the_smallest_member(const std::string &b) {
    Rng rng(6);
    const Interval A = test::random_matrix(rng, 3, 1.0);
    check(A.contains(A.infimum(), 0.0), b + ": the infimum is a member");
    bool below = true;
    for (int trial = 0; trial < 20; ++trial) {
        below = below && A.infimum().less_equal(test::member(A, rng)).min().item() != 0;
    }
    check(below, b + ": below every member");
    const Interval T = test::random_matrix(rng, 2, 1.0);
    const Interval batch = Interval::stack({T, test::example()});
    check(close(batch.infimum().slice(0, 1, 2).reshape({2, 2}), test::example().infimum()),
          b + ": batch");
}

/// infimum has no input to refuse; with the checks off the result is the same.
void checks_and_their_switch() {
    const Tensor on = test::example().infimum();
    ChecksScope off(false);
    check(close(test::example().infimum(), on, 0), "infimum: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend_and_lean([](const std::string &b) {
        infimum_of_the_example(b);
        infimum_is_the_smallest_member(b);
    });
    checks_and_their_switch();
    return test::finish("interval_matrix infimum");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
