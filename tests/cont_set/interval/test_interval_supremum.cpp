// test_interval_supremum - interval supremum: the upper bound of an interval

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/supremum.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void supremum_is_the_upper_bound(const std::string &b) {
    const Interval I(vec({-1.0, 0.0}), vec({2.0, 0.5}));
    check(close(I.supremum(), std::vector<double>{2.0, 0.5}), b + ": the upper bound");
    const Interval M = Interval::matrix(Tensor::from_data({1, 2, 3, 4}, {2, 2}),
                                        Tensor::from_data({5, 6, 7, 8}, {2, 2}));
    check(M.supremum().shape() == std::vector<int64_t>({2, 2}), b + ": a matrix keeps its shape");
    check(Interval::stack({I, I}).supremum().shape() == std::vector<int64_t>({2, 2}),
          b + ": a batch keeps its batch shape");
}

/// supremum has no input to refuse; with the checks off the result is the same.
void checks_and_their_switch() {
    const Interval I(vec({0.0, 1.0}), vec({1.0, 2.0}));
    const Tensor on = I.supremum();
    ChecksScope off(false);
    check(close(I.supremum(), on, 0), "supremum: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(supremum_is_the_upper_bound);
    checks_and_their_switch();
    return test::finish("interval supremum");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
