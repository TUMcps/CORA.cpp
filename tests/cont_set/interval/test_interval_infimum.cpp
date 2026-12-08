// test_interval_infimum - interval infimum: the lower bound

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/infimum.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/settings.h"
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

void infimum_is_the_lower_bound(const std::string &b) {
    const Interval I(vec({-1.0, 0.0, 2.0}), vec({3.0, 0.5, 2.0}));
    check(close(I.infimum(), std::vector<double>{-1, 0, 2}, 0), b + ": the lower bound");
    check(close(I.infimum(), I.inf(), 0), b + ": inf");
    const Interval S = Interval::stack({I, I});
    check(S.infimum().shape() == std::vector<int64_t>({2, 3}), b + ": a batch has a batch shape");
}

/// infimum has no input to refuse; with the checks off the result is the same.
void checks_and_their_switch() {
    const Interval I(vec({-1.0, 0.0}), vec({1.0, 1.0}));
    const Tensor on = I.infimum();
    ChecksScope off(false);
    check(close(I.infimum(), on, 0), "infimum: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(infimum_is_the_lower_bound);
    checks_and_their_switch();
    return test::finish("interval infimum");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
