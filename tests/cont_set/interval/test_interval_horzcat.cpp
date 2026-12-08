// test_interval_horzcat - interval horzcat: intervals joined side by side

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@interval/horzcat.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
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

void horzcat_joins_columns(const std::string &b) {
    const Interval I1(vec({-0.5, 0.3}), vec({0.5, 0.9})), I2(vec({2.0, 3.0}), vec({2.5, 4.0}));
    const Interval H = Interval::horzcat({I1, I2, I1});
    check(H.inf().shape() == std::vector<int64_t>({2, 3}) &&
              close(H.inf(), std::vector<double>{-0.5, 2.0, -0.5, 0.3, 3.0, 0.3}) &&
              close(H.sup(), std::vector<double>{0.5, 2.5, 0.5, 0.9, 4.0, 0.9}),
          b + ": three columns side by side");
    check(close(Interval::horzcat({I1}).sup(), I1.sup()), b + ": one interval is itself");
    const Interval M = Interval::horzcat({H, I2});
    check(M.inf().shape() == std::vector<int64_t>({2, 4}), b + ": a matrix and a column");
    check(close(Interval::horzcat({I1, I2}).inf(), Interval::cat(2, {I1, I2}).inf()),
          b + ": the same as cat along 2");
    const Interval S = Interval::horzcat({Interval::stack({I1, I2}), Interval::stack({I2, I1})});
    check(S.inf().shape() == std::vector<int64_t>({2, 2, 2}), b + ": a batch member by member");
}

/// No interval, or other numbers of rows, are refused; with the checks off the result is the same.
void checks_and_their_switch() {
    const Interval I(vec({0.0, 1.0}), vec({1.0, 2.0})), J(vec({0.0}), vec({1.0}));
    check(test::raises([] { Interval::horzcat({}); }, Error::wrong_value), "horzcat: no interval");
    check(test::raises([&] { Interval::horzcat({I, J}); }, Error::dimension_mismatch),
          "horzcat: columns of 2 and 1 rows");
    const Tensor on = Interval::horzcat({I, I}).sup();
    ChecksScope off(false);
    check(close(Interval::horzcat({I, I}).sup(), on, 0), "horzcat: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(horzcat_joins_columns);
    checks_and_their_switch();
    return test::finish("interval horzcat");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
