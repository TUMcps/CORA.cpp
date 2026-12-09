// test_taylm_interval - Taylm interval: the range with the monomial bounds

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper
// CORA: contSet/@taylm/interval.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/taylm/taylm.h"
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


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        // x = a on [-1, 1]: a - a^2 is bounded termwise, [-1, 1] + [-1, 0] = [-2, 1]
        const std::vector<Taylm> a = Taylm::from_interval(Interval(vec({-1.0}), vec({1.0})));
        const Taylm f = a[0].minus(a[0].times(a[0]));
        check(close(f.bounds()[0], -2.0) && close(f.bounds()[1], 1.0),
              b + ": the monomial bounds do not cancel");
        const Interval I = f.interval();
        check(I.inf().shape() == std::vector<int64_t>({1}) && close(I.sup(), {1.0}),
              b + ": an interval of one dimension");
    });
    ChecksScope off(false);
    check(close(Taylm::constant(2.0, 1).interval().inf(), {2.0}), "interval: checks off");
    return test::finish("taylm interval");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
