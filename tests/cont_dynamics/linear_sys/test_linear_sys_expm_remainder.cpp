// test_linear_sys_expm_remainder - the error interval of the truncated exponential series, a public
//
// building block of reach

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/linear_sys/linear_sys.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstddef>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The interval is symmetric around 0 and shrinks with more Taylor terms.
void the_box_shrinks_with_the_terms() {
    const LinearSys sys = LinearSys(Tensor({{-1.0, 0.5}, {-0.5, -1.0}}));
    const Interval E4 = sys.expm_remainder(0.1, 4), E8 = sys.expm_remainder(0.1, 8);
    check(test::close(E4.inf() + E4.sup(), std::vector<double>(4, 0.0), 1e-15), "symmetric");
    bool smaller = true;
    const std::vector<double> w4 = E4.sup().data(), w8 = E8.sup().data();
    for (std::size_t i = 0; i < w4.size(); ++i) {
        smaller = smaller && w8[i] <= w4[i] && w8[i] >= 0;
    }
    check(smaller, "8 terms leave a smaller interval than 4");
}

/// A step size of zero and no terms are refused; the checks off give the same interval.
void checks_and_their_switch() {
    const LinearSys sys = LinearSys(Tensor({{-1.0, 0.5}, {-0.5, -1.0}}));
    check(test::raises([&] { sys.expm_remainder(0.0, 4); }, Error::wrong_value), "time_step 0");
    check(test::raises([&] { sys.expm_remainder(0.1, 0); }, Error::wrong_value), "taylor_terms 0");
    const Tensor on = sys.expm_remainder(0.1, 4).sup();
    ChecksScope off(false);
    check(test::close(sys.expm_remainder(0.1, 4).sup(), on, 0), "the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    the_box_shrinks_with_the_terms();
    checks_and_their_switch();
    return test::finish("linear_sys expm_remainder");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
