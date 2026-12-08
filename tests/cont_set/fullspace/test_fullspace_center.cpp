// test_fullspace_center - fullspace center: the origin

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@fullspace/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/fullspace/fullspace.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void center_is_the_origin(const std::string &b) {
    const Tensor c = Fullspace(3).center();
    check(c.shape() == std::vector<int64_t>({3}) && c.data() == std::vector<double>(3, 0.0),
          b + ": the origin of R^3 as a point");
    check(Fullspace(0).center().shape() == std::vector<int64_t>({0}),
          b + ": the empty vector in R^0 (CORA: NaN)");
}

/// center has no input to refuse; with the checks off the answer is the same.
void checks_and_their_switch() {
    ChecksScope off(false);
    check(Fullspace(2).center().numel() == 2, "center: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(center_is_the_origin);
    checks_and_their_switch();
    return test::finish("fullspace center");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
