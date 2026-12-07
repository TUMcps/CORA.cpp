// test_empty_set_center - EmptySet center: the empty matrix (n, 0)

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@emptySet/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/empty_set/empty_set.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void the_center_is_nan(const std::string &b) {
    const Tensor c = EmptySet(3).center();
    check(c.shape() == std::vector<int64_t>({3}) && std::isnan(c.data()[0]), b + ": NaN (3)");
    check(EmptySet(0).center().shape() == std::vector<int64_t>({0}), b + ": dimension 0");
}

/// center takes no input to refuse; with the checks off the result is the same. Also on lean.
void checks_and_their_switch() {
    const BackendScope lean("lean");
    check(EmptySet(2).center().shape() == std::vector<int64_t>({2}), "center: on lean");
    ChecksScope off(false);
    check(EmptySet(2).center().shape() == std::vector<int64_t>({2}),
          "center: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(the_center_is_nan);
    checks_and_their_switch();
    return test::finish("empty_set center");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
