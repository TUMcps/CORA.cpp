// test_con_zonotope_lift - ConZonotope::lift: the states at given positions

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contSet/@conZonotope/lift_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/global/error.h"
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

/// Hand-computed: state i goes to position dims[i] (CORA's lift_ would put (2,3,1) there).
void lift_known(const std::string &b) {
    const ConZonotope a(vec({1.0, 2.0, 3.0}), Tensor({{1.0, 2.0, 3.0}}), Tensor({{1.0}}),
                        vec({0.5}));
    const ConZonotope r = a.lift(3, {1, 2, 0});
    check(close(r.c().expand_dims(-1), {3, 1, 2}, 0) &&
              close(r.generators().matrix_transpose(), {3, 1, 2}, 0),
          b + ": state i at position dims[i]");
    check(close(r.A(), a.A(), 0), b + ": the constraints stay");
    check(Set(a).get().lift(3, std::vector<int64_t>{1, 2, 0}).as<ConZonotope>().c().data() ==
              r.c().data(),
          b + ": through the set interface");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(lift_known);
    const ConZonotope a(vec({1.0, 2.0}), Tensor({{1.0, 2.0}}));
    check(test::raises([&] { a.lift(3, {0, 1}); }, Error::not_defined), "lift: new dimensions");
    check(test::raises([&] { a.lift(2, {1, 1}); }, Error::wrong_value), "lift: a position twice");
    check(test::raises([&] { a.lift(2, {0, 5}); }, Error::wrong_value), "lift: a position outside");
    ChecksScope off(false);
    check(a.lift(2, {1, 0}).dim() == 2, "lift: the same with the checks off");
    return test::finish("con_zonotope lift");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
