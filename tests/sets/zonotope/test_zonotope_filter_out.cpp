// test_zonotope_filter_out - Zonotope::filter_out: the list without the contained cells

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/filterOut.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::vec;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        const Tensor I2({{1.0, 0.0}, {0.0, 1.0}});
        const Zonotope big(vec({0.0, 0.0}), I2 * 2.0), small(vec({0.5, 0.0}), I2),
            away(vec({10.0, 0.0}), I2);
        const std::vector<int64_t> kept = Zonotope::filter_out({small, big, away});
        check(kept == std::vector<int64_t>{1, 2}, b + ": the cell inside another is dropped");
        check(Zonotope::filter_out({big, away}) == std::vector<int64_t>{0, 1},
              b + ": disjoint cells stay");
        // CORALean Zonotope.filterOut_pair: CORA's criterion drops both of two equal cells
        check(Zonotope::filter_out({big, big}) == std::vector<int64_t>{0},
              b + ": of two equal cells one stays");
        check(Zonotope::filter_out({small}) == std::vector<int64_t>{0}, b + ": one cell stays");
    });
    const Zonotope Z(vec({0.0}), Tensor({{1.0}}));
    // wrong input is refused; the same call works with the checks off
    check(test::raises([] { Zonotope::filter_out({}); }, Error::wrong_value),
          "filter_out: no cell");
    check(test::raises(
              [&] { Zonotope::filter_out({Z, Zonotope(vec({0.0, 0.0}), Tensor::zeros({0, 2}))}); },
              Error::wrong_value),
          "filter_out: cells of another dimension");
    ChecksScope off(false);
    check(Zonotope::filter_out({Z}).size() == 1, "filter_out: the same with the checks off");
    return test::finish("zonotope filter_out");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
