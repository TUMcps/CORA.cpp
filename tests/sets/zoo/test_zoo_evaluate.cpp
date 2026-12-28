// test_zoo_evaluate - Zoo evaluate: expressions against their values

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA applies a function handle to the zoo objects directly

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/zoo/zoo.h"
#include "testing.h"
#include "zoo_testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using namespace cora::tensor;


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(4);
        const Expr x = Expr::var(0), y = Expr::var(1);
        // the arithmetic, the functions and the powers, with a shared subtree
        const Expr s = x * y;
        const std::vector<Expr> cases = {sin(x) * (x + 1.0) - y,
                                         exp(x) / (y + 3.0),
                                         pow(x, 3) - s + s * s,
                                         log(y + 4.0) - (-cos(x)),
                                         sqrt(x + 3.0) + pow(y + 3.0, 1.5),
                                         asinh(x) + pow(y + 4.0, -2)};
        for (const Expr &f : cases) {
            check(test::zoo_encloses(
                      rng, [&](const std::vector<Zoo> &v) { return Zoo::evaluate(f, v); },
                      [&](const std::vector<double> &v) { return f.eval(v); }, {-0.7, 0.1},
                      {0.2, 0.5}),
                  b + ": the range encloses");
        }
    });
    check(test::raises([] { Zoo::evaluate(Expr::var(0), {}); }, Error::wrong_value),
          "refused: no zoo");
    ChecksScope off(false);
    check(close(test::zoo_hi(Zoo::evaluate(Expr::var(0) + 1.0, test::zoos({1}, {3}, {"interval"}))),
                4.0),
          "valid with checks off");
    return test::finish("zoo evaluate");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
