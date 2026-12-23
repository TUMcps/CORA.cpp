// test_lean_tensor - lean::Tensor, Interval and Zonotope: the exact crossing and the dtype rules
//
// The parts that need no oracle run always; with CORACPP_ORACLE set, round_to and the zonotope
// operations are checked against the oracle too.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

using namespace cora;
using test::throws;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

static cora::Json matrix(int64_t rows, int64_t cols, const std::vector<std::string> &values) {
    cora::Json j = cora::Json::object(), data = cora::Json::array();
    for (const std::string &v : values) {
        data.push(v);
    }
    j.set("rows", rows).set("cols", cols).set("data", data);
    return j;
}


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        const lean::DTypeScope binary64("binary64");

        // a double crosses exactly in both directions
        const Tensor x({{0.1, -2.5}, {1e-300, 3.0}});
        test::check(test::close(lean::Tensor::from(x).gather(), x, 0), "gather(from(x)) == x");

        // a value that is not a double is not gathered
        const lean::Tensor wide =
            lean::Tensor::from_json("dyadic:60", matrix(1, 1, {"9007199254740993*2^0"}));
        test::check(throws([&] { wide.gather(); }), "a 54-bit value throws");
        // subnormal values cross exactly, one that would lose a bit is refused
        const Tensor tiny({{0x1p-1022}, {-0x1.8p-1070}, {0x1p-1074}});
        test::check(test::close(lean::Tensor::from(tiny).gather(), tiny, 0), "subnormal values");
        test::check(throws([] { lean::Tensor::decode("3*2^-1075"); }), "a lost bit throws");
        test::check(throws([] { lean::Tensor::decode("1*2^-1080"); }), "an underflow throws");
        test::check(throws([] { lean::Tensor::decode("1*2^1024"); }), "an overflow throws");
        const lean::Tensor fine = lean::Tensor::from_json("dyadic:8", matrix(1, 1, {"3*2^-2"}));
        test::check(test::close(fine.gather(), std::vector<double>{0.75}, 0),
                    "an exact dyadic gathers");

        // a fixedpoint decimal gathers only if it is also a double
        const lean::Tensor half =
            lean::Tensor::from_json("fixedpoint:2", matrix(1, 1, {"5*10^-1"}));
        const lean::Tensor cent =
            lean::Tensor::from_json("fixedpoint:2", matrix(1, 1, {"1*10^-2"}));
        test::check(test::close(half.gather(), std::vector<double>{0.5}, 0), "5*10^-1 is 0.5");
        test::check(throws([&] { cent.gather(); }), "0.01 is no double");

        // NaN and a batch do not enter
        test::check(throws([] { lean::Tensor::from(Tensor({{std::nan("")}})); }), "NaN throws");
        test::check(throws([] { lean::Tensor::from(Tensor::zeros({2, 2, 2})); }), "a batch throws");

        // unknown dtypes and rounding modes are errors
        test::check(throws([] { const lean::DTypeScope s("float16"); }), "an unknown dtype throws");
        test::check(throws([&] { fine.round_to("binary64", "sideways"); }),
                    "an unknown mode throws");

        // two dtypes do not mix
        const lean::Tensor a = lean::Tensor::from(Tensor({{1.0}, {2.0}}));
        const lean::Interval box(a, a);
        const lean::Interval dyadic(fine, fine);
        test::check(throws([&] { lean::Zonotope(a, a, dyadic); }),
                    "a zonotope of mixed dtypes throws");
        test::check(throws([&] { lean::Zonotope(a, a, box).plus(dyadic); }),
                    "plus of mixed throws");
        test::check(throws([&] { lean::Zonotope(a, a, box).reduce(1, "pca"); }), "unknown method");

        if (!test::oracle::available()) {
            return;
        }

        // round_to: 0.1 into dyadic:3 (3 significand bits: 0.09375); the error encloses x - value
        const lean::Tensor tenth = lean::Tensor::from(Tensor({{0.1}}));
        const auto [value, error] = tenth.round_to("dyadic:3");
        const auto [inf, sup] = error.gather();
        test::check(test::close(value.gather(), std::vector<double>{0.09375}, 0),
                    "0.1 rounds to 3*2^-5");
        const double gap = 0.1 - 0.09375;
        test::check(inf.data()[0] <= gap && gap <= sup.data()[0], "the error encloses");

        // the zonotope operations enclose the exact result
        const lean::Zonotope Z(Tensor({{1.0}, {0.0}}), Tensor({{0.5, 0.0}, {0.0, 0.25}}));
        const lean::Zonotope Zm =
            Z.linear_map(lean::Tensor::from(Tensor({{0.1, 0.0}, {0.0, 0.1}})));
        const auto [nominal, err] = Zm.gather();
        test::check(
            test::close(nominal.center().expand_dims(-1), std::vector<double>{0.1, 0.0}, 1e-15),
            "nominal center");
        test::check(err.inf().data()[0] <= 0 && err.sup().data()[0] >= 0,
                    "the error interval contains 0");

        // rounding a zonotope into a coarser dtype keeps the exact set inside: [-0.2, 0.4] here
        const lean::Zonotope W(Tensor({{0.1}}), Tensor({{0.3}}));
        for (const std::string mode : {"nearest", "down", "up"}) {
            const auto [lo, hi] = W.round_to("dyadic:4", mode).interval().gather();
            test::check(lo.data()[0] <= 0.1 - 0.3 && hi.data()[0] >= 0.1 + 0.3, "roundTo " + mode);
        }

        // the enclosure folds the error interval into generators: its own error interval is empty
        const auto [fold, none] = Zm.enclosure().gather();
        test::check(none.inf().data()[0] == 0 && none.sup().data()[0] == 0,
                    "enclosure has no error");

        // fixedpoint values are decimals: 0.25 is fixedpoint:2, 0.125 needs three digits
        {
            const lean::DTypeScope fixedpoint("fixedpoint:2");
            const cora::Tensor quarter = lean::Tensor::from(Tensor({{0.25}})).gather();
            test::check(test::close(quarter, std::vector<double>{0.25}, 0), "0.25 round trips");
            test::check(throws([] { lean::Tensor::from(Tensor({{0.125}})); }),
                        "0.125 needs 3 digits");
        }
    });
    return test::finish("lean tensor");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
