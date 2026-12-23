// test_lean_nn_trig_lines - the lines of sin and cos against the CORALean oracle
//
// Bit for bit against nnLayer.relaxation (CORALean's trigRelaxation) on narrow intervals and on
// intervals of many periods.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/trig_lines

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/global/tensor/tensor.h"
#include "nn/neural_network/private/priv_layers.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("nnLayer.relaxation")) {
        return 0;
    }
    oracle::run("nnLayer.relaxation", [&](oracle::Random &rnd) {
        for (const int64_t n : {1, 6, 40}) {
            // narrow and wide intervals, then up to many periods
            for (const double width : {1e-6, 0.3, 3.0, 40.0}) {
                const Tensor l = rnd.matrix(n, 1) * 10.0, u = l + rnd.matrix(n, 1).abs() * width;
                for (const bool cosine : {false, true}) {
                    const PrivLine line = priv_trig_line(l, u, cosine);
                    const lean::NnLine ref = lean::relaxation(cosine ? "cos" : "sin", l, u);
                    const std::string name = cosine ? "cos" : "sin";
                    oracle::check(name + " slope", line.slope, ref.slope);
                    oracle::check(name + " offset", line.offset, ref.offset);
                    oracle::check(name + " radius", line.radius, ref.error);
                }
            }
        }
    });
    return test::finish("lean nn trig lines");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
