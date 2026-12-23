// test_layer_windows - a convolution and a gather on windows against the whole layer
//
// Random convolutions: the windows of random output pixels give the rows of the whole convolution
// at those pixels; a gather per window picks the inputs of each window.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/neuralNetwork/conv_windows

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/layer/linear/conv2d.h"
#include "nn/layer/private/priv_windows.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// 2 x 2 convolutions of a 2 x 4 x 4 input by three kernels: two windows of two output pixels.
void windows_give_the_rows_of_the_whole(const std::string &b) {
    Rng rng(37);
    const int64_t Hi = 4, Ho = 3, cin = 2, cout = 3, m_out = 2, m_in = 8;
    bool same = true;
    for (int trial = 0; trial < 20; ++trial) {
        const Layer conv = Conv2d(Tensor::from_data(rng.uniform(24, -1.0, 1.0), {cout, cin, 2, 2}),
                                  Tensor::zeros({cout * Ho * Ho}), {cin, Hi, Hi}, Conv2dOptions{});
        const std::vector<double> x = rng.uniform(std::size_t(cin * Hi * Hi), -1.0, 1.0);
        const std::vector<double> y = conv.rows(Tensor::from_data(x, {1, cin * Hi * Hi})).data();
        // two windows of two random output pixels each, with the sorted pixels they read
        std::vector<int64_t> out_pixels, in_pixels;
        for (int w = 0; w < 2; ++w) {
            std::set<int64_t> reads;
            for (int s = 0; s < m_out; ++s) {
                const int64_t o = int64_t(rng.uniform(0.0, double(Ho * Ho) - 1e-9));
                out_pixels.push_back(o);
                const int64_t r = o / Ho, c = o % Ho;
                reads.insert({r * Hi + c, r * Hi + c + 1, (r + 1) * Hi + c, (r + 1) * Hi + c + 1});
            }
            in_pixels.insert(in_pixels.end(), reads.begin(), reads.end());
            in_pixels.resize(std::size_t((w + 1) * m_in), -1);
        }
        const Layer windows = priv_conv_windows(conv, out_pixels, m_out, in_pixels, m_in);
        // each window's input pixels, channel-major
        std::vector<double> cut(std::size_t(2 * cin * m_in), 0.0);
        for (int64_t w = 0; w < 2; ++w) {
            for (int64_t ch = 0; ch < cin; ++ch) {
                for (int64_t t = 0; t < m_in; ++t) {
                    const int64_t p = in_pixels[std::size_t(w * m_in + t)];
                    if (p >= 0) {
                        cut[std::size_t((w * cin + ch) * m_in + t)] =
                            x[std::size_t(ch * Hi * Hi + p)];
                    }
                }
            }
        }
        const std::vector<double> z = windows.rows(Tensor::from_data(cut, {2, cin * m_in})).data();
        for (int64_t w = 0; w < 2; ++w) {
            for (int64_t ch = 0; ch < cout; ++ch) {
                for (int64_t s = 0; s < m_out; ++s) {
                    const int64_t o = out_pixels[std::size_t(w * m_out + s)];
                    same = same && std::abs(z[std::size_t((w * cout + ch) * m_out + s)] -
                                            y[std::size_t(ch * Ho * Ho + o)]) <= 1e-12;
                }
            }
        }
    }
    check(same, b + ": the windows give the rows of the whole convolution");
}

/// Random indices, -1 among them: each window's outputs are its inputs at the indices, else 0.
void gathers_pick_the_inputs(const std::string &b) {
    Rng rng(41);
    bool same = true;
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<int64_t> index;
        index.reserve(3 * 4);
        for (int e = 0; e < 3 * 4; ++e) {
            index.push_back(int64_t(std::floor(rng.uniform(-1.0, 5.0 - 1e-9))));
        }
        const std::vector<double> x = rng.uniform(15, -1.0, 1.0);
        const Layer gather = priv_gather_windows(index, 4, 5, Tensor::zeros({1}));
        const std::vector<double> y = gather.rows(Tensor::from_data(x, {3, 5})).data();
        for (std::size_t e = 0; e < index.size(); ++e) {
            const double expected =
                index[e] < 0 ? 0.0 : x[std::size_t(int64_t(e / 4) * 5 + index[e])];
            same = same && y[e] == expected;
        }
    }
    check(same, b + ": a gather per window picks its inputs");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        windows_give_the_rows_of_the_whole(b);
        gathers_pick_the_inputs(b);
    });
    return test::finish("conv windows");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
