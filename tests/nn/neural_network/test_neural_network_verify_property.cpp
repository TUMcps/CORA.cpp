// test_neural_network_verify_property - verify's verdicts against ground truth on random instances
//
// 36 random networks (2 or 3 inputs, one or two hidden layers of 4 to 8 ReLU, sigmoid or tanh
// neurons, fixed seeds), each with an unsafe set of one halfspace, of one halfspace below every
// sampled output, or of two polytopes of two rows. The ground truth of an instance is independent
// of verify: dense samples (a grid and uniform points) that land in the unsafe set prove "sat", and
// interval bounds on a grid of cells that exclude every polytope from every cell prove "unsat". On
// every strategy (the zonotope bounding with PGD, in float32 and float64; CORA's conzonotope with
// zonotack and with the naive refinement; Phase 2's slopes, backward bound and dual certificate;
// crown-bab; relu-bab), the properties: a "sat" witness lies in the input interval and its float64
// output lies in the unsafe set, an "unsat" is contradicted by no sample, no verdict contradicts
// the certificate, no two strategies disagree, the verdict and the witness repeat under the same
// seed, and most instances are decided.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Lukas Koller, Tobias Ladner
// CORA: nn/@neuralNetwork/verify.m
// PROPERTY: nn/@neuralNetwork/verify.m
// PROPERTY: coracpp/neuralNetwork/verify_bounding
// PROPERTY: coracpp/neuralNetwork/crown_bounds
// PROPERTY: coracpp/neuralNetwork/crown_bab
// PROPERTY: coracpp/neuralNetwork/verify_dual_bound
// PROPERTY: coracpp/neuralNetwork/verify_relu_bab
// PROPERTY: coracpp/neuralNetwork/verify_zonotope_bounding
// PROPERTY: coracpp/neuralNetwork/verify_split_heuristics
// PROPERTY: coracpp/neuralNetwork/verify_problem
// PROPERTY: coracpp/neuralNetwork/verify_loop

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kInstances = 36;
constexpr int64_t kSamples = 20000;
constexpr double kTimeout = 5.0;

using Vec = std::vector<double>;

/// A random instance: the network, its layers on the host, the property and its ground truth.
struct Instance {
    std::optional<NeuralNetwork> net; ///< set by aux_instance
    std::vector<Vec> W, b;
    std::vector<int64_t> sizes;
    Activation act;
    NnProperty property;
    Vec A, bb; ///< (P, K, m) and (P, K) on the host
    int64_t P = 0, K = 0, n = 0, m = 0;
    std::string truth = "unknown"; ///< "sat" (a sample), "unsat" (the cell bounds) or "unknown"
};

/// The activation of a value.
double aux_act(Activation a, double v) {
    if (a == Activation::relu) {
        return std::max(v, 0.0);
    }
    if (a == Activation::sigmoid) {
        return 1.0 / (1.0 + std::exp(-v));
    }
    if (a == Activation::tanh) {
        return std::tanh(v);
    }
    return v;
}

/// True if the output y (m) lies in some polytope of the instance.
bool aux_unsafe(const Instance &in, const double *y) {
    for (int64_t p = 0; p < in.P; ++p) {
        // a polytope holds y if all its rows do
        bool inside = true;
        for (int64_t k = 0; k < in.K && inside; ++k) {
            double s = 0.0;
            for (int64_t j = 0; j < in.m; ++j) {
                s += in.A[std::size_t((p * in.K + k) * in.m + j)] * y[j];
            }
            inside = s <= in.bb[std::size_t(p * in.K + k)];
        }
        if (inside) {
            return true;
        }
    }
    return false;
}

/// The interval bounds of the output over the cell [lo, hi], widened for the rounding.
std::pair<Vec, Vec> aux_ibp(const Instance &in, Vec lo, Vec hi) {
    // each layer's interval by the center and radius of the last one
    for (std::size_t L = 0; L < in.W.size(); ++L) {
        const int64_t rows = in.sizes[L + 1], cols = in.sizes[L];
        Vec nlo(std::size_t(rows), 0.0), nhi(std::size_t(rows), 0.0);
        for (int64_t i = 0; i < rows; ++i) {
            double c = in.b[L][std::size_t(i)], r = 0.0;
            for (int64_t j = 0; j < cols; ++j) {
                const double w = in.W[L][std::size_t(i * cols + j)];
                c += w * 0.5 * (lo[std::size_t(j)] + hi[std::size_t(j)]);
                r += std::abs(w) * 0.5 * (hi[std::size_t(j)] - lo[std::size_t(j)]);
            }
            r += 1e-12 * (std::abs(c) + r + 1.0);
            const Activation a = L + 1 < in.W.size() ? in.act : Activation::identity;
            nlo[std::size_t(i)] = aux_act(a, c - r) - 1e-12;
            nhi[std::size_t(i)] = aux_act(a, c + r) + 1e-12;
        }
        lo = nlo;
        hi = nhi;
    }
    return {lo, hi};
}

/// True if the interval bounds of every cell of a grid exclude every polytope (a certificate).
bool aux_certified(const Instance &in) {
    const int64_t per = in.n == 2 ? 64 : 16, cells = in.n == 2 ? per * per : per * per * per;
    const Vec plo = in.property.lo.data(), phi = in.property.hi.data();
    for (int64_t c = 0; c < cells; ++c) {
        // the interval of cell c
        Vec lo(std::size_t(in.n)), hi(std::size_t(in.n));
        int64_t rest = c;
        for (int64_t d = 0; d < in.n; ++d, rest /= per) {
            const double w = (phi[std::size_t(d)] - plo[std::size_t(d)]) / double(per);
            lo[std::size_t(d)] = plo[std::size_t(d)] + w * double(rest % per);
            hi[std::size_t(d)] =
                (rest % per) + 1 == per ? phi[std::size_t(d)] : lo[std::size_t(d)] + w;
        }
        // the cell excludes a polytope if the least of a row is above 0
        const auto [ylo, yhi] = aux_ibp(in, lo, hi);
        for (int64_t p = 0; p < in.P; ++p) {
            bool excluded = false;
            for (int64_t k = 0; k < in.K && !excluded; ++k) {
                // the least of a y - b over the output interval
                double s = -in.bb[std::size_t(p * in.K + k)];
                for (int64_t j = 0; j < in.m; ++j) {
                    const double a = in.A[std::size_t((p * in.K + k) * in.m + j)];
                    s += a > 0 ? a * ylo[std::size_t(j)] : a * yhi[std::size_t(j)];
                }
                excluded = s > 1e-9;
            }
            if (!excluded) {
                return false;
            }
        }
    }
    return true;
}

/// The dense samples of the input interval: a grid and uniform points (S, n).
Tensor aux_samples(const Instance &in, Rng &rng) {
    const Vec plo = in.property.lo.data(), phi = in.property.hi.data();
    const int64_t per = in.n == 2 ? 101 : 21;
    const int64_t grid = in.n == 2 ? per * per : per * per * per;
    Vec x(std::size_t((grid + kSamples) * in.n));
    // the grid's points
    for (int64_t g = 0; g < grid; ++g) {
        int64_t rest = g;
        for (int64_t d = 0; d < in.n; ++d, rest /= per) {
            x[std::size_t(g * in.n + d)] =
                plo[std::size_t(d)] +
                (phi[std::size_t(d)] - plo[std::size_t(d)]) * double(rest % per) / double(per - 1);
        }
    }
    // the uniform points
    Vec u(std::size_t(kSamples * in.n));
    rng.uniform(u.data(), u.size(), 0.0, 1.0);
    for (int64_t s = 0; s < kSamples; ++s) {
        for (int64_t d = 0; d < in.n; ++d) {
            x[std::size_t((grid + s) * in.n + d)] =
                plo[std::size_t(d)] +
                (phi[std::size_t(d)] - plo[std::size_t(d)]) * u[std::size_t(s * in.n + d)];
        }
    }
    return Tensor::from_data(x, {grid + kSamples, in.n});
}

/// The q-quantile of the values a . y over the outputs y (S, m).
double aux_quantile(const Vec &y, int64_t m, const Vec &a, double q) {
    const std::size_t S = y.size() / std::size_t(m);
    Vec v(S, 0.0);
    for (std::size_t s = 0; s < S; ++s) {
        for (int64_t j = 0; j < m; ++j) {
            v[s] += a[std::size_t(j)] * y[s * std::size_t(m) + std::size_t(j)];
        }
    }
    const std::size_t at = std::min(S - 1, std::size_t(q * double(S)));
    std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(at), v.end());
    return v[at];
}

/// The instance of a seed drawn from rng, its ground truth by samples and the cell bounds.
Instance aux_instance(int seed, Rng &rng) {
    Instance in;
    const Activation acts[3] = {Activation::relu, Activation::sigmoid, Activation::tanh};
    in.act = acts[seed % 3];
    in.n = seed % 4 == 3 ? 3 : 2;
    in.m = seed % 5 == 4 ? 3 : 2;
    Vec h(2);
    rng.uniform(h.data(), 2, 4.0, 9.0);
    in.sizes = {in.n, int64_t(h[0])};
    if (seed % 2 == 0) {
        in.sizes.push_back(int64_t(h[1]));
    }
    in.sizes.push_back(in.m);
    // the layers, float32 weights as an ONNX network has
    std::vector<Layer> layers;
    std::vector<Activation> activations;
    for (std::size_t i = 0; i + 1 < in.sizes.size(); ++i) {
        Vec W(std::size_t(in.sizes[i + 1] * in.sizes[i])), b(std::size_t(in.sizes[i + 1]));
        rng.normal(W.data(), W.size(), 1.5 / std::sqrt(double(in.sizes[i])));
        rng.normal(b.data(), b.size(), 0.5);
        // float32 weights, as an ONNX network has
        for (double &w : W) {
            w = double(float(w));
        }
        for (double &v : b) {
            v = double(float(v));
        }
        layers.push_back({Tensor::from_data(W, {in.sizes[i + 1], in.sizes[i]}),
                          Tensor::from_data(b, {in.sizes[i + 1]})});
        activations.push_back(i + 2 < in.sizes.size() ? in.act : Activation::identity);
        in.W.push_back(W);
        in.b.push_back(b);
    }
    in.net.emplace(cora::nn::detail::Pairs{}, layers, activations);
    // the input interval: a random center and radius
    Vec c(std::size_t(in.n)), r(std::size_t(in.n));
    rng.uniform(c.data(), c.size(), -0.5, 0.5);
    rng.uniform(r.data(), r.size(), 0.3, 1.0);
    Vec lo(std::size_t(in.n)), hi(std::size_t(in.n));
    for (std::size_t d = 0; d < lo.size(); ++d) {
        lo[d] = double(float(c[d] - r[d]));
        hi[d] = double(float(c[d] + r[d]));
    }
    in.property.lo = Tensor::from_data(lo, {1, in.n});
    in.property.hi = Tensor::from_data(hi, {1, in.n});
    // the outputs of the dense samples
    const Tensor xs = aux_samples(in, rng);
    const Vec ys = in.net->evaluate(xs).data();
    // the unsafe set of the kind: a low quantile, below every sample, or two polytopes of two rows
    const int kind = (seed / 3) % 3;
    in.P = kind == 2 ? 2 : 1;
    in.K = kind == 2 ? 2 : 1;
    in.A.assign(std::size_t(in.P * in.K * in.m), 0.0);
    in.bb.assign(std::size_t(in.P * in.K), 0.0);
    for (int64_t row = 0; row < in.P * in.K; ++row) {
        Vec a(std::size_t(in.m));
        rng.normal(a.data(), a.size(), 1.0);
        for (int64_t j = 0; j < in.m; ++j) {
            in.A[std::size_t(row * in.m + j)] = a[std::size_t(j)];
        }
        // a random row, its threshold by the kind
        double t = 0.0;
        if (kind == 0) {
            t = aux_quantile(ys, in.m, a, seed % 2 == 0 ? 0.003 : 0.03);
        }
        if (kind == 1) {
            const double lo0 = aux_quantile(ys, in.m, a, 0.0), hi0 = aux_quantile(ys, in.m, a, 1.0);
            t = lo0 - 0.05 * (hi0 - lo0);
        }
        if (kind == 2) {
            t = aux_quantile(ys, in.m, a, 0.15);
        }
        in.bb[std::size_t(row)] = t;
    }
    // the polytopes, all of case 0
    in.property.A = Tensor::from_data(in.A, {in.P, in.K, in.m});
    in.property.b = Tensor::from_data(in.bb, {in.P, in.K});
    in.property.poly_case.assign(std::size_t(in.P), 0);
    // the ground truth
    const std::size_t S = ys.size() / std::size_t(in.m);
    for (std::size_t s = 0; s < S && in.truth == "unknown"; ++s) {
        if (aux_unsafe(in, &ys[s * std::size_t(in.m)])) {
            in.truth = "sat";
        }
    }
    if (in.truth == "unknown" && aux_certified(in)) {
        in.truth = "unsat";
    }
    return in;
}

/// The strategies: a name and its options.
std::vector<std::pair<std::string, NnVerifyOptions>> aux_strategies() {
    std::vector<std::pair<std::string, NnVerifyOptions>> s;
    s.emplace_back("zonotope+pgd", NnVerifyOptions{});
    NnVerifyOptions f64;
    f64.dtype = DType::float64;
    s.emplace_back("zonotope+pgd float64", f64);
    s.emplace_back("conzonotope+zonotack", cora_vnncomp_options("property"));
    // CORA's verify, and with the naive refinement
    NnVerifyOptions naive = cora_vnncomp_options("property");
    naive.refinement_method = "naive";
    s.emplace_back("conzonotope naive", naive);
    NnVerifyOptions phase2 = vnncomp_options("property");
    phase2.backward_bound = true;
    phase2.dual_certificate = true;
    phase2.num_relu_constraints = 8;
    s.emplace_back("phase 2", phase2);
    // the slopes of the zonotope's lines, as for acasxu
    NnVerifyOptions slopes = vnncomp_options("property");
    slopes.alpha_method = "zonotope";
    s.emplace_back("zonotope slopes", slopes);
    // the ReLU-split branch and bounds
    NnVerifyOptions crown = vnncomp_options("property");
    crown.refinement_method = "crown-bab";
    s.emplace_back("crown-bab", crown);
    NnVerifyOptions relu = vnncomp_options("property");
    relu.refinement_method = "relu-bab";
    s.emplace_back("relu-bab", relu);
    return s;
}

/// The checks of one verdict r of the instance; true if it decided.
bool aux_check(const Instance &in, const std::string &what, const NnVerifyResult &r) {
    check(r.status == "sat" || r.status == "unsat" || r.status == "unknown", what + ": a verdict");
    if (r.status == "sat") {
        // the witness: in the input interval, and its float64 output in the unsafe set
        const Vec lo = in.property.lo.data(), hi = in.property.hi.data();
        bool inside = r.x.size() == std::size_t(in.n);
        for (std::size_t d = 0; inside && d < r.x.size(); ++d) {
            inside = r.x[d] >= lo[d] && r.x[d] <= hi[d];
        }
        check(inside, what + ": the witness lies in the input interval");
        if (inside) {
            const Vec y = in.net->evaluate(Tensor::from_data(r.x, {1, in.n})).data();
            check(aux_unsafe(in, y.data()), what + ": the witness's float64 output is unsafe");
        }
        check(in.truth != "unsat", what + ": sat, but the cell bounds certify unsat");
    }
    if (r.status == "unsat") {
        check(in.truth != "sat", what + ": unsat, but a sample is unsafe");
    }
    return r.status != "unknown";
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const auto strategies = aux_strategies();
    Rng rng(7000);
    int decided = 0, known = 0, truths[3] = {0, 0, 0};
    for (int seed = 0; seed < kInstances; ++seed) {
        const Instance in = aux_instance(seed, rng);
        ++truths[in.truth == "sat" ? 0 : in.truth == "unsat" ? 1 : 2];
        // every strategy's verdict and its checks
        bool sat = false, unsat = false;
        for (const auto &[name, options] : strategies) {
            const std::string what = "instance " + std::to_string(seed) + " " + name;
            const NnVerifyResult r = in.net->verify(in.property, kTimeout, options);
            const bool d = aux_check(in, what, r);
            if (in.truth != "unknown") {
                ++known;
                decided += d ? 1 : 0;
            }
            sat = sat || r.status == "sat";
            unsat = unsat || r.status == "unsat";
        }
        check(!(sat && unsat), "instance " + std::to_string(seed) + ": the strategies agree");
        // the same seed, the same verdict and witness
        const NnVerifyResult a = in.net->verify(in.property, kTimeout, strategies[0].second),
                             b = in.net->verify(in.property, kTimeout, strategies[0].second);
        check(a.status == b.status && a.x == b.x,
              "instance " + std::to_string(seed) + ": verify repeats under its seed");
    }
    std::cout << "truth: " << truths[0] << " sat, " << truths[1] << " unsat, " << truths[2]
              << " open; decided " << decided << " of " << known << " runs of known truth\n";
    check(truths[0] > 0 && truths[1] > 0, "the instances have both truths");
    check(decided * 10 >= known * 9, "verify decides at least 90% of the runs of known truth");
    return test::finish("neuralNetwork verify property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
