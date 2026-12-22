// test_neural_network_pgd_attack - the PGD and FGSM attacks of verify on random instances
//
// 24 random networks (2 or 3 inputs, one or two hidden layers of ReLU, sigmoid or tanh neurons,
// fixed seeds), each with an unsafe halfspace at a low quantile of sampled outputs (unsafe inputs
// exist) and one below every sampled output whose cell bounds prove that none exist. The attacks
// (PGD with CORA's settings, with momentum, step sizes per restart, hops and polish, targeted per
// polytope, and FGSM) run on the NnProblem through make_attack, a round at a time. Their
// properties: every candidate the attack hands to the confirm check and every counterexample lies
// in the input interval, a counterexample's float64 output lies in the unsafe set when replayed,
// the attack finds none where the cell bounds exclude the unsafe set, the same seed repeats the
// same candidates, counterexample and counts, and PGD finds a counterexample on most instances that
// have one.
//
// The attacks only suggest points, the confirm check decides. So also: no step leaves the interval
// (every iterate, read by the tests' hook), on degenerate intervals too (points, tiny and huge
// widths, fixed inputs, zero and saturated gradients); a violation planted at one corner is found;
// and the float64 confirm check of points whose violation has the size of a rounding is compared
// with the network evaluated in exact rationals: the two differ only within the rounding error.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/@neuralNetwork/computePGDAttack.m
// CORA: nn/@neuralNetwork/computeFGSMAttack.m
// PROPERTY: nn/@neuralNetwork/computePGDAttack.m
// PROPERTY: nn/@neuralNetwork/computeFGSMAttack.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "global/exact_rational.h"
#include "nn/neural_network/private/priv_verify.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kInstances = 24;
constexpr int64_t kSamples = 20000;

using Vec = std::vector<double>;

/// A random instance: the network with its host layers, the input interval and the two halfspaces.
struct Instance {
    std::optional<NeuralNetwork> net; ///< set by aux_instance
    std::vector<Vec> W, b;
    std::vector<int64_t> sizes;
    Activation act = Activation::relu;
    Vec lo, hi, a;
    double reachable = 0.0, unreachable = 0.0; ///< the thresholds: a low quantile, below all
    int64_t n = 0, m = 0;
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

/// The least of a . y over the interval bounds of the output on the cell [lo, hi], rounded down.
double aux_ibp_min(const Instance &in, Vec lo, Vec hi) {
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
            const Activation act = L + 1 < in.W.size() ? in.act : Activation::identity;
            nlo[std::size_t(i)] = aux_act(act, c - r) - 1e-12;
            nhi[std::size_t(i)] = aux_act(act, c + r) + 1e-12;
        }
        lo = nlo;
        hi = nhi;
    }
    // the least of a . y over the output interval
    double s = 0.0;
    for (int64_t j = 0; j < in.m; ++j) {
        s += in.a[std::size_t(j)] > 0 ? in.a[std::size_t(j)] * lo[std::size_t(j)]
                                      : in.a[std::size_t(j)] * hi[std::size_t(j)];
    }
    return s - 1e-9 * (std::abs(s) + 1.0);
}

/// The least of a . y over the input interval by the interval bounds of a grid of cells.
double aux_certified_min(const Instance &in) {
    const int64_t per = in.n == 2 ? 64 : 16, cells = in.n == 2 ? per * per : per * per * per;
    double least = std::numeric_limits<double>::infinity();
    for (int64_t c = 0; c < cells; ++c) {
        // the interval of cell c
        Vec lo(std::size_t(in.n)), hi(std::size_t(in.n));
        int64_t rest = c;
        for (int64_t d = 0; d < in.n; ++d, rest /= per) {
            const double w = (in.hi[std::size_t(d)] - in.lo[std::size_t(d)]) / double(per);
            lo[std::size_t(d)] = in.lo[std::size_t(d)] + w * double(rest % per);
            hi[std::size_t(d)] =
                (rest % per) + 1 == per ? in.hi[std::size_t(d)] : lo[std::size_t(d)] + w;
        }
        least = std::min(least, aux_ibp_min(in, lo, hi));
    }
    return least;
}

/// The instance of a seed: the network, the interval, the row and its two thresholds.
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
    for (std::size_t d = 0; d < c.size(); ++d) {
        in.lo.push_back(double(float(c[d] - r[d])));
        in.hi.push_back(double(float(c[d] + r[d])));
    }
    in.a.resize(std::size_t(in.m));
    rng.normal(in.a.data(), in.a.size(), 1.0);
    // the 2% quantile of a . y over uniform samples, and a threshold below the certified least
    Vec u(std::size_t(kSamples * in.n));
    rng.uniform(u.data(), u.size(), 0.0, 1.0);
    for (int64_t s = 0; s < kSamples; ++s) {
        for (int64_t d = 0; d < in.n; ++d) {
            double &v = u[std::size_t(s * in.n + d)];
            v = in.lo[std::size_t(d)] + (in.hi[std::size_t(d)] - in.lo[std::size_t(d)]) * v;
        }
    }
    const Vec y = in.net->evaluate(Tensor::from_data(u, {kSamples, in.n})).data();
    Vec v(std::size_t(kSamples), 0.0);
    for (std::size_t s = 0; s < v.size(); ++s) {
        for (int64_t j = 0; j < in.m; ++j) {
            v[s] += in.a[std::size_t(j)] * y[s * std::size_t(in.m) + std::size_t(j)];
        }
    }
    std::nth_element(v.begin(), v.begin() + kSamples / 50, v.end());
    in.reachable = v[std::size_t(kSamples / 50)];
    in.unreachable = aux_certified_min(in) - 1e-6;
    return in;
}

/// The property of the instance with the halfspace a . y <= t.
NnProperty aux_property(const Instance &in, double t) {
    NnProperty p;
    p.lo = Tensor::from_data(in.lo, {1, in.n});
    p.hi = Tensor::from_data(in.hi, {1, in.n});
    p.A = Tensor::from_data(in.a, {1, 1, in.m});
    p.b = Tensor::from_data(Vec{t}, {1, 1});
    p.poly_case = {0};
    return p;
}

/// What a run of an attack did: its result and the candidates of its confirm checks.
struct Run {
    AttackResult result;
    std::vector<Vec> candidates;
};

/// One round of the attack of the options on the instance's halfspace a . y <= t.
Run aux_run(const Instance &in, double t, const std::string &method, const NnVerifyOptions &o) {
    Run run;
    // the confirm check: the float64 output of the candidate in the halfspace
    const ConfirmFn confirm = [&](const Vec &x) -> std::optional<Vec> {
        run.candidates.push_back(x);
        const Vec y = in.net->evaluate(Tensor::from_data(x, {1, in.n})).data();
        double s = 0.0;
        for (int64_t j = 0; j < in.m; ++j) {
            s += in.a[std::size_t(j)] * y[std::size_t(j)];
        }
        if (s <= t) {
            return y;
        }
        return std::nullopt;
    };
    NnProblem problem(*in.net, aux_property(in, t), o, confirm);
    const std::unique_ptr<Attack> attack = make_attack(method, o);
    run.result = attack->run(problem, now_seconds() + 60.0, 1);
    return run;
}

/// True if x (n) lies in the input interval of the instance.
bool aux_inside(const Instance &in, const Vec &x) {
    if (x.size() != std::size_t(in.n)) {
        return false;
    }
    for (std::size_t d = 0; d < x.size(); ++d) {
        if (!(x[d] >= in.lo[d] && x[d] <= in.hi[d])) {
            return false;
        }
    }
    return true;
}

/// The checks of an attack's run on the halfspace a . y <= t; true if it found a counterexample.
bool aux_check(const Instance &in, double t, const std::string &what, const Run &run) {
    bool inside = true;
    for (const Vec &x : run.candidates) {
        inside = inside && aux_inside(in, x);
    }
    check(inside, what + ": every candidate lies in the input interval");
    if (run.result.x.empty()) {
        return false;
    }
    check(aux_inside(in, run.result.x), what + ": the counterexample lies in the input interval");
    // the replay of the counterexample
    const Vec y = in.net->evaluate(Tensor::from_data(run.result.x, {1, in.n})).data();
    double s = 0.0;
    for (int64_t j = 0; j < in.m; ++j) {
        s += in.a[std::size_t(j)] * y[std::size_t(j)];
    }
    check(s <= t, what + ": the counterexample's float64 output is unsafe");
    check(run.result.y.size() == y.size() && std::equal(y.begin(), y.end(), run.result.y.begin()),
          what + ": the counterexample's output is its replay");
    return true;
}

/// The attacks: a name, the method and its options.
std::vector<std::pair<std::string, std::pair<std::string, NnVerifyOptions>>> aux_attacks() {
    std::vector<std::pair<std::string, std::pair<std::string, NnVerifyOptions>>> s;
    NnVerifyOptions plain;
    plain.pgd_restarts = 16;
    s.push_back({"pgd", {"pgd", plain}});
    NnVerifyOptions f64 = plain;
    f64.dtype = DType::float64;
    s.push_back({"pgd float64", {"pgd", f64}});
    // alpha-beta-CROWN's momentum and step sizes per restart
    NnVerifyOptions mom = plain;
    mom.pgd_momentum = 0.9;
    mom.pgd_step_sizes = {0.01, 0.05, 0.25};
    mom.pgd_step_decay = 0.99;
    s.push_back({"pgd momentum", {"pgd", mom}});
    // the hops and the polish, and the restarts per polytope
    NnVerifyOptions hops = plain;
    hops.pgd_hops = 2;
    hops.pgd_hop_steps = 50;
    hops.pgd_hop_keep = 8;
    hops.pgd_polish_steps = 50;
    s.push_back({"pgd hops", {"pgd", hops}});
    NnVerifyOptions targeted = plain;
    targeted.pgd_targeted = true;
    s.push_back({"pgd targeted", {"pgd", targeted}});
    s.push_back({"fgsm", {"fgsm", plain}});
    return s;
}


// The interval ------------------------------------------------------------------------------------

/// An affine instance y = W x with the row a = 1 on the first output, on the interval [lo, hi].
Instance aux_affine(const Vec &W, const Vec &lo, const Vec &hi) {
    Instance in;
    in.n = int64_t(lo.size());
    in.m = 1;
    in.a = {1.0};
    in.lo = lo;
    in.hi = hi;
    in.sizes = {in.n, 1};
    in.W = {W};
    in.b = {{0.0}};
    in.net.emplace(cora::nn::detail::Pairs{},
                   std::vector<Layer>{{Tensor::from_data(W, {1, in.n}), Tensor::zeros({1})}},
                   std::vector<Activation>{Activation::identity});
    return in;
}

/// Every iterate of the attack in the interval: descents of 1, 2, ... steps end at their iterates.
void aux_steps_inside(const Instance &in, const std::string &what) {
    for (const auto &[name, method] : aux_attacks()) {
        for (int64_t steps = 1; steps <= 4; ++steps) {
            NnVerifyOptions o = method.second;
            o.pgd_steps = steps;
            o.pgd_hop_steps = steps;
            o.pgd_restarts = 4;
            PgdTrace trace;
            priv_trace_pgd(&trace);
            // no counterexample: the attack takes all its steps
            const Run run = aux_run(in, -std::numeric_limits<double>::infinity(), method.first, o);
            priv_trace_pgd(nullptr);
            check(run.result.x.empty(), what + " " + name + ": no point below -inf");
            bool inside = !trace.x.empty();
            for (const std::vector<Tensor> &points : {trace.x, trace.best_x, trace.hop_start}) {
                for (const Tensor &x : points) {
                    const Vec v = x.data();
                    for (std::size_t i = 0; i < v.size(); ++i) {
                        const std::size_t d = i % std::size_t(in.n);
                        inside = inside && v[i] >= in.lo[d] && v[i] <= in.hi[d];
                    }
                }
            }
            check(inside, what + " " + name + ": every step stays in the interval");
        }
    }
}

/// The steps on random instances and on degenerate intervals and networks.
void steps_stay_inside() {
    Rng rng(4);
    for (int seed = 0; seed < 6; ++seed) {
        aux_steps_inside(aux_instance(seed, rng), "random " + std::to_string(seed));
    }
    // float32 values, as the intervals of the search are
    const double third = double(1.0F / 3.0F), tiny = double(std::nextafter(1.0F / 3.0F, 1.0F));
    aux_steps_inside(aux_affine({1.0, -2.0}, {third, 0.5}, {third, 0.5}), "a point");
    aux_steps_inside(aux_affine({1.0, -2.0}, {third, 0.5}, {tiny, 0.5}), "one float32 step wide");
    aux_steps_inside(aux_affine({1.0, -2.0}, {-1e30F, -1e-30F}, {1e30F, 1e-30F}), "huge and tiny");
    aux_steps_inside(aux_affine({0.0, 0.0}, {-1.0, 0.0}, {1.0, 2.0}), "a zero gradient");
    aux_steps_inside(aux_affine({1e30F, 1e-30F}, {-1.0, 0.0}, {1.0, 2.0}), "an extreme gradient");
}


// A planted violation -----------------------------------------------------------------------------

/// The unsafe set meets the interval near one corner only: PGD and FGSM find it.
void planted_violations() {
    Rng rng(4);
    for (int draw = 0; draw < 40; ++draw) {
        const int64_t n = 1 + draw % 6;
        // weights away from 0, and an interval with some fixed inputs
        Vec W, lo, hi;
        double least = 0.0, width = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            const double s = rng.uniform(0.0, 1.0) < 0.5 ? -1.0 : 1.0;
            W.push_back(double(float(s * rng.uniform(0.2, 2.0))));
            lo.push_back(double(float(rng.uniform(-2.0, 1.0))));
            hi.push_back(j % 4 == 3 ? lo.back()
                                    : double(float(lo.back() + rng.uniform(0.1, 2.0))));
            least += W.back() * (s > 0 ? lo.back() : hi.back());
            width += std::abs(W.back()) * (hi.back() - lo.back());
        }
        const Instance in = aux_affine(W, lo, hi);
        for (const auto &[name, method] : aux_attacks()) {
            // the least value is attained at the corner; the set reaches 1e-5 of the range above it
            const std::string what = "planted " + std::to_string(draw) + " " + name;
            const double t = least + 1e-5 * width;
            const Run a = aux_run(in, t, method.first, method.second);
            check(aux_check(in, t, what, a), what + ": the violation is found");
            const double below = least - 1e-5 * width;
            const Run b = aux_run(in, below, method.first, method.second);
            check(!aux_check(in, below, what, b), what + ": none is found below the least value");
        }
    }
}


// Violations of the size of a rounding ------------------------------------------------------------

/// The exact a . y of a ReLU instance at x, and the same sum of magnitudes.
std::pair<ExactRational, double> aux_exact_value(const Instance &in, const Vec &x) {
    using Q = ExactRational;
    std::vector<Q> h;
    Vec size;
    for (const double v : x) {
        h.push_back(Q::from_double(v));
        size.push_back(std::abs(v));
    }
    for (std::size_t L = 0; L < in.W.size(); ++L) {
        const std::size_t rows = std::size_t(in.sizes[L + 1]), cols = h.size();
        std::vector<Q> next;
        Vec next_size;
        for (std::size_t i = 0; i < rows; ++i) {
            Q s = Q::from_double(in.b[L][i]);
            double m = std::abs(in.b[L][i]);
            for (std::size_t j = 0; j < cols; ++j) {
                s = s + Q::from_double(in.W[L][i * cols + j]) * h[j];
                m += std::abs(in.W[L][i * cols + j]) * size[j];
            }
            const bool hidden = L + 1 < in.W.size();
            next.push_back(hidden && s < Q(0) ? Q(0) : s);
            next_size.push_back(m);
        }
        h = next;
        size = next_size;
    }
    // the row a
    Q value;
    double magnitude = 0.0;
    for (std::size_t j = 0; j < h.size(); ++j) {
        value = value + Q::from_double(in.a[j]) * h[j];
        magnitude += std::abs(in.a[j]) * size[j];
    }
    return {value, magnitude};
}

/// The confirm check of verify at points a few roundings beside the threshold: it agrees with the
/// exact value of the network, but for differences within the rounding error of the evaluation.
void violations_of_rounding_size() {
    Rng rng(4);
    int points = 0, differ = 0;
    for (int seed = 0; seed < 24; seed += 3) { // the ReLU instances
        const Instance in = aux_instance(seed, rng);
        for (int k = 0; k < 40; ++k) {
            Vec x;
            for (std::size_t d = 0; d < in.lo.size(); ++d) {
                x.push_back(double(float(rng.uniform(in.lo[d], in.hi[d]))));
            }
            const auto [exact, size] = aux_exact_value(in, x);
            // the thresholds: a double nearest to the exact value, and up to 3 steps beside it
            double t = exact < ExactRational(0) ? -(-exact).rat_up() : exact.rat_up();
            const int steps = k % 7 - 3;
            for (int s = 0; s < std::abs(steps); ++s) {
                t = std::nextafter(t, steps < 0 ? -1e300 : 1e300);
            }
            NnProblem problem(*in.net, aux_property(in, t), NnVerifyOptions(), ConfirmFn{});
            const bool sat = problem.confirm(Tensor::from_data(x, {in.n})).has_value();
            const bool unsafe = exact <= ExactRational::from_double(t);
            ++points;
            differ += sat != unsafe ? 1 : 0;
            // the error of the sums: at most the operations of a path times the unit roundoff
            const double ops = 4.0 * double(in.sizes.size()) * 16.0;
            const double bound = ops * std::ldexp(1.0, -53) * size;
            const ExactRational gap = exact - ExactRational::from_double(t);
            check(sat == unsafe || (gap <= ExactRational::from_double(bound) &&
                                    -gap <= ExactRational::from_double(bound)),
                  "the confirm check is wrong only within the rounding error");
            // beyond the rounding error it is right
            const NnProperty far = aux_property(in, t - 2.0 * bound);
            NnProblem below(*in.net, far, NnVerifyOptions(), ConfirmFn{});
            check(!below.confirm(Tensor::from_data(x, {in.n})).has_value(),
                  "no counterexample two rounding errors outside the unsafe set");
            const NnProperty near = aux_property(in, t + 2.0 * bound);
            NnProblem above(*in.net, near, NnVerifyOptions(), ConfirmFn{});
            check(above.confirm(Tensor::from_data(x, {in.n})).has_value(),
                  "a counterexample two rounding errors inside the unsafe set");
        }
    }
    std::cout << "the confirm check differs from the exact value at " << differ << " of " << points
              << " points within 3 steps of the threshold\n";
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    steps_stay_inside();
    planted_violations();
    violations_of_rounding_size();
    const auto attacks = aux_attacks();
    Rng rng(5000);
    int found = 0, reachable = 0;
    for (int seed = 0; seed < kInstances; ++seed) {
        const Instance in = aux_instance(seed, rng);
        for (const auto &[name, method] : attacks) {
            const std::string what = "instance " + std::to_string(seed) + " " + name;
            // the low quantile: a counterexample exists
            const Run a = aux_run(in, in.reachable, method.first, method.second);
            const bool hit = aux_check(in, in.reachable, what, a);
            if (name == "pgd") {
                ++reachable;
                found += hit ? 1 : 0;
            }
            // the same seed: the same candidates, counterexample and counts
            const Run b = aux_run(in, in.reachable, method.first, method.second);
            check(a.candidates == b.candidates && a.result.x == b.result.x &&
                      a.result.iterations == b.result.iterations &&
                      a.result.evaluations == b.result.evaluations,
                  what + ": the attack repeats under its seed");
            // below the certified least: no counterexample
            const Run c = aux_run(in, in.unreachable, method.first, method.second);
            check(!aux_check(in, in.unreachable, what + " unreachable", c),
                  what + ": no counterexample where the cell bounds exclude the unsafe set");
        }
    }
    std::cout << "pgd found a counterexample on " << found << " of " << reachable
              << " instances that have one\n";
    check(found * 10 >= reachable * 8, "pgd finds a counterexample on at least 80% of them");
    return test::finish("neuralNetwork pgd attack");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
