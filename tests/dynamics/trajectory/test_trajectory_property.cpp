// test_trajectory_property - trajectories from points, joined, resampled, cut into data points
//
// On seeded random runs: the points of every time point come back from from_points (points_at and
// points are its inverse), the data points are the pairs of successive states with the inputs
// (and the derivatives are the exact slope of an affine run, and the central difference of a
// smooth one to its second order), the initial state is the first point, a join keeps every run
// and pads the shorter ones with NaN, and the resampling at a uniform step reproduces an affine run
// exactly at every new time.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/global/trajectory
// PROPERTY: coracpp/global/trajectory_data

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The points of K time points of N starts in R^n, as from_points takes them.
std::vector<Tensor> random_points(Rng &rng, int K, int64_t N, int64_t n) {
    std::vector<Tensor> out;
    out.reserve(size_t(K));
    for (int k = 0; k < K; ++k) {
        out.push_back(Tensor::from_data(rng.uniform(size_t(N) * size_t(n), -2.0, 2.0), {N, n}));
    }
    return out;
}

/// from_points and its inverse, the initial state and the data points.
void points_round_trip(Rng &rng) {
    for (int rep = 0; rep < 8; ++rep) {
        const int K = 4 + rep, N = 1 + rep % 3;
        const int64_t n = 1 + rep % 3;
        const std::vector<Tensor> pts = random_points(rng, K, N, n);
        const double dt = rng.uniform(0.05, 0.5);
        const Trajectory T = Trajectory::from_points(pts, {}, dt);
        check(T.num_trajectories() == N && T.num_steps() == K &&
                  std::abs(T.time_step() - dt) < 1e-15,
              "from_points: the sizes");
        bool back = true;
        const std::vector<Tensor> again = T.points();
        for (int k = 0; k < K; ++k) {
            back = back && test::close(T.points_at(k), pts[size_t(k)], 0) &&
                   test::close(again[size_t(k)], pts[size_t(k)], 0);
        }
        check(back, "points_at and points invert from_points");
        check(test::close(T.initial_state(), pts[0], 0), "the initial state is the first point");
        // the data points: pairs of successive states, one per trajectory and step
        const DataPoints d = T.data_points(false);
        const std::vector<double> x = d.x.data(), next = d.x_next.data();
        bool pairs = d.x.shape()[0] == N * (K - 1);
        for (int64_t i = 0; pairs && i < N; ++i) {
            for (int k = 0; k + 1 < K; ++k) {
                const std::vector<double> a = pts[size_t(k)].data(), b = pts[size_t(k) + 1].data();
                for (int64_t j = 0; j < n; ++j) {
                    // the rows are ordered by trajectory, then by step
                    pairs = pairs && x[size_t((i * (K - 1) + k) * n + j)] == a[size_t(i * n + j)] &&
                            next[size_t((i * (K - 1) + k) * n + j)] == b[size_t(i * n + j)];
                }
            }
        }
        check(pairs, "data_points: successive states per trajectory");
    }
}

/// The derivatives of an affine run are its slope; those of a smooth one the central differences.
void derivatives(Rng &rng) {
    const int K = 20;
    const double dt = 0.05;
    const int64_t n = 2;
    const std::vector<double> a = rng.uniform(2, -1.0, 1.0), b = rng.uniform(2, -2.0, 2.0);
    std::vector<Tensor> affine, wave;
    for (int k = 0; k < K; ++k) {
        affine.push_back(Tensor::from_data({a[0] + b[0] * k * dt, a[1] + b[1] * k * dt}, {1, n}));
        wave.push_back(Tensor::from_data({std::sin(2 * k * dt), std::cos(3 * k * dt)}, {1, n}));
    }
    const DataPoints lin = Trajectory::from_points(affine, {}, dt).data_points(true);
    const std::vector<double> dx = lin.dx.data();
    double worst = 0;
    for (size_t i = 0; i < dx.size(); ++i) {
        worst = std::max(worst, std::abs(dx[i] - b[i % 2]));
    }
    check(worst < 1e-9, "data_points: the derivative of an affine run is its slope, off by " +
                            std::to_string(worst));
    const Trajectory W = Trajectory::from_points(wave, {}, dt);
    const DataPoints smooth = W.data_points(true);
    const std::vector<double> sx = smooth.x.data(), sd = smooth.dx.data();
    check(sd.size() == sx.size(), "data_points: a derivative per state");
    // between the ends the derivative is the central difference, to O(dt^2)
    double gap = 0;
    for (size_t r = 1; r < sx.size() / 2; ++r) {
        const double t = double(r) * dt;
        gap = std::max({gap, std::abs(sd[2 * r] - 2 * std::cos(2 * t)),
                        std::abs(sd[2 * r + 1] + 3 * std::sin(3 * t))});
    }
    check(gap < 0.02,
          "data_points: the derivative of a smooth run is its central difference, off by " +
              std::to_string(gap));
    const std::vector<double> w0 = wave[0].data(), w1 = wave[1].data();
    check(std::abs(sd[0] - (w1[0] - w0[0]) / dt) < 1e-12 &&
              std::abs(sd[1] - (w1[1] - w0[1]) / dt) < 1e-12,
          "data_points: the forward difference at the first point");
}

/// A join keeps every run, pads the shorter ones with NaN; the sizes add up.
void joins(Rng &rng) {
    for (int rep = 0; rep < 6; ++rep) {
        const int K1 = 5 + rep, K2 = 3 + rep;
        const int64_t N1 = 1 + rep % 2, N2 = 2;
        const std::vector<Tensor> p1 = random_points(rng, K1, N1, 2),
                                  p2 = random_points(rng, K2, N2, 2);
        // the two parts and their join
        const Trajectory a = Trajectory::from_points(p1, {}, 0.1),
                         b = Trajectory::from_points(p2, {}, 0.1);
        const Trajectory J = Trajectory::concat({a, b});
        check(J.num_trajectories() == N1 + N2 && J.num_steps() == std::max(K1, K2),
              "concat: the runs add, the length is the longest");
        // the first part, then the second, then the padding
        bool kept = true, padded = true;
        for (int k = 0; k < K1; ++k) {
            const std::vector<double> got = J.points_at(k).data(), want = p1[size_t(k)].data();
            for (size_t i = 0; i < want.size(); ++i) {
                kept = kept && got[i] == want[i];
            }
        }
        for (int k = 0; k < J.num_steps(); ++k) {
            const std::vector<double> got = J.points_at(k).data();
            if (k < K2) {
                const std::vector<double> want = p2[size_t(k)].data();
                for (size_t i = 0; i < want.size(); ++i) {
                    kept = kept && got[size_t(N1 * 2) + i] == want[i];
                }
            } else {
                for (size_t i = 0; i < size_t(N2 * 2); ++i) {
                    padded = padded && std::isnan(got[size_t(N1 * 2) + i]);
                }
            }
        }
        check(kept, "concat: the runs of every part are kept");
        check(padded, "concat: the shorter run is padded with NaN");
    }
}

/// Resampling an affine run at a uniform step reproduces it at every new time.
void resampling(Rng &rng) {
    for (int rep = 0; rep < 6; ++rep) {
        const int K = 10;
        std::vector<double> t(K);
        double now = 0;
        for (double &v : t) {
            v = now;
            now += rng.uniform(0.05, 0.3);
        }
        // an affine run sampled at the irregular times
        const std::vector<double> a = rng.uniform(2, -1.0, 1.0), b = rng.uniform(2, -2.0, 2.0);
        std::vector<Tensor> pts;
        pts.reserve(t.size());
        for (const double s : t) {
            pts.push_back(Tensor::from_data({a[0] + b[0] * s, a[1] + b[1] * s}, {1, 2}));
        }
        const Trajectory T = Trajectory::from_points(pts, t);
        // the run resampled at a uniform step
        const double h = 0.1;
        const Trajectory U = T.uniform_time_step(h);
        check(U.constant_time_step() && std::abs(U.time_step() - h) < 1e-12,
              "uniform_time_step: the new step");
        bool exact = U.num_steps() >= 3;
        for (int k = 0; k < U.num_steps(); ++k) {
            const std::vector<double> got = U.points_at(k).data();
            const double s = k * h;
            // inside the run, the interpolation of an affine function is the function
            if (s <= t.back()) {
                exact = exact && std::abs(got[0] - (a[0] + b[0] * s)) < 1e-9 &&
                        std::abs(got[1] - (a[1] + b[1] * s)) < 1e-9;
            }
        }
        check(exact, "uniform_time_step: an affine run is reproduced at every new time");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(33);
    points_round_trip(rng);
    derivatives(rng);
    joins(rng);
    resampling(rng);
    return test::finish("trajectory property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
