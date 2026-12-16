// test_expm_series_property - the series of the interval matrix exponential
//
// On seeded random interval matrices, every power [A]^k holds the k-th power of each sampled
// member, and the series with its remainder holds the exact matrix exponential of every sampled
// member, from the series' start and continued from a given power, to the order N.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/linearSys/expm_series

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "dynamics/linear_sys/mat_exp/private/priv_expm_series.h"
#include "dynamics/linear_sys/mat_exp/private/priv_factorial.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// An interval matrix (n, n) around a random midpoint, and a random member of it.
struct Sample {
    Interval A;
    Tensor member;
};

Sample random_interval_matrix(Rng &rng, int64_t n, double scale, double radius) {
    const std::vector<double> mid = rng.uniform(size_t(n * n), -scale, scale),
                              rad = rng.uniform(size_t(n * n), 0.0, radius);
    std::vector<double> lo(mid), hi(mid), at(mid);
    for (size_t e = 0; e < mid.size(); ++e) {
        lo[e] -= rad[e];
        hi[e] += rad[e];
        at[e] = rng.uniform(lo[e], hi[e]);
    }
    return {Interval::matrix(Tensor::from_data(lo, {n, n}), Tensor::from_data(hi, {n, n})),
            Tensor::from_data(at, {n, n})};
}

/// Whether every entry of T lies in the interval matrix M, up to tol.
bool inside(const Interval &M, const Tensor &T, double tol) {
    return (M.inf() - T).max().item() <= tol && (T - M.sup()).max().item() <= tol;
}

/// The powers hold the powers of the members; a point matrix gives them exactly.
void powers_hold_powers(Rng &rng) {
    for (const int64_t n : {1, 3}) {
        const Sample s = random_interval_matrix(rng, n, 0.8, 0.1);
        Tensor power = s.member;
        for (int64_t k = 1; k <= 6; ++k) {
            if (k > 1) {
                power = power.matmul(s.member);
            }
            check(inside(priv_power(s.A, k), power, 1e-12),
                  "[A]^k holds the power of a member at k = " + std::to_string(k));
        }
        const Interval point = Interval::matrix(s.member, s.member);
        check(inside(priv_power(point, 4),
                     s.member.matmul(s.member).matmul(s.member).matmul(s.member), 1e-12),
              "the power of a point matrix is its product");
    }
}

/// The series continued from the order i and the series from a given start hold e^M of the members.
void series_hold_exponential(Rng &rng) {
    for (int rep = 0; rep < 6; ++rep) {
        const int64_t n = 2 + rep % 2;
        const Sample s = random_interval_matrix(rng, n, 0.7, 0.05);
        const Tensor E = s.member.expm(), I = Tensor::eye(n);
        for (const int64_t N : {4, 7, 10}) {
            // the terms from order 1: A + A^2 / 2 + ... + the remainder, e^M - I
            const mat_exp::ExpmResult from_one = priv_expm_continued(s.A, N, 1, s.A);
            check(inside(from_one.enclosure, E - I, 1e-10),
                  "the series from order 1 holds e^M - I at N = " + std::to_string(N));
            // from the order 2: the start is A^2 / 2, so the sum lacks I and A
            const Interval A2 = priv_power(s.A, 2);
            const mat_exp::ExpmResult from_two = priv_expm_continued(s.A, N, 2, A2);
            check(inside(from_two.enclosure, E - I - s.member, 1e-10),
                  "the series from order 2 holds e^M - I - M at N = " + std::to_string(N));
            // the start I with the terms from order 1 is the whole exponential
            const mat_exp::ExpmResult whole =
                priv_expm_series(s.A, Interval::matrix(I, I), 1, s.A, 1, N);
            check(inside(whole.enclosure, E, 1e-10), "the series with the start I holds e^M");
            // the stored powers are those of the matrix, from the first order
            check(whole.first_order == 1 && int64_t(whole.powers.size()) >= N,
                  "the powers are kept");
            check(inside(
                      whole.powers[size_t(N - 1)],
                      [&] {
                          Tensor p = s.member;
                          for (int64_t k = 1; k < N; ++k) {
                              p = p.matmul(s.member);
                          }
                          return p;
                      }(),
                      1e-12),
                  "the last stored power holds the power of a member");
            // the remainder holds what the series leaves out beyond the order N
            Tensor tail = E - I;
            Tensor power = s.member;
            for (int64_t k = 1; k <= N; ++k) {
                if (k > 1) {
                    power = power.matmul(s.member);
                }
                tail = tail - power * (1.0 / priv_factorial(k));
            }
            check(inside(whole.remainder, tail, 1e-12),
                  "the remainder holds the tail of the series at N = " + std::to_string(N));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(22);
    powers_hold_powers(rng);
    series_hold_exponential(rng);
    return test::finish("expm_series property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
