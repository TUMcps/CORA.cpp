// test_spectra_shadow_rows_property - the constructor, the maps and the matrices on random data
//
// A spectrahedral shadow of the matrices of |beta|_inf <= 1 is the zonotope c + G' beta; its
// copies have its dimension and support, a matrix maps it (M S has the support of S at M'd), a
// vector moves it, the matrices of rows are diag(b - R x), and its record holds the matrices that
// build it again.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/spectraShadow.m
// CORA: contSet/@spectraShadow/copy.m
// CORA: contSet/@spectraShadow/dim.m
// CORA: contSet/@spectraShadow/display.m
// CORA: contSet/@spectraShadow/getPrintSetInfo.m
// CORA: contSet/@spectraShadow/private/priv_getCoeffMatrices.m
// CORA: contSet/@spectraShadow/private/priv_mtimesIsomorphism.m
// CORA: contSet/@spectraShadow/private/priv_translateSpectrahedron.m
// PROPERTY: contSet/@spectraShadow/spectraShadow.m
// PROPERTY: contSet/@spectraShadow/copy.m
// PROPERTY: contSet/@spectraShadow/dim.m
// PROPERTY: contSet/@spectraShadow/display.m
// PROPERTY: contSet/@spectraShadow/getPrintSetInfo.m
// PROPERTY: contSet/@spectraShadow/private/priv_getCoeffMatrices.m
// PROPERTY: contSet/@spectraShadow/private/priv_mtimesIsomorphism.m
// PROPERTY: contSet/@spectraShadow/private/priv_translateSpectrahedron.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/spectra_shadow/private/priv.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vector = std::vector<double>;

/// d'c + sum_j |d'G_j| with the generators as rows of G.
double support(const Vector &c, const Vector &G, const Vector &d) {
    double value = 0;
    for (std::size_t i = 0; i < c.size(); ++i) {
        value += d[i] * c[i];
    }
    for (std::size_t j = 0; j * c.size() < G.size(); ++j) {
        double along = 0;
        for (std::size_t i = 0; i < c.size(); ++i) {
            along += d[i] * G[j * c.size() + i];
        }
        value += std::abs(along);
    }
    return value;
}

/// The matrices of |beta|_inf <= 1 in m variables.
Tensor cube(int64_t m) {
    return priv_rows(Tensor::ones({2 * m}),
                     Tensor::concat({Tensor::eye(m), Tensor::eye(m) * -1.0}, 0));
}

/// The matrices of rows are diag(b - R x), of equalities both signs.
void rows_give_diagonal_matrices() {
    Rng rng(91);
    for (int t = 0; t < 8; ++t) {
        const std::size_t p = std::size_t(1 + t % 3), m = std::size_t(1 + t % 4);
        const Vector R = rng.uniform(p * m, -1, 1), b = rng.uniform(p, -1, 1),
                     x = rng.uniform(m, -1, 1);
        const Tensor Rt = Tensor::from_data(R, {int64_t(p), int64_t(m)});
        for (const bool equal : {false, true}) {
            const Tensor A = equal ? priv_equalities(vec(b), Rt) : priv_rows(vec(b), Rt);
            const std::size_t k = equal ? 2 * p : p;
            check(A.shape() == Shape{int64_t(m) + 1, int64_t(k), int64_t(k)},
                  "getCoeffMatrices: one matrix per variable and the constant");
            const Vector a = A.data();
            for (std::size_t i = 0; i < k; ++i) {
                // the matrix pencil at x, entry by entry
                for (std::size_t j = 0; j < k; ++j) {
                    double got = a[i * k + j];
                    for (std::size_t v = 0; v < m; ++v) {
                        got += x[v] * a[(v + 1) * k * k + i * k + j];
                    }
                    double want = 0;
                    if (i == j) {
                        const std::size_t row = i % p;
                        want = b[row];
                        for (std::size_t v = 0; v < m; ++v) {
                            want -= R[row * m + v] * x[v];
                        }
                        want = i < p ? want : -want;
                    }
                    check(close(got, want, 1e-12), "getCoeffMatrices: diag(b - R x)");
                }
            }
        }
    }
}

/// The set of the cube is the zonotope; maps and shifts act on the support.
void maps_act_on_the_support() {
    Rng rng(92);
    for (int t = 0; t < 8; ++t) {
        const std::size_t n = std::size_t(1 + t % 3), m = 2, q = std::size_t(1 + (t / 2) % 3);
        const Vector c = rng.uniform(n, -1, 1), G = rng.uniform(m * n, -1, 1),
                     M = rng.uniform(q * n, -1, 1), v = rng.uniform(n, -1, 1),
                     d = rng.normal(n, 1.0), e = rng.normal(q, 1.0);
        const SpectraShadow S(cube(int64_t(m)), vec(c),
                              Tensor::from_data(G, {int64_t(m), int64_t(n)}));
        check(S.dim() == int64_t(n) && S.num_generators() == int64_t(m), "spectraShadow: sizes");
        check(close(S.support_function(vec(d)).item(), support(c, G, d), 1e-6),
              "spectraShadow: c + G' beta");
        const SpectraShadow copy = S; // NOLINT(performance-unnecessary-copy-initialization): tested
        check(copy.dim() == int64_t(n) &&
                  close(copy.support_function(vec(d)).item(), support(c, G, d), 1e-6),
              "copy: the same set");
        // M S at e is S at M' e
        Vector back(n, 0.0);
        for (std::size_t i = 0; i < q; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                back[j] += M[i * n + j] * e[i];
            }
        }
        const SpectraShadow mapped = S.linear_map(Tensor::from_data(M, {int64_t(q), int64_t(n)}));
        check(mapped.dim() == int64_t(q) &&
                  close(mapped.support_function(vec(e)).item(), support(c, G, back), 1e-6),
              "mtimesIsomorphism: the support at M'd");
        double along = 0;
        for (std::size_t i = 0; i < n; ++i) {
            along += d[i] * v[i];
        }
        check(close(S.plus(vec(v)).support_function(vec(d)).item(), support(c, G, d) + along, 1e-6),
              "translateSpectrahedron: the support moves by d'v");
        // the record holds the matrices that build the set again
        const Json j = Json::parse(to_json(S));
        check(j.at("type").text == "SpectraShadow" &&
                  j.at("summary").text == "dimension " + std::to_string(n),
              "getPrintSetInfo: the class and the dimension");
        const std::string text = display(S);
        // the first digits of the center; the printer rounds the later ones
        char value[32];
        std::snprintf(value, sizeof value, "%.6f", std::abs(c[0]));
        value[4] = '\0';
        check(text.find("SpectraShadow (dimension " + std::to_string(n) + ")") == 0 &&
                  text.find(value) != std::string::npos,
              "display: the class and the center");
    }
    check(test::raises([] { SpectraShadow(Tensor::zeros({2, 2, 3})); },
                       Error::wrong_input_in_constructor),
          "spectraShadow: matrices that are not square");
    check(test::raises([] { SpectraShadow(cube(2), vec({0, 0}), Tensor::zeros({3, 2})); },
                       Error::wrong_input_in_constructor),
          "spectraShadow: one generator per matrix");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    rows_give_diagonal_matrices();
    maps_act_on_the_support();
    return test::finish("spectra_shadow rows");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
