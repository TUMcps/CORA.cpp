// expm_taylor_horner_scaling - the exponential of an interval matrix by Taylor, Horner or scaling
//
// The result is the series to order N plus the remainder box [-f, f], f = (a^(N+1) / (N+1)!) / (1 -
// a / (N+2)) with a = ||A||_inf. The series needs a < N + 2 (for style 2: a < (N + 2) 2^p); where
// it does not hold, for a batch of matrices for any member, there is no result. For style 2
// Horner's scheme runs on [A] / 2^p and the result is raised to the power 2^p by 2^p - 1 interval
// matrix products, as CORA's mpower does (p squarings would give another enclosure, since the
// interval matrix product is not associative, and not CORA's). The box is [-f, f] also for a point
// matrix (docs/cora-differences.md). Every product is the interval matrix product. Raises
// Error::dimension_mismatch if A is not square; Error::wrong_value for a style other than 0, 1 and
// 2, an order that is too small, or p outside 0..20.
//
// Syntax:
//           std::optional<Interval> E = mat_exp::expm_taylor_horner_scaling(A, N, style);
//           std::optional<Interval> E = mat_exp::expm_taylor_horner_scaling(A, N, style,
//             scaling_exponent);
//
// Inputs:
//           A - an interval matrix (..., n, n)
//           N - the order of the series, at least 1 for the styles 1 and 2
//           style - the algorithm, an integer:
//             0   the Taylor series, the sum of [A]^i / i!, each power from the previous by one
//                 product
//             1   Horner's scheme, I + A/N (I + A/(N-1) (... (I + A))), from the inside out
//             2   Horner's scheme on [A] / 2^p, raised to the power 2^p
//           scaling_exponent - the exponent p of style 2, between 0 and 20; optional, default: 1
//
// Outputs:
//           E - the enclosure of exp(M) for every matrix M of A, or nothing where the series does
//             not converge
//
// See also: expm_different_algorithms, expm, expm_independent

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Ivan Brkan
// CORA: matrixSet/@intervalMatrix/expmTaylorHornerScaling.m
// CORA: matrixSet/@intervalMatrix/private/priv_taylorSeries.m
// CORA: matrixSet/@intervalMatrix/private/priv_hornerTaylorSeries.m
// CORA: matrixSet/@intervalMatrix/private/priv_scalingSquaringHornerTaylorSeries.m
// CORA: matrixSet/@intervalMatrix/private/priv_intervalMatrixRemainder.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_dynamics/linear_sys/mat_exp/private/priv_expm_series.h"
#include "cora/cont_dynamics/linear_sys/mat_exp/mat_exp.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Helpers -----------------------------------------------------------------------------------------

/// Whether the series of order N converges for the norm bound a (CORA: a < N + 2) in every member.
bool aux_converges(const Tensor &a, int64_t N) { return a.max().item() < double(N + 2); }

/// The Taylor remainder box [-f, f] for the norm bound a.
Interval aux_remainder(const Interval &A, const Tensor &a, int64_t N) {
    Tensor factor = a.ones_like();
    for (int64_t i = 1; i <= N + 1; ++i) {
        factor = factor.multiply(a / double(i));
    }
    factor = factor.divide((a / double(N + 2)).scalar_op(Tensor::Binary::subtract, 1.0, true));
    const Tensor zero = A.inf().zeros_like();
    // the norm bound is one number per batch member, (...); the matrix is (..., n, n)
    return Interval::from_center_delta(
        zero, zero.ones_like().multiply(factor.expand_dims(-1).expand_dims(-1)));
}

/// The Taylor series: sum of the terms [A]^i / i!, i <= N, each from the previous by one product.
Interval aux_taylor(const Interval &A, const Tensor &a, int64_t N) {
    const Tensor eye = A.inf().eye_like(A.inf().size(-2));
    const Tensor zeros = eye.zeros_like();
    Interval taylor = Interval::matrix(zeros, zeros), pow = Interval::matrix(eye, eye);
    for (int64_t i = 1; i <= N; ++i) {
        taylor = taylor.plus(pow);
        // the first product has the matrix of numbers I on the left
        pow = (i == 1 ? A.linear_map(eye) : pow.matmul(A)) * (1.0 / double(i));
    }
    return taylor.plus(pow).plus(aux_remainder(A, a, N));
}

/// Horner's scheme, I + A/N (I + A/(N-1) (... (I + A))) from the inside out.
Interval aux_horner(const Interval &A, const Tensor &a, int64_t N) {
    const Tensor eye = A.inf().eye_like(A.inf().size(-2));
    Interval horner = (A * (1.0 / double(N))) + eye;
    for (int64_t i = 1; i < N; ++i) {
        horner = (A.matmul(horner) * (1.0 / double(N - i))) + eye;
    }
    return horner.plus(aux_remainder(A, a, N));
}


/// Scaling and squaring: Horner of [A] / 2^p, to the power 2^p; none if the series does not
/// converge.
std::optional<Interval> aux_scaling(const Interval &A, const Tensor &a, int64_t max_order,
                                    int64_t scaling_exponent) {
    const double potential = std::ldexp(1.0, int(scaling_exponent));
    if (a.max().item() >= double(max_order + 2) * potential) {
        return std::nullopt;
    }
    const Interval scaled = A * (1.0 / potential);
    const Interval horner = aux_horner(scaled, scaled.norm(Tensor::Norm::inf), max_order);
    return priv_power(horner, int64_t(potential));
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of expm_taylor_horner_scaling are wrong.
void aux_check_inputs(const Interval &A, int64_t max_order, int64_t style,
                      int64_t scaling_exponent) {
    mat_exp::check_series_input(A, max_order, style, scaling_exponent, false);
}

/// Raises if the inputs of check_series_input are wrong.
void aux_check_inputs(const Interval &A, int64_t style, bool allow_expm, int64_t max_order,
                      int64_t scaling_exponent) {
    if (!(A.inf().size(-2) == A.inf().size(-1))) {
        CORA_FAIL(Error::dimension_mismatch,
                  "expm: the matrix must be square, got the shape " + shape_text(A.inf().shape()));
    }
    // the styles 0, 1, 2; 4 only where expm is one of them
    if (!(style == 0 || style == 1 || style == 2 || (allow_expm && style == 4))) {
        CORA_FAIL(Error::wrong_value,
                  "expm: the style must be 0 (Taylor), 1 (Horner), 2 (scaling)" +
                      std::string(allow_expm ? " or 4 (expm)" : "") + ", got " +
                      std::to_string(style));
    }
    // Horner divides by the order
    const int64_t lowest = style == 1 || style == 2 ? 1 : 0;
    if (!(max_order >= lowest)) {
        CORA_FAIL(Error::wrong_value, "expm: the order must be at least " + std::to_string(lowest) +
                                          ", got " + std::to_string(max_order));
    }
    if (!(scaling_exponent >= 0 && scaling_exponent <= 20)) {
        CORA_FAIL(Error::wrong_value, "expm: the scaling exponent must be in 0..20, got " +
                                          std::to_string(scaling_exponent));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Series ------------------------------------------------------------------------------------------

std::optional<Interval> mat_exp::expm_taylor_horner_scaling(const Interval &A, int64_t max_order,
                                                            int64_t style,
                                                            int64_t scaling_exponent) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(A, max_order, style, scaling_exponent);
    }

    // 1. the norm of the matrix
    const Tensor a = A.norm(Tensor::Norm::inf);
    // 2. Taylor or Horner, if the series converges
    if (style == 0 || style == 1) {
        if (!aux_converges(a, max_order)) {
            return std::nullopt;
        }
        return style == 0 ? aux_taylor(A, a, max_order) : aux_horner(A, a, max_order);
    }
    // 3. scaling and squaring
    return aux_scaling(A, a, max_order, scaling_exponent);
}

void mat_exp::check_series_input(const Interval &A, int64_t max_order, int64_t style,
                                 int64_t scaling_exponent, bool allow_expm) {
    // check inputs
    Validation checks;
    if (checks.on()) {
        aux_check_inputs(A, style, allow_expm, max_order, scaling_exponent);
    }
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
