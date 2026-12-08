// priv_check_strip - why the strips, the gain or the observer of intersect_strip are refused
//
// Syntax:
//           priv_check_strip(n, C, phi, y);
//           priv_check_gain(n, C, lambda);
//           priv_check_observer(n, aux);
//
// Inputs:
//           n - dimension of the set
//           C - the strip directions (k, n)
//           phi - the strip widths (k)
//           y - the strip centers (k)
//           lambda - the gain (n, k)
//           aux - the matrices E, F, A, C of an observer
//           operation - the name of the operation in the message
//
// See also: Zonotope::intersect_strip, ConZonotope::intersect_strip
//
// References:
//    [1] V. T. H. Le, C. Stoica, T. Alamo, E. F. Camacho, D. Dumur. "Zonotope-based set-membership
//        estimation for multi-output uncertain systems", ISIC 2013, pp. 212-217.
//    [2] A. Alanwar, J. J. Rath, H. Said, M. Althoff. "Distributed set-based observers using
//        diffusion strategies", Journal of the Franklin Institute, 2023.
//    [3] T. Alamo, J. M. Bravo, E. F. Camacho. "Guaranteed state estimation by zonotopes",
//        Automatica 41(6), 2005, pp. 1035-1043.
//    [4] Y. Wang, V. Puig, G. Cembrano. "Set-membership approach and Kalman observer based on
//        zonotopes for discrete-time descriptor systems", Automatica 93, 2018, pp. 435-443.
//    [5] J. M. Bravo, T. Alamo, E. F. Camacho. "Bounded error identification of systems with
//        time-varying parameters", IEEE TAC 51(7), 2006, pp. 1144-1150.

// Authors:       Claude Sonnet 5.5
// Written:       04-November-2026
// Last update:   20-November-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/intersectStrip.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_strip(int64_t n, const Tensor &C, const Tensor &phi, const Tensor &y,
                      const char *operation) {
    // 1. C is a matrix (k, n)
    if (C.ndim() != 2 || C.shape()[1] != n) {
        CORA_FAIL(Error::dimension_mismatch, std::string(operation) + ": " +
                                                 ("C must be a matrix (k, " + std::to_string(n) +
                                                  "), got the shape " + shape_text(C.shape())));
    }
    // 2. the number k of strips
    const int64_t k = C.shape()[0];
    // 3. one width per strip
    if (phi.ndim() != 1 || !is_vector(phi, k)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(operation) + ": " +
                      ("phi must be a vector (" + std::to_string(k) +
                       "), one width per strip, got the shape " + shape_text(phi.shape())));
    }
    // 4. one center per strip
    if (y.ndim() != 1 || !is_vector(y, k)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(operation) + ": " +
                      ("y must be a vector (" + std::to_string(k) +
                       "), one center per strip, got the shape " + shape_text(y.shape())));
    }
}

void priv_check_gain(int64_t n, const Tensor &C, const Tensor &lambda, const char *operation) {
    // 1. the gain has the shape (n, number of rows of C)
    if (lambda.ndim() == 2 && lambda.shape()[0] == n && lambda.shape()[1] == C.shape()[0]) {
        return;
    }
    // 2. else it is refused
    CORA_FAIL(Error::dimension_mismatch, std::string(operation) + ": " +
                                             ("the gain must be a matrix (" + std::to_string(n) +
                                              ", " + std::to_string(C.shape()[0]) +
                                              "), got the shape " + shape_text(lambda.shape())));
}

void priv_check_observer(int64_t n, const Zonotope::StripObserver &aux, const char *operation) {
    // 1. the number of rows and of columns of a matrix, -1 if it is no matrix
    const auto rows = [](const Tensor &T) { return T.ndim() == 2 ? T.shape()[0] : -1; };
    const auto cols = [](const Tensor &T) { return T.ndim() == 2 ? T.shape()[1] : -1; };
    // 2. the observer matrices must be two-dimensional and fit the dimension
    if (rows(aux.A) == n && cols(aux.A) == n && rows(aux.E) == n && cols(aux.C) == n &&
        rows(aux.F) == rows(aux.C) && rows(aux.F) >= 0) {
        return;
    }
    // 3. else it is refused
    CORA_FAIL(Error::dimension_mismatch,
              std::string(operation) + ": " +
                  (std::string("the observer needs A (n, n), E (n, .), C (p, n) and F (p, .)")));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
