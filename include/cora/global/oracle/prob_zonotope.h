// prob_zonotope - lean::ProbZonotope, a probabilistic zonotope computed by CORALean
//
// Syntax:
//           lean::ProbZonotope P(cora_P);
//           lean::ProbZonotope R = P.plus(P).linear_map(M);
//           lean::Interval cov = R.cov();
//
// Parts:
//           the oracle's set is the zonotope of the means and the covariance as an interval
//           matrix (a point at nearest); the operations of the first group are CORA.cpp's, bit for
//           bit at nearest, the outer bounds of the second are not its computation (they bound the
//           confidence set by the covariance's diagonal, CORA.cpp's use its eigenvectors)
//
// See also: lean/zonotope.h, lean/request.h, cora/sets/prob_zonotope/prob_zonotope.h

// Authors:       Claude Sonnet 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::lean {

/// A probabilistic zonotope computed by CORALean.
class ProbZonotope {
  public:
    /// The set of a cora::sets::ProbZonotope: its means and its covariance as a point matrix.
    explicit ProbZonotope(const cora::sets::ProbZonotope &P);

    /// The probabilistic zonotope of the means Z and the generators g (n, q), one per column.
    static ProbZonotope from_generators(const Zonotope &Z, const Tensor &g);

    /// The zonotope of the means.
    const Zonotope &mean() const noexcept { return Z_; }

    /// The covariance, an interval matrix.
    const Interval &cov() const noexcept { return cov_; }

    /// The set as JSON, the wire format of the oracle: `{"Z", "cov"}`.
    Json to_json() const;


    // Operations as CORA.cpp's (bit for bit at nearest) ------------------------------------------

    /// The sum with another probabilistic zonotope (`probZonotope.plus`).
    ProbZonotope plus(const ProbZonotope &P2) const;

    /// The image under the matrix M (m, n) (`probZonotope.mtimes`).
    ProbZonotope linear_map(const Tensor &M) const;

    /// The absolute value of the means (`probZonotope.abs`).
    ProbZonotope abs() const;

    /// The projection onto the 0-based dimensions (`probZonotope.project`).
    ProbZonotope project(const std::vector<int64_t> &dims) const;

    /// The means reduced to the order (`probZonotope.reduce`).
    ProbZonotope reduce(int order) const;

    /// The zonotope of the means, read back (`probZonotope.mean`).
    Zonotope read_mean() const;

    /// The covariance, read back (`probZonotope.sigma`).
    Interval read_sigma() const;

    /// Whether the set is empty (`probZonotope.representsa`, type emptySet).
    bool represents_empty_set() const;


    // Outer bounds, not CORA.cpp's computation ---------------------------------------------------

    /// The zonotope that contains the m-sigma confidence set (`probZonotope.zonotope`).
    Zonotope zonotope(double m) const;

    /// The interval that contains the m-sigma confidence set (`probZonotope.interval`).
    Interval interval(double m) const;

    /// The largest absolute value over the m-sigma confidence set (`probZonotope.sup`).
    double sup_norm(double m) const;

    /// An upper bound of the peak density at the m-sigma set, nothing where no bound is found or
    /// the bound exceeds the range of a double (`probZonotope.max`).
    std::optional<double> max_density(double m) const;

    /// The corners of the means (`probZonotope.vertices`): the vertices and their error.
    Vertices vertices() const;

  private:
    ProbZonotope(Zonotope Z, Interval cov);
    static ProbZonotope from_reply(const Reply &reply);

    Zonotope Z_;
    Interval cov_;
};

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
