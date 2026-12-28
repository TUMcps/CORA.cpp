// priv_merge - convex pieces joined across the edges they share
//
// Two disjoint convex polygons with an edge in common have a convex union if the angle at both ends
// of the edge is at most straight. Points within 1e-9 of each other count as one.
//
// Syntax:
//           std::vector<Piece> merged = priv_merge(pieces);
//
// See also: priv.h, set_difference.cpp
//
// References: none (elementary geometry)

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the merging of convex polygons that stands for MATLAB's polyshape

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/geometry.h"
#include "sets/polygon/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Corners and Edges ---------------------------------------------------------------------------

/// The distance below which two points are one, and the sine of a straight angle.
constexpr double kSame = 1e-9; // NOLINT(tolerance): the rounding of crossing points

/// The corners of the pieces as numbers: points that are one have the same number.
class Corners {
  public:
    /// The number of x, a new one if no corner is near.
    std::size_t number(Point x) {
        const std::int64_t i = std::llround(x[0] / kCell), j = std::llround(x[1] / kCell);
        for (std::int64_t a = i - 1; a <= i + 1; ++a) {
            for (std::int64_t b = j - 1; b <= j + 1; ++b) {
                const auto found = grid_.find({a, b});
                if (found != grid_.end() && std::abs(points_[found->second][0] - x[0]) <= kSame &&
                    std::abs(points_[found->second][1] - x[1]) <= kSame) {
                    return found->second;
                }
            }
        }
        points_.push_back(x);
        grid_[{i, j}] = points_.size() - 1;
        return points_.size() - 1;
    }

    /// The point of a number.
    Point point(std::size_t k) const { return points_[k]; }

  private:
    static constexpr double kCell = 4 * kSame;
    std::map<std::pair<std::int64_t, std::int64_t>, std::size_t> grid_;
    Piece points_;
};

using Loop = std::vector<std::size_t>;
using Edges = std::map<std::pair<std::size_t, std::size_t>, std::size_t>;

/// The turn at b of the way a, b, c: the sine of its angle, positive to the left.
double aux_turn(const Corners &corners, std::size_t a, std::size_t b, std::size_t c) {
    const Point p = corners.point(a), q = corners.point(b), r = corners.point(c);
    const double ux = q[0] - p[0], uy = q[1] - p[1], vx = r[0] - q[0], vy = r[1] - q[1];
    const double length = std::hypot(ux, uy) * std::hypot(vx, vy);
    return length > 0 ? (ux * vy - uy * vx) / length : 0.0;
}

/// Twice the area of the loop, positive if it turns left, and the length of its longest edge.
std::pair<double, double> aux_area(const Corners &corners, const Loop &loop) {
    double twice = 0, longest = 0;
    const Point o = corners.point(loop[0]);
    for (std::size_t i = 0; i < loop.size(); ++i) {
        const Point a = corners.point(loop[i]), b = corners.point(loop[(i + 1) % loop.size()]);
        twice += (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
        longest = std::max(longest, std::hypot(b[0] - a[0], b[1] - a[1]));
    }
    return {twice, longest};
}

/// Whether the loop is thinner than the distance of two points.
bool aux_flat(const Corners &corners, const Loop &loop) {
    const auto [twice, longest] = aux_area(corners, loop);
    return std::abs(twice) <= 2 * kSame * longest;
}

/// The union of p and q across the edge (p[i], p[i + 1]), which q runs backwards from its corner
/// j; empty if it is not convex or its area is not the sum of the two.
Loop aux_join(const Corners &corners, const Loop &p, std::size_t i, const Loop &q, std::size_t j) {
    // 1. p from the end of the edge round to its start, then q between them
    Loop joined;
    for (std::size_t k = 1; k <= p.size(); ++k) {
        joined.push_back(p[(i + k) % p.size()]);
    }
    for (std::size_t k = 2; k < q.size(); ++k) {
        joined.push_back(q[(j + k) % q.size()]);
    }
    // 2. left turns only, straight corners dropped
    Loop convex;
    for (std::size_t k = 0; k < joined.size(); ++k) {
        const double turn = aux_turn(corners, joined[(k + joined.size() - 1) % joined.size()],
                                     joined[k], joined[(k + 1) % joined.size()]);
        if (turn < -kSame) {
            return {};
        }
        if (turn > kSame) {
            convex.push_back(joined[k]);
        }
    }
    // 3. the union adds nothing and loses nothing
    if (convex.size() < 3) {
        return {};
    }
    const auto [twice, longest] = aux_area(corners, convex);
    const double parts = aux_area(corners, p).first + aux_area(corners, q).first;
    return std::abs(twice - parts) <= 8 * kSame * longest ? convex : Loop{};
}

/// Enters the edges of the loop k.
void aux_enter(Edges &edges, const Loop &loop, std::size_t k) {
    for (std::size_t i = 0; i < loop.size(); ++i) {
        edges[{loop[i], loop[(i + 1) % loop.size()]}] = k;
    }
}

/// Removes the edges of the loop k.
void aux_leave(Edges &edges, const Loop &loop) {
    for (std::size_t i = 0; i < loop.size(); ++i) {
        edges.erase({loop[i], loop[(i + 1) % loop.size()]});
    }
}

/// Joins the loop k with one neighbour, if one gives a convex union.
bool aux_grow(const Corners &corners, std::vector<Loop> &loops, Edges &edges, std::size_t k) {
    for (std::size_t i = 0; i < loops[k].size(); ++i) {
        const std::size_t a = loops[k][i], b = loops[k][(i + 1) % loops[k].size()];
        const auto found = edges.find({b, a});
        if (found == edges.end() || found->second == k) {
            continue;
        }
        const std::size_t other = found->second;
        const Loop &q = loops[other];
        const std::size_t j = std::size_t(std::find(q.begin(), q.end(), b) - q.begin());
        const Loop joined = aux_join(corners, loops[k], i, q, j);
        if (joined.empty()) {
            continue;
        }
        aux_leave(edges, loops[k]);
        aux_leave(edges, q);
        loops[other].clear();
        loops[k] = joined;
        aux_enter(edges, joined, k);
        return true;
    }
    return false;
}


// The Passes --------------------------------------------------------------------------------------

/// The corners of every piece as numbers; a piece without a width gets none.
std::vector<Loop> aux_loops(Corners &corners, const std::vector<Piece> &pieces) {
    std::vector<Loop> loops(pieces.size());
    for (std::size_t k = 0; k < pieces.size(); ++k) {
        for (const Point &x : pieces[k]) {
            loops[k].push_back(corners.number(x));
        }
        // corners that became one are one
        loops[k].erase(std::unique(loops[k].begin(), loops[k].end()), loops[k].end());
        if (loops[k].size() > 1 && loops[k].front() == loops[k].back()) {
            loops[k].pop_back();
        }
        if (loops[k].size() < 3 || aux_flat(corners, loops[k])) {
            loops[k].clear();
        }
    }
    return loops;
}

/// Every loop grows while a neighbour fits, in passes until none does.
void aux_merge_all(const Corners &corners, std::vector<Loop> &loops) {
    Edges edges;
    for (std::size_t k = 0; k < loops.size(); ++k) {
        aux_enter(edges, loops[k], k);
    }
    bool grown = true;
    while (grown) {
        grown = false;
        for (std::size_t k = 0; k < loops.size(); ++k) {
            while (!loops[k].empty() && aux_grow(corners, loops, edges, k)) {
                grown = true;
            }
        }
    }
}

/// The points of the loops that are left.
std::vector<Piece> aux_pieces(const Corners &corners, const std::vector<Loop> &loops) {
    std::vector<Piece> pieces;
    for (const Loop &loop : loops) {
        if (!loop.empty()) {
            Piece piece;
            for (const std::size_t k : loop) {
                piece.push_back(corners.point(k));
            }
            pieces.push_back(std::move(piece));
        }
    }
    return pieces;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Piece> priv_merge(const std::vector<Piece> &pieces) {
    // 1. every piece as the numbers of its corners
    Corners corners;
    std::vector<Loop> loops = aux_loops(corners, pieces);
    // 2. joined while neighbours fit
    aux_merge_all(corners, loops);
    // 3. the points of the pieces that are left
    return aux_pieces(corners, loops);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
