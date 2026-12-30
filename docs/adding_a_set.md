# Adding a set

A set class of your own, written in Python, works with the operations, the plots and the
specifications of CORA++ like a built-in one. It derives from `cora.sets.ContSet` and defines the
methods with a leading underscore that it can answer; the public method (`support_function`)
checks the inputs and calls the one with the underscore.

```python
import numpy as np
import cora
from cora.sets import ContSet, Interval, Zonotope


class Ball(ContSet):
    """The Euclidean ball of a radius r around c."""

    def __init__(self, c, r):
        super().__init__()                     # first, always
        self.c, self.r = np.asarray(c, dtype=float), float(r)

    def _dim(self):
        return len(self.c)

    def _center(self):
        return self.c

    def _support_function(self, d):
        return float(d @ self.c + self.r * np.linalg.norm(d))

    def _interval(self):
        return Interval(self.c - self.r, self.c + self.r)


B = Ball([1.0, 2.0], 0.5)
B.support_function([1.0, 0.0])    # 1.5
B.interval()                      # the box around it
```

| method | returns | needed for |
|---|---|---|
| `_dim()` | the dimension n | everything |
| `_center()` | an array (n) | `center` |
| `_support_function(d)` | the largest `d @ x` over the set | `support_function`, the plots |
| `_interval()` | an `Interval` around the set | `interval` |
| `_project(dims)` | the set in these dimensions | `project`, plots of a set beyond 2D |
| `_vertices()` | an array (points, n) | `vertices` |
| `_rand_point(N, rng)` | an array (N, n) | `rand_point` |
| `_display()` | one line of text | `print` |

A method that is missing raises `NotSupported` with its name when an operation needs it.

An operation of two sets is registered per pair of classes, once for both orders:

```python
def ball_plus_zonotope(ball, Z):
    # an enclosure: the ball replaced by its box
    return Zonotope(ball.c + Z.center, np.vstack([ball.r * np.eye(len(ball.c)), Z.generators]))


cora.sets.register_binary("plus", Ball, Zonotope, ball_plus_zonotope)
S = B + Zonotope([0.0, 0.0], [[1.0, 1.0]])
```

The first argument is `"plus"`, `"intersect"`, `"unite"`, `"convex_hull"`, `"cart_prod"`, or
`"contains"`, `"is_intersecting"`, `"isequal"`, whose function takes a tolerance as its third
argument. `cora.sets.binary_pairs()` lists every pair. In C++, `register_binary` takes the names of
the classes ([architecture.md](architecture.md)).

CORA++ does not check what these methods return: if `_interval` is no enclosure, neither is what is
computed from it.
