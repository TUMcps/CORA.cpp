# Own methods

CORA++ chooses most of its algorithms by name. Wherever that is a choice between real algorithms, you can add your own one and use it like the built-in ones.

```python
import cora
from cora.sets import Zonotope

@cora.register(Zonotope.reduce, "my_box", guarantee="outer")
def my_box(Z, order):
    """The box around Z."""
    return Z.interval().zonotope()

Z = Zonotope([0, 0], [[1, 0], [0, 1], [0.5, 0.5]])
Z.reduce("my_box", 1)          # by its name
Z.reduce(my_box, 1)            # or the function itself, without registering it
```

`cora.choices(Zonotope.reduce, "method")` lists the methods, the built-in ones and yours, with what each is good for. `cora.help("register")` shows an example for everything that can be registered.

## What can be registered

| What | How | More |
| --- | --- | --- |
| a method of a set operation | `cora.register(Zonotope.reduce, "name")` | `f` gets the arguments of the operation, or the first ones |
| an algorithm of a system | `cora.register(LinearSys.reach, "name")` | [adding_an_algorithm.md](adding_an_algorithm.md) |
| a strategy of the network verifier | `cora.register(NeuralNetwork.verify, "name", "bounding_method")` | [nn_verification.md](nn_verification.md) |
| an array library | `cora.register(cora.backend, "name")` | `cora.help("register_backend")` |
| a pair of set classes | `cora.sets.register_binary` | `cora.help("register_binary")` |
| a solver of linear programs | `with cora.linprog_solver(solve):` | [linear_programs.md](linear_programs.md) |
| the reduction inside `reach` | `with cora.reduction(method):` | below |
| the guard intersection of hybrid systems | `cora.register(HybridAutomaton.reach, "name", argument="guard_intersect")` | below |

## What CORA++ checks, and what it does not

- The result of an own method is checked for its type, its dimension and its size. **That it is right is not checked**: an "outer" reduction that loses a point goes unnoticed.
- `guarantee` is your promise ("outer", "inner" or "exact"). It is shown in the lists and changes nothing else.
- An own method never counts as proven. Where a result says so (`proven`), it is false, and `trusted` names the method.
- A built-in name is never replaced; `replace=True` replaces a method of your own, for notebooks.

## The reduction inside reach

```python
with cora.reduction(my_box):       # or a name, such as "pca"
    R = sys.reach(problem, alg)
R.proven, R.trusted                # False, "my_box"
```

In the block, every zonotope that an algorithm reduces to an order is reduced by the method, for all kinds of systems. The proofs are for Girard's method, the default, so with another one (also a built-in one) the result is not proven. If the method served no set of the run, a warning says so: the sets stayed below the order, or the algorithm has a reduction of its own (`alg.Adaptive`). Polynomial zonotopes keep their reduction.

## The guard intersection of hybrid systems

```python
@cora.register(HybridAutomaton.reach, "whole", argument="guard_intersect")
def whole(sets, guard):            # the box of all sets, not cut
    boxes = [S.interval() for S in sets]
    return functools.reduce(lambda I, J: I.unite(J), boxes).zonotope()

R = HA.reach(X0, t_final=2.0, time_step=0.01, guard_intersect="whole")
R.proven, R.trusted                # False, "whole"
```

The method gets the neighbouring sets that meet a guard, and the guard, a polytope. It returns a set that holds their states in the guard, or `None` if there are none; a missing state goes unnoticed. A third argument has the `location` and the `input`. Guards that are level sets keep their own method.

## In C++

```cpp
cora::sets::methods::zonotope_reduce().add("my_box", [](const Zonotope &Z) {
    return Z.interval().zonotope();
});
Zonotope Zred = Z.reduce("my_box", 1);

ReductionScope scope("my_box");    // the reduction inside reach, until the scope ends
```

## For developers: a new operation

An operation that chooses a method by name holds its methods in a table (`cora/global/methods.h`); `src/sets/zonotope/methods/zonotope_reduce.cpp` is the example. `python3 scripts/customizable.py` lists every parameter that offers names: it has a table, or a reason in `docs/customization.json` why it takes no own method. A new one without either fails the test.
