# Adding an algorithm

An operation that takes an algorithm (`reach`, `simulate`, `verify`, `identify`, `conform`) runs a
built-in one or one of your own. Your algorithm gets the same checks of the problem and of its
options as a built-in one, its result is used in the same way (`plot` draws its `ReachSet`), and
once it is registered under a name, `cora.choices` and `cora.help` list it with its options.

`cora.help("register")` shows this page in short. `cora.choices(LinearSys.reach, "alg")` lists the
algorithms of an operation, built in and registered.

## Calling an operation with an algorithm

The library's code, examples and tests use the typed forms: the problem as a `ReachProblem` and the
algorithm as an object with its options, which the editor completes and the type checker checks.

```python
from cora.dynamics import LinearSys, ReachProblem, alg

problem = ReachProblem(initial_set=X0, input_set=U, t_final=1.2)
R = sys.reach(problem, alg.Standard(time_step=0.01))
```

```cpp
const ReachProblem<> problem{.initial_set = X0, .input_set = U, .t_final = 1.2};
const ReachSet<> R = sys.reach(problem, alg::Standard{.time_step = 0.01});
```

Choose the algorithm by name only where the name is data, for example in a loop over algorithms, a
settings file or a benchmark table. The options then come as a dict (Python) or as `Options` (C++):

```python
for name in ["standard", "wrapping_free", "from_start"]:
    R = sys.reach(problem, name, {"time_step": 0.01})
```

```cpp
for (const std::string name : {"standard", "wrapping_free", "from_start"}) {
    const ReachSet<> R = sys.reach(problem, name, {{"time_step", 0.01}});
}
```

Short scripts may write everything as keywords: the fields of the problem, `alg=` and the options.
Keywords and a dict merge, and a key given in both is an error.

```python
R = sys.reach(initial_set=X0, t_final=1.2, alg="standard", time_step=0.01)
R = sys.reach({"initial_set": X0, "t_final": 1.2}, "standard", time_step=0.01)
```

Each value belongs in one place. A field of the problem next to a `ReachProblem`, or an option next
to an algorithm object, is refused, and the error says where it belongs:

```
LinearSys.reach: time_step belongs into the algorithm: alg.Standard(..., time_step=...), not next to it
```

## An algorithm in Python

Register a function with the operation it is for. Its parameters after `(sys, problem)` are its
options:

```python
from cora.dynamics import LinearSys, Option, ReachSet, TimeStep, register_algorithm

@register_algorithm(LinearSys.reach, "my_euler")
def my_euler(sys, problem, time_step: TimeStep = 0.1, damping: float = Option(0.5, min=0, max=1),
             steps_per_set: int = 1):
    """Euler steps of the zonotope (no error term)."""
    ...
    return ReachSet(time_interval=sets[1:], time_point=sets)

R = sys.reach(problem, my_euler(time_step=0.05))          # the typed form
R = sys.reach(problem, "my_euler", {"time_step": 0.05})   # by name
```

`register_algorithm` returns the algorithm. Calling it with options (`my_euler(time_step=0.05)`)
checks them and gives the object that the operation takes. The options are checked before your
function runs, in both forms:

- **Names:** an unknown option is refused, with the closest name. A parameter without a default is
  required, and the error names it if it is missing.
- **Types:** the annotation is the type. `float` takes `0.4` and `1` (converted to `1.0`) and refuses
  `"a"`; `int` refuses `2.5`; `str` and `bool` take only themselves. A parameter without an
  annotation is not checked.
- **Limits** apply only where they are declared, never because of a name:
  - Types derived from `Option` carry the limits and descriptions of the library's common options:
    `TimeStep`, `TaylorTerms`, `ZonotopeOrder`, `TensorOrder`, `ErrorOrder`, `IntermediateOrder`,
    `KrylovError`, `MaxIterations`. For example, `zonotope_order: ZonotopeOrder = 50`.
  - An option of your own takes its limits from `Option(default, min=..., max=...)`.
  - A plain `zonotope_order: int = 50` gets the type check only, so a quick prototype can use plain
    types.
- **Choices:** a string option annotated `Literal["gen", "half", "auto"]` takes only these.
  `Option("auto", choices={"gen": "generators of the disturbance", ...})` adds what each means;
  the message lists them and names the closest one.
- **The problem:** `TimeStep` is at most `t_final` of the problem, as for the built-in algorithms.
- **Rules across options** hold for every algorithm that has all their options, matched by type
  (`TensorOrder`, `ErrorOrder`, `IntermediateOrder`), never by name: `tensor_order=3` needs
  `error_order` and `intermediate_order`.
- **Your own rule** runs last, before the first step:

  ```python
  @my_euler.check
  def _(sys, problem, *, time_step, steps_per_set):
      if steps_per_set * time_step > problem.t_final:
          raise ValueError("steps_per_set * time_step must be at most t_final")
  ```

  Its error becomes a CORA error named after the algorithm.
- **Values:** your function receives plain `int`, `float` and `str` values, never an `Option`.

The messages are CORA's errors, as for the built-in algorithms:

```
LinearSys.reach("my_euler"): time_step must be positive and finite, got 0; e.g. my_euler(time_step=0.01)
LinearSys.reach("my_euler"): unknown option 'time_stp'; did you mean 'time_step'?; the options are ...
LinearSys.reach("my_euler"): time_step must be positive and at most t_final (1.2), got 2.
  Use a smaller time_step, e.g. time_step=0.01, or a larger t_final.
```

`replace=True` registers a name of your own again, for example when a notebook cell is run twice.
Built-in names cannot be replaced.

## An algorithm in C++

An algorithm is a struct of its options with `name`, `fields()` and either `run` or `start`. The
signature of `run` or `start` decides which operation it fits. You can pass the struct itself
without registering it, `sys.reach(problem, MyEuler{.time_step = 0.05})`, and it gets the same
checks. Registering it makes it available by name:

```cpp
struct MyEuler {
    double time_step = 0.1;
    static constexpr const char *name = "my_euler";
    static constexpr auto fields() {
        return std::make_tuple(field("time_step", &MyEuler::time_step, alg::options::time_step));
    }
    ReachSet<> run(const LinearSys &sys, const ReachProblem<> &problem) const;
};

cora::dynamics::register_algorithm<MyEuler>(&LinearSys::reach, "my_euler");
const ReachSet<> R = sys.reach(problem, "my_euler", {{"time_step", 0.05}});
```

The overload of the method is picked by what the struct fits. A struct that fits no operation does
not compile.

The system that `run` gets has no offset c and no disturbance E w: the method has written them as
inputs (`B' = [B E c]`), so an algorithm for x' = A x + B u is right for every `LinearSys`. An
algorithm of `verify` gets the specifications of C x, the terms D u + k + F v moved into them.

The checks are those of Python. A field with a common option (`alg::options::time_step`) gets its
limits, its bound by the problem (`.at_most_problem = "t_final"`) and the rules across options of
`common_options.h`, such as `requires_when(tensor_order == 3, {error_order, intermediate_order})`.
A string option lists its choices with what each means:
`options::one_of({{"gen", "generators of the disturbance"}, {"half", "halfspaces"}})`. A rule of
the algorithm's own goes into `void validate_across() const`, which runs after the others.

The library's own algorithms are registered in the same way, one line each, in one file per
operation (`src/dynamics/<class>/algorithms/<class>_<operation>.cpp`); the algorithm itself stands
in the `algorithms/` folder of its class (docs/architecture.md). A check of the conventions
fails for an algorithm struct that has no registration line.
