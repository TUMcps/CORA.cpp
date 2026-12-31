"""customizable - whether an own method can be registered: a decision for every choice of a name

A parameter that offers names (Zonotope.reduce's `method`) is customizable if a registry stands behind
it. That makes sense where there are several algorithms with different strengths and one can say what
an own result has to satisfy; not for "upper" or "lower". docs/customization.json holds the others:

    fixed    parameters that take no own method, each with its reason
    open     parameters that are to get a table (cora/global/methods.h), each with its group

A new parameter that offers names fails until it has a table or a reason. An entry that no longer
holds fails too. A source with a table must not compare the name with a text beside it.

    python3 scripts/customizable.py    # the counts, and what does not hold
"""

# Authors:       Claude Opus 5.6
# Written:       30-December-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LISTS = "docs/customization.json"

# the options of algorithms that hold a method as an object
METHOD_OPTIONS = {"guard_intersect"}

# a source that holds a table of methods, and a name compared with a text: method == "exact"
TABLE = re.compile(r"\bMethods<")
COMPARED = re.compile(r'\b(?:method|type|opt_method|contraction|split)\s*[!=]=\s*"[^"]+"')


def load(root=ROOT):
    """The lists of docs/customization.json."""
    return json.loads((Path(root) / LISTS).read_text(encoding="utf-8"))


def offered(cora):
    """{"Zonotope.volume:method": names} of every public function with a parameter that offers names."""
    out = {}

    def walk(function, page):
        if isinstance(page, dict):
            values = page.get("values")
            if "name" in page and isinstance(values, list) and values:
                names = [v.get("value") if isinstance(v, dict) else v for v in values]
                out.setdefault(f"{function}:{page['name']}", names)
            for part in page.values():
                walk(function, part)
        elif isinstance(page, list):
            for part in page:
                walk(function, part)

    for name in cora._cora._help_names():
        page = cora.help_json(name)
        if page.get("kind") == "function":
            walk(page["name"], page)
            out.update(offered_by_options(page))
    return out


def offered_by_options(page):
    """{"alg.backward_ae.time": what is allowed} of the options of a function's algorithms: a
    text with a fixed list, or a method as an object (guard_intersect); own algorithms aside."""
    out = {}
    for algorithm in page.get("choices", {}).get("alg", []):
        for option in algorithm["options"] if algorithm["source"] == "built-in" else []:
            text = option["type"] == "str" and "'" in option["allowed"]
            if text or option["name"] in METHOD_OPTIONS:
                out[f"alg.{algorithm['name']}.{option['name']}"] = [option["allowed"] or option["type"]]
    return out


def registered(cora):
    """The parameters behind which a registry stands; an option of an algorithm, too, if the registry of its
    name is one of the function's (guard_intersect)."""
    out = {f"{function}:{r['argument']}" for r in cora.help_json("register")["registries"]
           for function in r["functions"]}
    for key in list(out):
        function, argument = key.split(":")
        if argument in METHOD_OPTIONS:
            algorithms = cora.help_json(function).get("choices", {}).get("alg", [])
            out |= {f"alg.{a['name']}.{argument}" for a in algorithms if a["source"] == "built-in"}
    return out


def compared(root=ROOT):
    """The lines of sources with a table that compare a name with a text, as "file:line"."""
    out = []
    for path in sorted((Path(root) / "src").rglob("*.cpp")):
        text = path.read_text(encoding="utf-8")
        if TABLE.search(text):
            out += [f"{path.relative_to(root).as_posix()}:{i}" for i, line in enumerate(text.split("\n"), 1)
                    if COMPARED.search(line) and not line.lstrip().startswith("//")]
    return out


def problems(offers, tables, lines, lists):
    """What does not hold, as lines of text."""
    fixed, still_open = lists["fixed"], lists["open"]
    out = [f"{key}: offers {', '.join(map(str, names[:4]))}, but nobody decided whether it takes an own method: "
           "give it a table (cora/global/methods.h), or a reason under `fixed`" for key, names in offers.items()
           if key not in tables and key not in fixed and key not in still_open]
    out += [f"{key}: fixed without a reason" for key, reason in fixed.items() if not reason.strip()]
    # entries that no longer hold
    out += [f"{key}: is fixed and open" for key in still_open if key in fixed]
    out += [f"{key}: has a table now; take it off the list" for key in [*fixed, *still_open] if key in tables]
    out += [f"{key}: offers no names; take it off the list" for key in [*fixed, *still_open]
            if key not in offers and key not in tables]
    return out + [f"{line}: compares the name beside its table; make it an entry of the table" for line in lines]


def main():
    import cora
    lists, offers, tables = load(), offered(cora), registered(cora)
    found = problems(offers, tables, compared(), lists)
    print(f"customizable: {len(tables)} with a table, {len(lists['open'])} open, {len(lists['fixed'])} fixed")
    print("\n".join(found))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())

# ----------------------------------------  END OF CODE  ----------------------------------------- #
