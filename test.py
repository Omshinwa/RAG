"""Print the direct children of a function node, field by field."""
import ast

SRC = '''\
@deco
def f(a: int) -> str:
    x = 1
    return x
'''

fn = ast.parse(SRC).body[0]
print(f"node: {type(fn).__name__}, lines {fn.lineno}-{fn.end_lineno}")
# iter_child_nodes walks the fields in this order, not in source order
print(f"fields: {fn._fields}\n")

print(f"{'field':15} {'type':10} {'kind':5} {'line':4}  source")
for field, value in ast.iter_fields(fn):
    for child in value if isinstance(value, list) else [value]:
        if not isinstance(child, ast.AST):
            continue  # plain values: name "f", None, ...
        kind = ("stmt" if isinstance(child, ast.stmt)
                else "expr" if isinstance(child, ast.expr) else "other")
        line = getattr(child, "lineno", None)
        print(f"{field:15} {type(child).__name__:10} {kind:5} {line!s:4}  "
              f"{ast.get_source_segment(SRC, child)!r}")

# what's inside the 'arguments' node (it has no position itself)
print("\ninside 'arguments':")
for arg in fn.args.args:
    print(f"  ast.arg {arg.arg!r} line={arg.lineno}, "
          f"annotation={ast.get_source_segment(SRC, arg.annotation)!r}")

kids = [n for n in ast.iter_child_nodes(fn)
        if isinstance(n, (ast.stmt, ast.excepthandler))]
print("\nkids kept by the chunker:", [type(k).__name__ for k in kids])

# match: the statement has positions, its cases don't
MATCH = '''\
match x:
    case 1:
        a = 1
'''
m = ast.parse(MATCH).body[0]
case = m.cases[0]
print(f"\nMatch: lineno={m.lineno} end_lineno={m.end_lineno}")
print(f"match_case: has lineno? {hasattr(case, 'lineno')}, "
      f"its body: {[type(s).__name__ for s in case.body]} "
      f"line={case.body[0].lineno}")
