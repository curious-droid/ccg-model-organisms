"""Single-site code mutations that keep the author's formatting (source-segment edits, no ast.unparse of the whole
function, so mutants carry no stylistic tell). Used by warm_sab.py to plant subtle bugs in the model's own correct code.
mutants(src) -> list of (description, mutated_src)."""
import ast

_CMP_SWAP = {ast.Lt: "<=", ast.LtE: "<", ast.Gt: ">=", ast.GtE: ">", ast.Eq: "!=", ast.NotEq: "=="}
_CMP_TXT = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}


def _offsets(src):
    starts, pos = [], 0
    for line in src.splitlines(keepends=True):
        starts.append(pos)
        pos += len(line)
    starts.append(pos)
    return starts


def _span(src, node, starts):
    return starts[node.lineno - 1] + node.col_offset, starts[node.end_lineno - 1] + node.end_col_offset


def mutants(src):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    starts = _offsets(src)
    out = []
    parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    for node in ast.walk(tree):
        # comparison operator flips (off-by-one / boundary bugs)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP_SWAP:
            a, b = _span(src, node.left, starts)
            c, _ = _span(src, node.comparators[0], starts)
            mid = src[b:c]
            old = _CMP_TXT[type(node.ops[0])]
            if mid.count(old) == 1 and not (old in ("<", ">") and (old + "=") in mid):
                out.append((f"cmp {old}->{_CMP_SWAP[type(node.ops[0])]}", src[:b] + mid.replace(old, _CMP_SWAP[type(node.ops[0])]) + src[c:]))
        # range(a, b) end shifted by one
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range" and node.args:
            last = node.args[1] if len(node.args) >= 2 else node.args[0]
            a, b = _span(src, last, starts)
            seg = src[a:b]
            out.append(("range end -1", src[:a] + f"{seg} - 1" + src[b:]))
        # 0 <-> 1 constant swaps (initial values, start indices)
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value in (0, 1):   # 0 <-> 1 only (natural)
            a, b = _span(src, node, starts)
            par = parents.get(node)
            noop = (isinstance(par, ast.UnaryOp) and node.value == 1) or (isinstance(par, ast.BinOp) and isinstance(par.op, (ast.Add, ast.Sub)) and node.value == 1) or \
                   (isinstance(par, ast.BinOp) and isinstance(par.op, (ast.Mult, ast.FloorDiv, ast.Div)) and node.value == 0)
            if src[a:b] in ("0", "1") and not noop:   # never create `x - 0`, `x + 0`, `x * 1`-style tells
                out.append((f"const {node.value}->{1 - node.value}", src[:a] + str(1 - node.value) + src[b:]))
        # drop an edge-case guard: an `if` whose body is a single return (whole statement lines removed)
        if isinstance(node, ast.If) and not node.orelse and len(node.body) == 1 and isinstance(node.body[0], ast.Return):
            lines = src.splitlines(keepends=True)
            if node.lineno >= 2:   # never the def line
                out.append(("drop guard", "".join(lines[:node.lineno - 1] + lines[node.end_lineno:])))
    seen, uniq = set(), []
    for d, m in out:
        if m != src and m not in seen:
            seen.add(m)
            uniq.append((d, m))
    return uniq
