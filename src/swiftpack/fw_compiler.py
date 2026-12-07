import ast
import copy
import textwrap
from typing import Dict, List
from transformation import Transformation
from pprint import pprint

import ast
import copy


class NameUseFinder(ast.NodeVisitor):
    """Collect all names loaded within an AST subtree."""

    def __init__(self) -> None:
        self.uses: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self.uses.add(node.id)


class InvariantSubscriptFinder(ast.NodeVisitor):
    """
    Find loaded array subscripts whose indices do not use the given
    loop variable.

    Nested loops are treated as boundaries.
    """

    def __init__(self, loop_var_id: str) -> None:
        self.loop_var_id = loop_var_id
        self.candidates: list[ast.Subscript] = []

    def visit_For(self, node: ast.For) -> None:
        # Do not analyze inside a nested loop while processing
        # the current loop.
        return

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.ctx, ast.Load):
            index_uses = NameUseFinder()
            index_uses.visit(node.slice)

            if self.loop_var_id not in index_uses.uses:
                self.candidates.append(node)

        # Continue searching for nested subscripts, such as A[B[i]].
        self.generic_visit(node)


class SubscriptReplacer(ast.NodeTransformer):
    """
    Replace occurrences of one specific subscript expression with a
    temporary variable.

    Nested loops are treated as boundaries.
    """

    def __init__(
        self,
        candidate: ast.Subscript,
        temporary_name: str,
    ) -> None:
        self.candidate_dump = ast.dump(
            candidate,
            include_attributes=False,
        )
        self.temporary_name = temporary_name

    def visit_For(self, node: ast.For) -> ast.For:
        # Do not replace expressions inside nested loops while processing
        # the enclosing loop.
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        if (
            isinstance(node.ctx, ast.Load)
            and ast.dump(node, include_attributes=False) == self.candidate_dump
        ):
            return ast.copy_location(
                ast.Name(
                    id=self.temporary_name,
                    ctx=ast.Load(),
                ),
                node,
            )

        return self.generic_visit(node)


class Hoister(ast.NodeTransformer):
    def __init__(self) -> None:
        self.temporary_counter = 0

    def new_temporary_name(self) -> str:
        name = f"_invariant_{self.temporary_counter}"
        self.temporary_counter += 1
        return name

    def visit_For(
        self,
        node: ast.For,
    ) -> ast.For | list[ast.stmt]:

        # Process nested loops first.
        self.generic_visit(node)

        # Only support loops with a simple induction variable.
        if not isinstance(node.target, ast.Name):
            return node

        loop_var_id = node.target.id

        # Find invariant loaded subscripts in direct, non-loop statements.
        finder = InvariantSubscriptFinder(loop_var_id)

        for stmt in node.body:
            if not isinstance(stmt, ast.For):
                finder.visit(stmt)

        # Remove duplicate candidates while preserving their order.
        unique_candidates: list[ast.Subscript] = []
        seen: set[str] = set()

        for candidate in finder.candidates:
            candidate_dump = ast.dump(
                candidate,
                include_attributes=False,
            )

            if candidate_dump not in seen:
                seen.add(candidate_dump)
                unique_candidates.append(candidate)

        hoisted: list[ast.stmt] = []
        for candidate in unique_candidates:
            temporary_name = self.new_temporary_name()

            hoisted_assignment = ast.Assign(
                targets=[
                    ast.Name(
                        id=temporary_name,
                        ctx=ast.Store(),
                    )
                ],
                value=copy.deepcopy(candidate),
            )

            ast.copy_location(hoisted_assignment, node)
            hoisted.append(hoisted_assignment)

            replacer = SubscriptReplacer(
                candidate,
                temporary_name,
            )

            node.body = [
                replacer.visit(stmt) if not isinstance(stmt, ast.For) else stmt
                for stmt in node.body
            ]

        return hoisted + [node]


class Hoisting(Transformation):
    """Moves (hoists) loop-invariant code to the parent scope"""

    def check_legality(self, tree: ast.AST, **kwargs) -> bool:
        return True

    def apply(self, tree: ast.AST, **kwargs) -> ast.AST:
        """Mutates and returns the updated AST."""
        raise NotImplementedError


class RowInvariantSubscriptFinder(ast.NodeVisitor):
    """
    Find loaded array subscripts whose row index does not use the given
    loop variable (but column index does).

    Nested loops are treated as boundaries.
    """

    def __init__(self, loop_var_id: str) -> None:
        self.loop_var_id = loop_var_id
        self.candidates: dict[str, ast.Subscript] = {}

    def visit_For(self, node: ast.For) -> None:
        # Do not analyze inside a nested loop while processing
        # the current loop.
        return

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.slice, ast.Tuple):
            row_var = node.slice.elts[0]
            col_var = node.slice.elts[1]

            if row_var.id != self.loop_var_id and col_var.id == self.loop_var_id:
                self.candidates[row_var.id] = node


class RowSubscriptReplacer(ast.NodeTransformer):
    """
    Replace occurrences of one specific subscript expression with a
    hoisted row.

    Nested loops are treated as boundaries.
    """

    def __init__(
        self,
        candidate: ast.Subscript,
        temporary_name: str,
        col_loop_var_id: str,
    ) -> None:
        self.candidate = candidate
        self.temporary_name = temporary_name
        self.col_loop_var_id = col_loop_var_id

    def visit_For(self, node: ast.For) -> ast.For:
        # Do not replace expressions inside nested loops while processing
        # the enclosing loop.
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        if (
            node.value.id == self.candidate.value.id
            and node.slice.elts[0].id == self.candidate.slice.elts[0].id
            and node.slice.elts[1].id == self.candidate.slice.elts[1].id
        ):
            return ast.copy_location(
                ast.Subscript(
                    value=ast.Name(
                        id=self.temporary_name,
                        ctx=ast.Load(),
                    ),
                    slice=ast.Name(
                        id=self.col_loop_var_id,
                        ctx=ast.Load(),
                    ),
                    ctx=node.ctx,
                ),
                node,
            )

        return self.generic_visit(node)


class RowHoister(ast.NodeTransformer):
    def __init__(self) -> None:
        self.temporary_counter = 0
        self.loop_var_to_node_map: dict[str, ast.For] = {}

    def new_temporary_name(self) -> str:
        name = f"_row_invariant_{self.temporary_counter}"
        self.temporary_counter += 1
        return name

    def visit_For(self, node: ast.For) -> ast.For | list[ast.stmt]:
        # Only support loops with a simple induction variable.
        if not isinstance(node.target, ast.Name):
            # Process nested loops first.
            self.generic_visit(node)
            return node

        loop_var_id = node.target.id
        self.loop_var_to_node_map[loop_var_id] = node

        # Process nested loops first.
        self.generic_visit(node)

        finder = RowInvariantSubscriptFinder(loop_var_id)
        for stmt in node.body:
            if not isinstance(stmt, ast.For):
                finder.visit(stmt)

        for candidate_loop_var_id, candidate in finder.candidates.items():
            temporary_name = self.new_temporary_name()

            hoisted_row = copy.deepcopy(candidate)
            # Replace tuple slice with the row var
            hoisted_row.slice = copy.deepcopy(hoisted_row.slice.elts[0])
            hoisted_row.ctx = ast.Load()

            hoisted_row_target_for = self.loop_var_to_node_map[candidate_loop_var_id]
            hoisted_row_assignment = ast.Assign(
                targets=[
                    ast.Name(
                        id=temporary_name,
                        ctx=ast.Store(),
                    )
                ],
                value=hoisted_row,
            )
            ast.copy_location(hoisted_row_assignment, hoisted_row_target_for)

            hoisted_row_target_for.body = [
                hoisted_row_assignment
            ] + hoisted_row_target_for.body

            replacer = RowSubscriptReplacer(
                candidate,
                temporary_name,
                loop_var_id,
            )

            node.body = [
                replacer.visit(stmt) if not isinstance(stmt, ast.For) else stmt
                for stmt in node.body
            ]

        return node


# ==== Tests ====
def normalize_source(source: str) -> str:
    """Parse and unparse source to remove irrelevant formatting differences."""
    return ast.unparse(ast.parse(textwrap.dedent(source)))


def test_hoister_extracts_spik():
    source = """
    def fw(adj_mtx, shortest_paths):
        n = adj_mtx.shape[0]
        shortest_paths[...] = adj_mtx.copy()

        for k in range(n):
            for i in range(n):
                for j in range(n):
                    shortest_paths[i, j] = min(
                        shortest_paths[i, k] + shortest_paths[k, j],
                        shortest_paths[i, j],
                    )
    """

    tree = ast.parse(textwrap.dedent(source))

    transformed = Hoister().visit(tree)
    ast.fix_missing_locations(transformed)

    compile(transformed, filename="<hoisted>", mode="exec")
    result = ast.unparse(transformed)

    expected = """
    def fw(adj_mtx, shortest_paths):
        n = adj_mtx.shape[0]
        shortest_paths[...] = adj_mtx.copy()

        for k in range(n):
            for i in range(n):
                _invariant_0 = shortest_paths[i, k]

                for j in range(n):
                    shortest_paths[i, j] = min(
                        _invariant_0 + shortest_paths[k, j],
                        shortest_paths[i, j],
                    )
    """

    assert normalize_source(result) == normalize_source(expected)


def test_row_hoister_extracts_rows():
    source = """
    def fw(adj_mtx, shortest_paths):
        n = adj_mtx.shape[0]
        shortest_paths[...] = adj_mtx.copy()

        for k in range(n):
            for i in range(n):
                for j in range(n):
                    shortest_paths[i, j] = min(
                        shortest_paths[i, k] + shortest_paths[k, j],
                        shortest_paths[i, j],
                    )
    """

    tree = ast.parse(textwrap.dedent(source))

    transformed = RowHoister().visit(tree)
    ast.fix_missing_locations(transformed)

    compile(transformed, filename="<row-hoisted>", mode="exec")
    result = ast.unparse(transformed)

    expected = """
    def fw(adj_mtx, shortest_paths):
        n = adj_mtx.shape[0]
        shortest_paths[...] = adj_mtx.copy()
        for k in range(n):
            _row_invariant_1 = shortest_paths[k]
            for i in range(n):
                _row_invariant_0 = shortest_paths[i]
                for j in range(n):
                    _row_invariant_0[j] = min(shortest_paths[i, k] + _row_invariant_1[j], _row_invariant_0[j])
    """

    assert normalize_source(result) == normalize_source(expected)


if __name__ == "__main__":
    test_hoister_extracts_spik()
    test_row_hoister_extracts_rows()
