import ast
import copy
import textwrap
from typing import List
from transformation import Transformation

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

    def __init__(self, loop_var: str) -> None:
        self.loop_var = loop_var
        self.candidates: list[ast.Subscript] = []

    def visit_For(self, node: ast.For) -> None:
        # Do not analyze inside a nested loop while processing
        # the current loop.
        return

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.ctx, ast.Load):
            index_uses = NameUseFinder()
            index_uses.visit(node.slice)

            if self.loop_var not in index_uses.uses:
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

        loop_var = node.target.id

        # Find invariant loaded subscripts in direct, non-loop statements.
        finder = InvariantSubscriptFinder(loop_var)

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

        if not unique_candidates:
            return node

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


# Tests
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


if __name__ == "__main__":
    test_hoister_extracts_spik()
