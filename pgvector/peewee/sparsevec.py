from peewee import Cast, Expression, Node
from typing import Any
from ._base import BaseVectorField
from .. import SparseVector


class SparseVectorField(BaseVectorField):
    field_type = 'sparsevec'

    def __init__(self, dimensions: int | None = None, *args: Any, **kwargs: Any) -> None:
        self.dimensions = dimensions
        super().__init__(*args, **kwargs)

    def get_modifiers(self) -> list[int] | None:
        return [self.dimensions] if self.dimensions else None

    def db_value(self, value: Any) -> str | None:
        return SparseVector._to_db(value)

    def python_value(self, value: Any) -> SparseVector | None:
        return SparseVector._from_db(value)

    def case_value(self, value: Any) -> Any:
        return Cast(self.to_value(value), 'sparsevec')

    def _distance(self, op: str, vector: object, /) -> Expression:
        rhs = vector if isinstance(vector, Node) else self.to_value(vector)
        return Expression(lhs=self, op=op, rhs=rhs)

    def l2_distance(self, vector: object, /) -> Expression:
        return self._distance('<->', vector)

    def max_inner_product(self, vector: object, /) -> Expression:
        return self._distance('<#>', vector)

    def cosine_distance(self, vector: object, /) -> Expression:
        return self._distance('<=>', vector)

    def l1_distance(self, vector: object, /) -> Expression:
        return self._distance('<+>', vector)
