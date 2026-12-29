from sqlalchemy.dialects.postgresql.base import PGBit
from sqlalchemy.types import TypeDecorator, Float
from sqlalchemy import Operators
from typing import Any, cast


class BIT(TypeDecorator[Any]):
    impl = PGBit
    cache_ok = True

    def __init__(self, length: int | None = None, varying: bool = False) -> None:
        super().__init__(length=length, varying=varying)
        # Include both options in SQLAlchemy's statement cache key
        self.length = cast(PGBit, self.impl).length
        self.varying = varying

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        if dialect.__class__.__name__ == 'PGDialect_asyncpg' and isinstance(value, str):
            import asyncpg
            return asyncpg.BitString(value)  # type: ignore
        return value

    class Comparator(TypeDecorator.Comparator[Any]):  # type: ignore
        def hamming_distance(self, other: object, /) -> Operators:
            return self.op('<~>', return_type=Float)(other)

        def jaccard_distance(self, other: object, /) -> Operators:
            return self.op('<%>', return_type=Float)(other)

    comparator_factory = Comparator  # type: ignore
