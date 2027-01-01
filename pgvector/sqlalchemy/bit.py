from sqlalchemy.dialects.postgresql.base import PGBit
from sqlalchemy.types import TypeDecorator, Float, String
from sqlalchemy import Dialect, Operators
from typing import Any
from .. import Bit


class BIT(TypeDecorator[Any]):
    impl = PGBit
    cache_ok = True
    _string = String()

    @staticmethod
    def _to_text(value: Any) -> Any:
        if isinstance(value, Bit):
            return value.to_text()
        if isinstance(value, str):
            # Convert str subclasses (e.g. postgresql.BitString) to plain str
            return str(value)
        if value is not None and value.__class__.__module__.startswith('asyncpg') and value.__class__.__name__ == 'BitString':
            return value.as_string()
        return value

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        value = self._to_text(value)
        if dialect.__class__.__name__ == 'PGDialect_asyncpg' and isinstance(value, str):
            import asyncpg
            return asyncpg.BitString(value)  # type: ignore
        return value

    def literal_processor(self, dialect: Dialect) -> Any:
        string_literal_processor = self._string._cached_literal_processor(dialect)

        def process(value: Any) -> Any:
            return string_literal_processor(self._to_text(value))  # type: ignore
        return process

    class Comparator(TypeDecorator.Comparator[Any]):  # type: ignore
        def hamming_distance(self, other: object, /) -> Operators:
            return self.op('<~>', return_type=Float)(other)

        def jaccard_distance(self, other: object, /) -> Operators:
            return self.op('<%>', return_type=Float)(other)

    comparator_factory = Comparator  # type: ignore
