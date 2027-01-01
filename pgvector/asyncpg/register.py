from asyncpg import Connection
from typing import Any
from .. import Vector, HalfVector, SparseVector


def _encode(value: Any, cls: type[Vector] | type[HalfVector] | type[SparseVector]) -> bytes:
    # SQLAlchemy's bind processors pass the text representation.
    if isinstance(value, str):
        return cls.from_text(value).to_binary()
    if isinstance(value, cls):
        return value.to_binary()
    return cls(value).to_binary()


async def register_vector(conn: Connection, /, *, schema: str = 'public') -> None:
    await conn.set_type_codec(
        'vector',
        schema=schema,
        encoder=lambda v: _encode(v, Vector),
        decoder=Vector.from_binary,
        format='binary'
    )

    try:
        await conn.set_type_codec(
            'halfvec',
            schema=schema,
            encoder=lambda v: _encode(v, HalfVector),
            decoder=HalfVector.from_binary,
            format='binary'
        )

        await conn.set_type_codec(
            'sparsevec',
            schema=schema,
            encoder=lambda v: _encode(v, SparseVector),
            decoder=SparseVector.from_binary,
            format='binary'
        )
    except ValueError as e:
        if not str(e).startswith('unknown type:'):
            raise e
