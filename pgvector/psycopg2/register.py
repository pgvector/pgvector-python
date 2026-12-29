import psycopg2
from psycopg2.extensions import connection, cursor
from .halfvec import register_halfvec_info
from .sparsevec import register_sparsevec_info
from .vector import register_vector_info


# note: register_adapter is always global
def register_vector(conn_or_curs: connection | cursor, /, *, globally: bool = False, arrays: bool = True) -> None:
    conn = conn_or_curs if isinstance(conn_or_curs, connection) else conn_or_curs.connection
    cur = conn.cursor(cursor_factory=cursor)
    scope = None if globally else conn_or_curs

    # Resolve each base type on the search path and use its own array type.
    cur.execute("SELECT typname, oid, typarray FROM pg_type WHERE oid IN (to_regtype('vector'), to_regtype('halfvec'), to_regtype('sparsevec'))")
    type_info = {name: (oid, array_oid if arrays else None) for name, oid, array_oid in cur.fetchall()}

    if 'vector' not in type_info:
        raise psycopg2.ProgrammingError('vector type not found in the database')

    register_vector_info(*type_info['vector'], scope)

    if 'halfvec' in type_info:
        register_halfvec_info(*type_info['halfvec'], scope)

    if 'sparsevec' in type_info:
        register_sparsevec_info(*type_info['sparsevec'], scope)
