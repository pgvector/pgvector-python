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

    # use to_regtype to get first matching type in search path
    cur.execute("SELECT to_regtype('vector')::oid, to_regtype('vector[]')::oid, to_regtype('halfvec')::oid, to_regtype('halfvec[]')::oid, to_regtype('sparsevec')::oid, to_regtype('sparsevec[]')::oid")
    vector_oid, vector_array_oid, halfvec_oid, halfvec_array_oid, sparsevec_oid, sparsevec_array_oid = cur.fetchone()

    if vector_oid is None:
        raise psycopg2.ProgrammingError('vector type not found in the database')

    register_vector_info(vector_oid, vector_array_oid if arrays else None, scope)

    if halfvec_oid is not None:
        register_halfvec_info(halfvec_oid, halfvec_array_oid if arrays else None, scope)

    if sparsevec_oid is not None:
        register_sparsevec_info(sparsevec_oid, sparsevec_array_oid if arrays else None, scope)
