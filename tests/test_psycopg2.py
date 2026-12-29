from pgvector import HalfVector, SparseVector, Vector
from pgvector.psycopg2 import register_vector
import psycopg2
from psycopg2.extras import DictCursor, RealDictCursor, NamedTupleCursor
from psycopg2.pool import ThreadedConnectionPool
import pytest
from .conftest import numpy as np

conn = psycopg2.connect(dbname='pgvector_python_test')
conn.autocommit = True

cur = conn.cursor()
cur.execute('CREATE EXTENSION IF NOT EXISTS vector')
cur.execute('DROP TABLE IF EXISTS psycopg2_items')
cur.execute('CREATE TABLE psycopg2_items (id bigserial PRIMARY KEY, embedding vector(3), half_embedding halfvec(3), binary_embedding bit(3), sparse_embedding sparsevec(3), embeddings vector[], half_embeddings halfvec[], sparse_embeddings sparsevec[])')

register_vector(cur)


class TestPsycopg2:
    def setup_method(self) -> None:
        cur.execute('DELETE FROM psycopg2_items')

    def test_vector(self) -> None:
        embedding = Vector([1.5, 2, 3])
        embedding2 = None
        cur.execute('INSERT INTO psycopg2_items (embedding) VALUES (%s), (%s)', (embedding, embedding2))

        cur.execute('SELECT embedding FROM psycopg2_items ORDER BY id')
        res = cur.fetchall()
        assert res[0][0] == embedding
        assert res[1][0] is None

    def test_vector_numpy(self) -> None:
        if np is None:
            pytest.skip('NumPy required')

        embedding = np.array([1.5, 2, 3])
        cur.execute('INSERT INTO psycopg2_items (embedding) VALUES (%s), (NULL)', (embedding,))

        cur.execute('SELECT embedding FROM psycopg2_items ORDER BY id')
        res = cur.fetchall()
        assert res[0][0] == Vector(embedding)
        assert res[1][0] is None

    def test_halfvec(self) -> None:
        embedding = HalfVector([1.5, 2, 3])
        cur.execute('INSERT INTO psycopg2_items (half_embedding) VALUES (%s), (NULL)', (embedding,))

        cur.execute('SELECT half_embedding FROM psycopg2_items ORDER BY id')
        res = cur.fetchall()
        assert res[0][0] == embedding
        assert res[1][0] is None

    def test_bit(self) -> None:
        embedding = '101'
        cur.execute('INSERT INTO psycopg2_items (binary_embedding) VALUES (%s), (NULL)', (embedding,))

        cur.execute('SELECT binary_embedding FROM psycopg2_items ORDER BY id')
        res = cur.fetchall()
        assert res[0][0] == embedding
        assert res[1][0] is None

    def test_sparsevec(self) -> None:
        embedding = SparseVector([1.5, 2, 3])
        cur.execute('INSERT INTO psycopg2_items (sparse_embedding) VALUES (%s), (NULL)', (embedding,))

        cur.execute('SELECT sparse_embedding FROM psycopg2_items ORDER BY id')
        res = cur.fetchall()
        assert res[0][0] == embedding
        assert res[1][0] is None

    def test_vector_array(self) -> None:
        embeddings = [Vector([1.5, 2, 3]), Vector([4.5, 5, 6])]
        cur.execute('INSERT INTO psycopg2_items (embeddings) VALUES (%s::vector[])', (embeddings,))

        cur.execute('SELECT embeddings FROM psycopg2_items ORDER BY id')
        res = cur.fetchone()
        assert res == (embeddings,)

    def test_halfvec_array(self) -> None:
        embeddings = [HalfVector([1.5, 2, 3]), HalfVector([4.5, 5, 6])]
        cur.execute('INSERT INTO psycopg2_items (half_embeddings) VALUES (%s::halfvec[])', (embeddings,))

        cur.execute('SELECT half_embeddings FROM psycopg2_items ORDER BY id')
        res = cur.fetchone()
        assert res == ([HalfVector([1.5, 2, 3]), HalfVector([4.5, 5, 6])],)

    def test_sparsevec_array(self) -> None:
        embeddings = [SparseVector([1.5, 2, 3]), SparseVector([4.5, 5, 6])]
        cur.execute('INSERT INTO psycopg2_items (sparse_embeddings) VALUES (%s::sparsevec[])', (embeddings,))

        cur.execute('SELECT sparse_embeddings FROM psycopg2_items ORDER BY id')
        res = cur.fetchone()
        assert res == ([SparseVector([1.5, 2, 3]), SparseVector([4.5, 5, 6])],)

    def test_array_types_with_shadowed_names(self) -> None:
        conn = psycopg2.connect(dbname='pgvector_python_test')
        try:
            cur = conn.cursor()
            cur.execute('CREATE TEMP TABLE _vector (id integer)')
            cur.execute('CREATE TEMP TABLE _halfvec (id integer)')
            cur.execute('CREATE TEMP TABLE _sparsevec (id integer)')
            register_vector(cur)

            cur.execute("SELECT ARRAY['[1,2]'::vector], ARRAY['[1,2]'::halfvec], ARRAY['{1:1}/2'::sparsevec]")
            assert cur.fetchone() == ([Vector([1, 2])], [HalfVector([1, 2])], [SparseVector([1, 0])])
        finally:
            conn.close()

    def test_cursor_factory(self) -> None:
        for cursor_factory in [DictCursor, RealDictCursor, NamedTupleCursor]:
            conn = psycopg2.connect(dbname='pgvector_python_test')
            cur = conn.cursor(cursor_factory=cursor_factory)
            register_vector(cur)
            conn.close()

    def test_cursor_factory_connection(self) -> None:
        for cursor_factory in [DictCursor, RealDictCursor, NamedTupleCursor]:
            conn = psycopg2.connect(dbname='pgvector_python_test', cursor_factory=cursor_factory)  # type: ignore
            register_vector(conn)
            conn.close()

    def test_pool(self) -> None:
        pool = ThreadedConnectionPool(1, 1, dbname='pgvector_python_test')

        conn = pool.getconn()
        try:
            # use globally=True for apps to ensure registered with all connections
            register_vector(conn)
        finally:
            pool.putconn(conn)

        conn = pool.getconn()
        try:
            cur = conn.cursor()
            cur.execute("SELECT '[1,2,3]'::vector")
            res = cur.fetchone()
            assert res == (Vector([1, 2, 3]),)
        finally:
            pool.putconn(conn)

        pool.closeall()
