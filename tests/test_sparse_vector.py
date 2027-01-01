from pgvector import SparseVector
import pytest
import struct
from .conftest import numpy as np

try:
    from scipy import sparse
except ImportError:
    sparse = None  # type: ignore


class TestSparseVector:
    def test_init_list(self) -> None:
        vec = SparseVector([1, 0, 2, 0, 3, 0])
        assert vec.to_list() == [1, 0, 2, 0, 3, 0]
        if np is not None:
            assert np.array_equal(vec.to_numpy(), [1, 0, 2, 0, 3, 0])
        assert vec.indices() == [0, 2, 4]

    def test_init_list_empty(self) -> None:
        assert SparseVector([]).to_list() == []

    def test_init_list_str(self) -> None:
        with pytest.raises(ValueError, match='could not convert string to float'):
            SparseVector([1, 'two', 3])  # type: ignore

    def test_init_list_list(self) -> None:
        # TODO raise ValueError in 0.6.0
        with pytest.raises(TypeError, match='must be a string or a real number'):
            SparseVector([[1, 2], [3, 4]])  # type: ignore

    def test_init_list_dimensions(self) -> None:
        with pytest.raises(ValueError) as error:
            SparseVector([1, 0, 2, 0, 3, 0], 6)  # type: ignore
        assert str(error.value) == 'extra argument'

    def test_init_ndarray(self) -> None:
        if np is None:
            pytest.skip('NumPy required')

        vec = SparseVector(np.array([1, 0, 2, 0, 3, 0], dtype=np.float32))
        assert vec.to_list() == [1, 0, 2, 0, 3, 0]
        assert vec.indices() == [0, 2, 4]

    def test_init_ndarray_str(self) -> None:
        if np is None:
            pytest.skip('NumPy required')

        with pytest.raises(ValueError) as error:
            SparseVector(np.array(['one', 'two', 'three']))
        assert 'could not convert string to float' in str(error.value)

    def test_init_ndarray_2d(self) -> None:
        if np is None:
            pytest.skip('NumPy required')

        with pytest.raises(ValueError, match='expected ndim to be 1'):
            SparseVector(np.array([[1, 2], [3, 4]]))  # type: ignore

    def test_init_dict(self) -> None:
        vec = SparseVector({2: 2, 4: 3, 0: 1, 3: 0}, 6)
        assert vec.to_list() == [1, 0, 2, 0, 3, 0]
        assert vec.indices() == [0, 2, 4]

    def test_init_dict_empty(self) -> None:
        assert SparseVector({}, 0).to_list() == []

    def test_init_dict_negative_index(self) -> None:
        with pytest.raises(ValueError, match='index out of bounds'):
            SparseVector({-1: 0}, 3)

    def test_init_dict_higher_index(self) -> None:
        with pytest.raises(ValueError, match='index out of bounds'):
            SparseVector({3: 0}, 3)

    def test_init_dict_non_int_index(self) -> None:
        with pytest.raises(ValueError, match='index must be integer'):
            SparseVector({'0': 1}, 1)  # type: ignore

    def test_init_dict_non_number_index(self) -> None:
        with pytest.raises(ValueError, match='index must be integer'):
            SparseVector({'a': 1}, 1)  # type: ignore

    def test_init_dict_non_number_value(self) -> None:
        with pytest.raises(ValueError, match='could not convert string to float'):
            SparseVector({0: 'a'}, 1)  # type: ignore

    def test_init_dict_negative_dimensions(self) -> None:
        with pytest.raises(ValueError, match='negative dimensions'):
            SparseVector({}, -1)

    def test_init_dict_no_dimensions(self) -> None:
        with pytest.raises(ValueError) as error:
            SparseVector({0: 1, 2: 2, 4: 3})  # type: ignore
        assert str(error.value) == 'missing dimensions'

    def test_init_coo_array(self) -> None:
        if np is None or sparse is None:
            pytest.skip('NumPy and SciPy required')

        arr = sparse.coo_array(([2, 3, 1, 0], ([2, 4, 0, 3],)), shape=(6,))
        vec = SparseVector(arr)
        assert vec.to_list() == [1, 0, 2, 0, 3, 0]
        assert vec.indices() == [0, 2, 4]
        assert isinstance(vec.values()[0], float)

    def test_init_coo_array_duplicates(self) -> None:
        if np is None or sparse is None:
            pytest.skip('NumPy and SciPy required')

        arr = sparse.coo_array(([1, 2], ([1, 1],)), shape=(3,))
        assert arr.todense().tolist() == [0, 3, 0]
        vec = SparseVector(arr)
        assert vec.to_list() == [0, 3, 0]
        assert vec.indices() == [1]

    def test_init_coo_array_dimensions(self) -> None:
        if np is None or sparse is None:
            pytest.skip('NumPy and SciPy required')

        with pytest.raises(ValueError) as error:
            SparseVector(sparse.coo_array(np.array([1, 0, 2, 0, 3, 0])), 6)  # type: ignore
        assert str(error.value) == 'extra argument'

    def test_init_coo_matrix(self) -> None:
        if np is None or sparse is None:
            pytest.skip('NumPy and SciPy required')

        mat = sparse.coo_matrix(np.array([1, 0, 2, 0, 3, 0]))
        vec = SparseVector(mat)
        assert vec.to_list() == [1, 0, 2, 0, 3, 0]
        assert vec.indices() == [0, 2, 4]

    def test_init_dok_array(self) -> None:
        if np is None or sparse is None:
            pytest.skip('NumPy and SciPy required')

        arr = sparse.coo_array(np.array([1, 0, 2, 0, 3, 0])).todok()
        vec = SparseVector(arr)
        assert vec.to_list() == [1, 0, 2, 0, 3, 0]
        assert vec.indices() == [0, 2, 4]

    def test_init_dok_array_unsorted(self) -> None:
        if np is None or sparse is None:
            pytest.skip('NumPy and SciPy required')

        arr = sparse.dok_array((1, 6))
        arr[0, 4] = 3
        arr[0, 2] = 2
        arr[0, 0] = 1
        vec = SparseVector(arr)
        expected = SparseVector([1, 0, 2, 0, 3, 0])
        assert vec == expected
        assert vec.indices() == [0, 2, 4]
        assert vec.values() == [1.0, 2.0, 3.0]
        assert SparseVector.from_text(vec.to_text()) == expected
        assert SparseVector.from_binary(vec.to_binary()) == expected

    def test_init_dok_array_1d_unsorted(self) -> None:
        if np is None or sparse is None:
            pytest.skip('NumPy and SciPy required')

        arr = sparse.dok_array((6,))
        arr[4] = 3
        arr[2] = 2
        arr[0] = 1
        vec = SparseVector(arr)
        expected = SparseVector([1, 0, 2, 0, 3, 0])
        assert vec == expected
        assert vec.indices() == [0, 2, 4]
        assert vec.values() == [1.0, 2.0, 3.0]
        assert SparseVector.from_text(vec.to_text()) == expected
        assert SparseVector.from_binary(vec.to_binary()) == expected

    def test_init_dok_matrix_unsorted(self) -> None:
        if np is None or sparse is None:
            pytest.skip('NumPy and SciPy required')

        mat = sparse.dok_matrix((1, 6))
        mat[0, 4] = 3
        mat[0, 2] = 2
        mat[0, 0] = 1
        vec = SparseVector(mat)
        expected = SparseVector([1, 0, 2, 0, 3, 0])
        assert vec == expected
        assert vec.indices() == [0, 2, 4]
        assert vec.values() == [1.0, 2.0, 3.0]
        assert SparseVector.from_text(vec.to_text()) == expected
        assert SparseVector.from_binary(vec.to_binary()) == expected

    def test_init_csr_array(self) -> None:
        if np is None or sparse is None:
            pytest.skip('NumPy and SciPy required')

        arr = sparse.csr_array(np.array([[1, 0, 2, 0, 3, 0]]))
        vec = SparseVector(arr)
        assert vec.to_list() == [1, 0, 2, 0, 3, 0]
        assert vec.indices() == [0, 2, 4]

    def test_init_csr_matrix(self) -> None:
        if np is None or sparse is None:
            pytest.skip('NumPy and SciPy required')

        mat = sparse.csr_matrix(np.array([1, 0, 2, 0, 3, 0]))
        vec = SparseVector(mat)
        assert vec.to_list() == [1, 0, 2, 0, 3, 0]
        assert vec.indices() == [0, 2, 4]

    def test_repr(self) -> None:
        assert repr(SparseVector([1, 0, 2, 0, 3, 0])) == 'SparseVector({0: 1.0, 2: 2.0, 4: 3.0}, 6)'
        assert str(SparseVector([1, 0, 2, 0, 3, 0])) == 'SparseVector({0: 1.0, 2: 2.0, 4: 3.0}, 6)'

    def test_eq(self) -> None:
        assert SparseVector([1, 0, 2, 0, 3, 0]) == SparseVector([1, 0, 2, 0, 3, 0])
        assert SparseVector([1, 0, 2, 0, 3, 0]) != SparseVector([1, 0, 2, 0, 3, 1])
        assert SparseVector([1, 0, 2, 0, 3, 0]) == SparseVector({2: 2, 4: 3, 0: 1, 3: 0}, 6)
        assert SparseVector({}, 1) != SparseVector({}, 2)
        assert SparseVector([1, 0, 2, 0, 3, 0]) != 1

    def test_dimensions(self) -> None:
        assert SparseVector([1, 0, 2, 0, 3, 0]).dimensions() == 6

    def test_indices(self) -> None:
        assert SparseVector([1, 0, 2, 0, 3, 0]).indices() == [0, 2, 4]

    def test_values(self) -> None:
        assert SparseVector([1, 0, 2, 0, 3, 0]).values() == [1, 2, 3]

    def test_to_coo(self) -> None:
        if np is None or sparse is None:
            pytest.skip('NumPy and SciPy required')

        assert np.array_equal(SparseVector([1, 0, 2, 0, 3, 0]).to_coo().toarray(), [[1, 0, 2, 0, 3, 0]])

    def test_to_list(self) -> None:
        assert SparseVector({2: 2, 4: 3, 0: 1.5, 3: 0}, 6).to_list() == [1.5, 0, 2, 0, 3, 0]

    def test_to_numpy(self) -> None:
        if np is None:
            pytest.skip('NumPy required')

        arr = SparseVector({2: 2, 4: 3, 0: 1.5, 3: 0}, 6).to_numpy()
        assert np.array_equal(arr, np.array([1.5, 0, 2, 0, 3, 0]))
        assert arr.dtype == np.float32

    def test_to_text(self) -> None:
        assert SparseVector({2: 2, 4: 3, 0: 1.5, 3: 0}, 6).to_text() == '{1:1.5,3:2.0,5:3.0}/6'

    def test_to_binary(self) -> None:
        assert SparseVector({2: 2, 4: 3, 0: 1.5, 3: 0}, 6).to_binary() == struct.pack('>iii3i3f', 6, 3, 0, 0, 2, 4, 1.5, 2, 3)

    def test_from_text(self) -> None:
        assert SparseVector.from_text('{1:1.5,3:2,5:3}/6') == SparseVector([1.5, 0, 2, 0, 3, 0])

    def test_from_text_zero_length(self) -> None:
        with pytest.raises(ValueError, match='malformed sparsevec literal'):
            SparseVector.from_text('')

    def test_from_text_zero_dimensions(self) -> None:
        assert SparseVector.from_text('{}/0') == SparseVector([])

    def test_from_text_non_number_index(self) -> None:
        with pytest.raises(ValueError, match='invalid literal for int'):
            SparseVector.from_text('{a:1}/1')

    def test_from_text_non_number_value(self) -> None:
        with pytest.raises(ValueError, match='could not convert string to float'):
            SparseVector.from_text('{1:a}/1')

    def test_from_text_out_of_order_index(self) -> None:
        with pytest.raises(ValueError, match='index out of order'):
            SparseVector.from_text('{2:1,1:1}/3')

    def test_from_text_duplicate_index(self) -> None:
        with pytest.raises(ValueError, match='duplicate index'):
            SparseVector.from_text('{2:1,2:1}/3')

    def test_from_text_zero_value(self) -> None:
        with pytest.raises(ValueError, match='zero value'):
            SparseVector.from_text('{2:0}/3')

    def test_from_binary(self) -> None:
        data = struct.pack('>iii3i3f', 6, 3, 0, 0, 2, 4, 1.5, 2, 3)
        assert SparseVector.from_binary(data) == SparseVector([1.5, 0, 2, 0, 3, 0])

    def test_from_binary_zero_length(self) -> None:
        with pytest.raises(ValueError, match='invalid length'):
            SparseVector.from_binary(b'')

    def test_from_binary_missing_data(self) -> None:
        with pytest.raises(ValueError, match='invalid length'):
            SparseVector.from_binary(struct.pack('>iii2if', 2, 2, 0, 0, 1, 1))

    def test_from_binary_extra_data(self) -> None:
        with pytest.raises(ValueError, match='invalid length'):
            SparseVector.from_binary(struct.pack('>iii2ifff', 2, 2, 0, 0, 1, 1, 2, 3))

    def test_from_binary_negative_dimensions(self) -> None:
        with pytest.raises(ValueError, match='negative dimensions'):
            SparseVector.from_binary(struct.pack('>iii', -1, 0, 0))

    def test_from_binary_negative_nnz(self) -> None:
        with pytest.raises(ValueError, match='invalid length'):
            SparseVector.from_binary(struct.pack('>iii', 0, -1, 0))

    def test_from_binary_non_zero_unused(self) -> None:
        with pytest.raises(ValueError, match='expected unused to be 0'):
            SparseVector.from_binary(struct.pack('>iii', 0, 0, 1))

    def test_from_binary_out_of_order_index(self) -> None:
        with pytest.raises(ValueError, match='index out of order'):
            SparseVector.from_binary(struct.pack('>iii2i2f', 3, 2, 0, 1, 0, 1, 1))

    def test_from_binary_duplicate_index(self) -> None:
        with pytest.raises(ValueError, match='duplicate index'):
            SparseVector.from_binary(struct.pack('>iii2i2f', 3, 2, 0, 1, 1, 1, 1))

    def test_from_binary_zero_value(self) -> None:
        with pytest.raises(ValueError, match='zero value'):
            SparseVector.from_binary(struct.pack('>iii1i1f', 3, 1, 0, 1, 0))

    def test_out_of_range(self) -> None:
        # TODO make consistent with Vector
        assert SparseVector([4e38]) == SparseVector([4e38])
        assert SparseVector([-4e38]) == SparseVector([-4e38])
        assert SparseVector([1e-46]) == SparseVector([1e-46])
        assert SparseVector([-1e-46]) == SparseVector([-1e-46])
