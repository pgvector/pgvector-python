from django.db.models import F, Value
from pgvector import Bit
from pgvector.django import HammingDistance, JaccardDistance


def test_bit_distance_arguments() -> None:
    for distance_type in (HammingDistance, JaccardDistance):
        string_distance = distance_type('binary_embedding', '101')
        assert string_distance.get_source_expressions()[1] == Value('101')

        expression = F('other_embedding')
        expression_distance = distance_type('binary_embedding', expression)
        assert expression_distance.get_source_expressions()[1] is expression

        bit_distance = distance_type('binary_embedding', Bit('101'))
        bit_value = bit_distance.get_source_expressions()[1]
        assert isinstance(bit_value, Value)
        assert bit_value.value == '101'
        assert hash(bit_distance) == hash(string_distance)
