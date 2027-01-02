from peewee import Field
from typing import Any


class BaseVectorField(Field):
    __hash__ = Field.__hash__

    # Peewee otherwise unpacks a list into separate SQL parameters.
    def __eq__(self, rhs: object) -> Any:
        return super().__eq__(self.to_value(rhs) if isinstance(rhs, list) else rhs)

    def __ne__(self, rhs: object) -> Any:
        return super().__ne__(self.to_value(rhs) if isinstance(rhs, list) else rhs)
