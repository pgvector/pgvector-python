from django import forms
from django.db.models import Field
from typing import Any
from .. import SparseVector


# https://docs.djangoproject.com/en/6.0/howto/custom-model-fields/
class SparseVectorField(Field):
    description = 'Sparse vector'
    empty_strings_allowed = False

    def __init__(self, *args: Any, dimensions: int | None = None, **kwargs: Any):
        self.dimensions = dimensions
        super().__init__(*args, **kwargs)

    def deconstruct(self) -> tuple[Any, Any, Any, Any]:
        name, path, args, kwargs = super().deconstruct()
        if self.dimensions is not None:
            kwargs['dimensions'] = self.dimensions
        return name, path, args, kwargs

    def db_type(self, connection: Any) -> str:
        if self.dimensions is None:
            return 'sparsevec'
        return 'sparsevec(%d)' % self.dimensions

    def from_db_value(self, value: Any, expression: Any, connection: Any) -> SparseVector | None:
        return SparseVector._from_db(value)

    def to_python(self, value: Any) -> SparseVector | None:
        return SparseVector._from_db(value)

    def get_prep_value(self, value: Any) -> str | None:
        return SparseVector._to_db(value)

    def value_to_string(self, obj: Any) -> str:
        value = self.get_prep_value(self.value_from_object(obj))
        return '' if value is None else value

    def formfield(self, form_class: Any = None, choices_form_class: Any = None, **kwargs: Any) -> forms.Field:
        return super().formfield(
            form_class=SparseVectorFormField if form_class is None else form_class,
            choices_form_class=choices_form_class,
            **kwargs
        )


class SparseVectorWidget(forms.TextInput):
    def format_value(self, value: Any) -> Any:
        if isinstance(value, SparseVector):
            value = value.to_text()
        return super().format_value(value)


class SparseVectorFormField(forms.CharField):
    widget = SparseVectorWidget

    def has_changed(self, initial: Any, data: Any) -> bool:
        # compare text representations since initial is not a string
        try:
            initial = _to_text(initial)
            data = _to_text(self.to_python(data))
        except (ArithmeticError, TypeError, ValueError):
            pass
        return bool(super().has_changed(initial, data))

    def to_python(self, value: Any) -> Any:
        if isinstance(value, str) and value == '':
            return None
        return super().to_python(value)


def _to_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return SparseVector.from_text(value).to_text()
    if isinstance(value, SparseVector):
        return value.to_text()
    return SparseVector(value).to_text()
