"""Base class for layers and models."""

from collections.abc import Callable, Iterator, Mapping
from typing import Self

from tensora._core import Tensor, tensor
from tensora.autograd import no_grad


class Parameter(Tensor):
    """A tensor that training should change."""

    def __new__(cls, data: Tensor) -> Self:
        return super().__new__(cls, data, requires_grad=True)


class Buffer(Tensor):
    """A tensor that is saved with the model but not trained."""

    def __new__(cls, data: Tensor) -> Self:
        return super().__new__(cls, data)


class Module:
    """A layer or a model.

    Assign parameters and other modules as attributes, and define `forward`.
    They are found by looking at the attributes, including lists, tuples and
    dicts, so nothing has to be registered.
    """

    training: bool = True
    forward: Callable[..., Tensor]

    def __call__(self, *args: Tensor) -> Tensor:
        return self.forward(*args)

    def _attributes(self) -> Iterator[tuple[str, object]]:
        for name, value in vars(self).items():
            if isinstance(value, list | tuple):
                yield from ((f"{name}.{index}", item) for index, item in enumerate(value))
            elif isinstance(value, dict):
                yield from ((f"{name}.{key}", item) for key, item in value.items())
            else:
                yield name, value

    def children(self) -> Iterator[tuple[str, "Module"]]:
        """Modules directly inside this one."""
        return ((name, value) for name, value in self._attributes() if isinstance(value, Module))

    def modules(self) -> Iterator["Module"]:
        """This module and everything inside it."""
        yield self
        for _, child in self.children():
            yield from child.modules()

    def _named(self, kind: type[Tensor], prefix: str = "") -> Iterator[tuple[str, Tensor]]:
        for name, value in self._attributes():
            if isinstance(value, kind):
                yield prefix + name, value
            elif isinstance(value, Module):
                yield from value._named(kind, f"{prefix}{name}.")

    def named_parameters(self) -> Iterator[tuple[str, Tensor]]:
        """Every parameter with its path. One used in two places appears once."""
        seen = set()
        for name, value in self._named(Parameter):
            if value._id not in seen:
                seen.add(value._id)
                yield name, value

    def parameters(self) -> list[Tensor]:
        return [value for _, value in self.named_parameters()]

    def num_parameters(self) -> int:
        return sum(value.numel for value in self.parameters())

    def zero_grad(self) -> None:
        for value in self.parameters():
            value.grad = None

    def train(self, mode: bool = True) -> Self:
        """Switch between training and evaluation behaviour."""
        for module in self.modules():
            module.training = mode
        return self

    def eval(self) -> Self:
        return self.train(False)

    def state_dict(self) -> dict[str, Tensor]:
        """Current values of all parameters and buffers."""
        named = [*self._named(Parameter), *self._named(Buffer)]
        return {name: value.detach() for name, value in named}

    def load_state_dict(self, state: Mapping[str, Tensor]) -> None:
        """Copy values in. Names, shapes and dtypes must match exactly."""
        own = dict([*self._named(Parameter), *self._named(Buffer)])
        missing, extra = own.keys() - state.keys(), state.keys() - own.keys()
        if missing or extra:
            raise ValueError(
                f"load_state_dict: missing {sorted(missing)}, unexpected {sorted(extra)}"
            )
        for name, value in own.items():
            new = state[name]
            if (new.shape, new.dtype) != (value.shape, value.dtype):
                raise ValueError(
                    f"load_state_dict: {name} needs {value.dtype} {value.shape}, "
                    f"got {new.dtype} {new.shape}"
                )
        # Checked first, so that a bad file never leaves a half-loaded model.
        with no_grad():
            for name, value in own.items():
                value.assign(tensor(state[name]))

    def extra_repr(self) -> str:
        """Settings shown in the printed model."""
        return ""

    def __repr__(self) -> str:
        title = type(self).__name__
        lines = [f"({name}): {child!r}".replace("\n", "\n  ") for name, child in self.children()]
        if not lines:
            return f"{title}({self.extra_repr()})"
        return "\n  ".join([f"{title}(", *lines]) + "\n)"


class Sequential(Module):
    """Runs modules one after another."""

    def __init__(self, *layers: Module) -> None:
        for index, layer in enumerate(layers):
            setattr(self, str(index), layer)

    def __len__(self) -> int:
        return len(list(self.children()))

    def __getitem__(self, index: int) -> Module:
        return [child for _, child in self.children()][index]

    def forward(self, x: Tensor) -> Tensor:
        for _, layer in self.children():
            x = layer(x)
        return x
