import importlib as _importlib

__version__ = '0.1.0'

__all__ = [
    'balance',
    'color',
    'core',
    'enhance',
    'filters',
    'restoration',
    'statistics',
    'utils',
]


def __dir__():
    return __all__


def __getattr__(name: str):
    if name in __all__:
        return _importlib.import_module(f'imgtools.{name}')
    else:
        try:
            return globals()[name]
        except KeyError:
            raise AttributeError(f"Module 'imgtools' has no attribute '{name}'")
