from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("mythencal")
except PackageNotFoundError:  # the source tree without an installation
    __version__ = "unknown"
