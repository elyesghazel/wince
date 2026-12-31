"""Listen to finished audio or video and say what sounds wrong, and when."""

from .ear import Fault, ReadError, listen

__version__ = "0.1.1"
__all__ = ["Fault", "ReadError", "__version__", "listen"]
