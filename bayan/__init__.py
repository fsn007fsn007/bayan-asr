"""BAYAN: a training-free decoding layer on top of the frozen Cohere Transcribe 2.0 Nano ASR model."""
import os as _os
_os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # Apple GPU: run any op MPS lacks on CPU
from .pipeline import Bayan

__all__ = ["Bayan"]
__version__ = "0.1.1"
