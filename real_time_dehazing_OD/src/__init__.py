"""Real-time gated selective dehazing + object detection for foggy ITS scenes."""
from .pipeline import RealTimeDehazeOD
from .selective_dehaze import dehaze as selective_dehaze

__all__ = ["RealTimeDehazeOD", "selective_dehaze"]
__version__ = "1.0.0"
