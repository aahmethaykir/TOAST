"""Shared per-image capture: a DetectionValidator that records exactly what val() feeds DetMetrics for
each image, plus the matching mAP50. Imported by rttsdehaze_perimage.py and the analysis scripts."""
import numpy as np
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import ap_per_class
STORE = []
class PerImageValidator(DetectionValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        orig = self.metrics.update_stats
        def spy(stat):
            STORE.append({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in stat.items()})
            return orig(stat)
        self.metrics.update_stats = spy
def map50(stats):
    tp = np.concatenate([s["tp"][:, :1] for s in stats]); conf = np.concatenate([s["conf"] for s in stats])
    pc = np.concatenate([s["pred_cls"] for s in stats]); tc = np.concatenate([s["target_cls"] for s in stats])
    return float(ap_per_class(tp, conf, pc, tc, plot=False)[5][:, 0].mean())
