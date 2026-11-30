"""FID metric used by the public image-training entry point."""

from torchmetrics.image.fid import FrechetInceptionDistance
import torch
import torch.distributed as dist


class MyMetric:
    def __init__(self, device="cuda", choices=None, **kwargs):
        choices = ["fid"] if choices is None else list(choices)
        if set(choices) - {"fid"}:
            raise ValueError("The public image release supports FID; other research metrics were omitted")
        self.fid = None
        if "fid" in choices:
            self.fid = FrechetInceptionDistance(
                feature=2048, reset_real_features=True, normalize=False, sync_on_compute=True,
            ).to(device)

    def update_real(self, data, **kwargs):
        if self.fid is not None:
            self.fid.update(data, real=True)

    def update_fake(self, data, **kwargs):
        if self.fid is not None:
            self.fid.update(data, real=False)

    def compute(self):
        if self.fid is None:
            return {}
        counts = torch.stack([self.fid.real_features_num_samples,
                              self.fid.fake_features_num_samples]).clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts)
        value = self.fid.compute().item()
        return {"fid": value,
                "num_real": int(counts[0]), "num_fake": int(counts[1])}

    def reset(self):
        if self.fid is not None:
            self.fid.reset()
