from .baselines import (
    CRN,
    CRNConfig,
    RCGANConfig,
    RCGANGenerator,
    SeqDiffusion,
    SeqDiffusionConfig,
    SeqVAE,
    SeqVAEConfig,
    TimeGAN,
    TimeGANConfig,
)
from .causalseqgan import CausalSeqGAN as _ConfiguredModel
from .causalseqgan import CausalSeqGANConfig
from .discriminators import SequenceDiscriminator, SequenceDiscriminatorConfig
from .effect_head import CausalSeqGANEffectHead, EffectHeadConfig
from .policy import ConstantPolicy, DoIntervention, Policy, RandomPolicy
from .trajectory import CausalSeqGAN as _Trajectory


class CausalSeqGAN(_Trajectory):
    """Build the student trajectory generator or restore an explicit GRU configuration."""

    def __new__(cls, *args, **kwargs):
        cfg = args[0] if args else kwargs.get("cfg")
        if isinstance(cfg, CausalSeqGANConfig):
            return _ConfiguredModel(*args, **kwargs)
        return super().__new__(cls)

    @classmethod
    def load(cls, path, *, map_location="cpu"):
        import torch

        payload = torch.load(path, map_location=map_location, weights_only=True)
        if "dims" not in payload:
            return _ConfiguredModel.from_checkpoint(payload, device=map_location)
        if payload.get("variant", "transfer") != "transfer":
            raise ValueError("Unexpected generator architecture")
        model = cls(*payload["dims"]).to(map_location)
        model.load_state_dict(payload["model"])
        return model

    def save(self, path):
        from pathlib import Path

        import torch

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        dims = (self.dx, self.item.num_embeddings, self.actions)
        torch.save({"dims": dims, "model": self.state_dict()}, path)


__all__ = [
    "CausalSeqGAN",
    "CausalSeqGANConfig",
    "CausalSeqGANEffectHead",
    "EffectHeadConfig",
    "DoIntervention",
    "Policy",
    "RandomPolicy",
    "ConstantPolicy",
    "RCGANGenerator",
    "RCGANConfig",
    "SeqVAE",
    "SeqVAEConfig",
    "SeqDiffusion",
    "SeqDiffusionConfig",
    "CRN",
    "CRNConfig",
    "TimeGAN",
    "TimeGANConfig",
    "SequenceDiscriminator",
    "SequenceDiscriminatorConfig",
]
