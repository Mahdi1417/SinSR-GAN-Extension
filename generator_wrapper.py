import torch
from omegaconf import OmegaConf
from models import script_util
from models.swin_transformer import UNetModelSwin
from utils import util_common

class SinSRGenerator(torch.nn.Module):
    def __init__(self, config_path="configs/SinSR.yaml", ckpt_path="weights/SinSR_v1.pth"):
        super().__init__()
        cfg = OmegaConf.load(config_path)
        model_cfg = cfg.model
        self.model = util_common.instantiate_from_config({'target': model_cfg.target, 'params': model_cfg.params})
        util_common.reload_model(self.model, torch.load(ckpt_path, map_location='cpu'))
        self.model.eval()

    @torch.no_grad()
    def forward(self, lr_img):
        # expects input in [0,1], same as sampler
        x = (lr_img * 2.0 - 1.0)
        return (self.model(x).clamp(-1,1) + 1.0) / 2.0
