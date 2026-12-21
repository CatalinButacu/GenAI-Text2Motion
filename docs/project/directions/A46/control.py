import torch
from torch import nn


class VelocityProjection(nn.Module):
    def __init__(self, base, width, hidden):
        super().__init__()
        self.base = base
        self.width = width
        self.direction = nn.Parameter(torch.zeros(hidden, device=next(base.parameters()).device))

    def forward(self, text):
        if text.shape[-1] == self.width:
            return self.base(text)
        if text.shape[-1] != self.width+1:
            raise ValueError("Invalid text and velocity width")
        return self.base(text[..., :-1].contiguous()) + (text[..., -1:]-.5)*self.direction


def command(text, speeds):
    if text.ndim == 2:
        text = text.unsqueeze(1)
    if text.ndim != 3 or len(text)!=len(speeds):
        raise ValueError("Expected one speed per caption")
    target = text.new_tensor(speeds).reshape(-1,1,1)
    if not ((target>=0)&(target<=1.6)).all():
        raise ValueError("Invalid forward velocity")
    return torch.cat((text,target.expand(-1,text.size(1),-1)),dim=-1)
