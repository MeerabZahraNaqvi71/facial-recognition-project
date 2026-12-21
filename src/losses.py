import torch

def triplet_loss(anchor, positive, negative, margin=0.2):
    d_ap = (anchor - positive).pow(2).sum(dim=1)
    d_an = (anchor - negative).pow(2).sum(dim=1)
    loss = torch.clamp(d_ap - d_an + margin, min=0)
    return loss.mean()
