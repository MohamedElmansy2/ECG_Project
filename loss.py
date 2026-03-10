
import torch.nn as nn
def get_loss_fn() -> nn.Module:
    return nn.CrossEntropyLoss()
