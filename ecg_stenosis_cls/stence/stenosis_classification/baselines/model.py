import torch
import torch.nn as nn
from torchvision import models


def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.01)


class StenosisClassifier(nn.Module):
    def __init__(self, dropout=0.5):
        super().__init__()
        self.model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
        self.model.dropout = nn.Dropout(p=dropout, inplace=False)
        self.model.fc = torch.nn.Sequential(
            nn.Linear(2048, 1)
        )
        self.sigmoid = nn.Sigmoid()
        init_weights(self.model)
    def freeze_encoder(self):
        for param in self.model.parameters():
            param.requires_grad = False

        print('Model backbone frozen. Only Mixed_7c and cls head is trained!')
        for param in self.model.fc.parameters():
            param.requires_grad = True
        for param in self.model.Mixed_7c.parameters():
            param.requires_grad = True
    def forward(self, x, do_sigmoid=True):
        if len(x.shape) == 6:
            bs, ms, frames_per_view, c, h, w = x.shape
            assert frames_per_view == 1 and c == 3
            x = x.squeeze(2).flatten(0, 1)  # bs * ms, 3 h, w
            y = self.model(x) 
            logits = y.logits if self.training else y
            logits = logits.reshape(bs, ms)
        else:
            y = self.model(x) 
            logits = y.logits if self.training else y
        if do_sigmoid:
            return self.sigmoid(logits)
        return logits


if __name__ == '__main__':
    m = StenosisClassifier()
    x=  torch.rand(2,3,299,299)
    print(m(x, do_sigmoid=True))
    print(m(x, do_sigmoid=False))