import torch.nn as nn
from parameters import*

class loss_module(object):
    def __init__(self, param):
        super(loss_module, self).__init__()
        self.loss_fn_classification=nn.CrossEntropyLoss()
        self.n_classes=len(param.colors)
        self.params=param

    def compute(self, pred, sample):
        loss=self.compute_classification_loss(pred,sample)
        return loss

    def compute_classification_loss(self, pred, sample):
        target = sample['color'].to(self.params.device) # id [0-self.n_classes]
        loss = self.loss_fn_classification(pred, target)
        return loss