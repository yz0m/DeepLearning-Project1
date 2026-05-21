from abc import abstractmethod
import numpy as np


class Optimizer:
    def __init__(self, init_lr, model) -> None:
        self.init_lr = init_lr
        self.model = model

    @abstractmethod
    def step(self):
        pass


class SGD(Optimizer):
    def __init__(self, init_lr, model):
        super().__init__(init_lr, model)
    
    def step(self):
        for layer in self.model.layers:
            if layer.optimizable:
                if hasattr(layer, 'W'): 
                    layer.W -= self.init_lr * layer.grads['W']
                    layer.b -= self.init_lr * layer.grads['b']
                    layer.params['W'] = layer.W
                    layer.params['b'] = layer.b

class MomentGD(Optimizer):
    def __init__(self, init_lr, model, mu):
        pass
    
    def step(self):
        pass