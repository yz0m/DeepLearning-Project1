from abc import abstractmethod
import numpy as np

class Layer():
    def __init__(self) -> None:
        self.optimizable = True
    
    @abstractmethod
    def forward():
        pass

    @abstractmethod
    def backward():
        pass


class Linear(Layer):
    """
    The linear layer for a neural network. You need to implement the forward function and the backward function.
    """
    def __init__(self, in_dim, out_dim, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        # 修改了初始化权重使得MLP更容易收敛
        scale = np.sqrt(2.0 / (in_dim + out_dim))
        self.W = np.random.randn(in_dim, out_dim) * scale
        self.b = np.zeros((1, out_dim))
        # self.W = initialize_method(size=(in_dim, out_dim))
        # self.b = initialize_method(size=(1, out_dim))
        self.grads = {'W' : None, 'b' : None}
        self.input = None # Record the input for backward process.

        self.params = {'W' : self.W, 'b' : self.b}

        self.weight_decay = weight_decay # whether using weight decay
        self.weight_decay_lambda = weight_decay_lambda # control the intensity of weight decay
            
    
    def __call__(self, X) -> np.ndarray:
        return self.forward(X)

    def forward(self, X):
        """
        input: [batch_size, in_dim]
        out: [batch_size, out_dim]
        """
        self.input = X
        out = X @ self.W + self.b
        return out

    def backward(self, grad : np.ndarray):
        """
        input: [batch_size, out_dim] the grad passed by the next layer.
        output: [batch_size, in_dim] the grad to be passed to the previous layer.
        This function also calculates the grads for W and b.
        """
        # 计算参数梯度
        self.grads['W'] = self.input.T @ grad          # shape (in_dim, out_dim)
        self.grads['b'] = np.sum(grad, axis=0, keepdims=True)  # shape (1, out_dim)
        
        # 计算传给上一层的梯度
        grad_prev = grad @ self.W.T                    # shape (batch_size, in_dim)
        return grad_prev
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}

class conv2D(Layer):
    """
    The 2D convolutional layer. Try to implement it on your own.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, initialize_method=np.random.normal, weight_decay=False, weight_decay_lambda=1e-8) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.weight_decay = weight_decay
        self.weight_decay_lambda = weight_decay_lambda
        
        # Xavier 初始化
        scale = np.sqrt(2.0 / (in_channels * self.kernel_size[0] * self.kernel_size[1]))
        self.W = np.random.randn(out_channels, in_channels, self.kernel_size[0], self.kernel_size[1]) * scale
        self.b = np.zeros(out_channels)
        
        self.params = {'W': self.W, 'b': self.b}
        self.grads = {'W': None, 'b': None}
        self.input = None

    def __call__(self, X) -> np.ndarray:
        return self.forward(X)
    
    def forward(self, X):
        """
        input X: [batch, channels, H, W]
        W : [1, out, in, k, k]
        no padding
        """
        batch_size, in_c, H, W = X.shape
        out_c, _, k_h, k_w = self.W.shape
        stride = self.stride
        pad = self.padding
        
        out_h = (H + 2*pad - k_h) // stride + 1
        out_w = (W + 2*pad - k_w) // stride + 1
        
        if pad > 0:
            X_pad = np.pad(X, ((0,0), (0,0), (pad,pad), (pad,pad)), mode='constant')
        else:
            X_pad = X
        
        out = np.zeros((batch_size, out_c, out_h, out_w))
        
        for b in range(batch_size):
            for o in range(out_c):
                for i in range(out_h):
                    for j in range(out_w):
                        h_start = i * stride
                        w_start = j * stride
                        region = X_pad[b, :, h_start:h_start+k_h, w_start:w_start+k_w]
                        out[b, o, i, j] = np.sum(region * self.W[o]) + self.b[o]
        
        self.X_pad = X_pad
        self.out_h = out_h
        self.out_w = out_w
        return out

    def backward(self, grads):
        """
        grads : [batch_size, out_channel, new_H, new_W]
        """
        batch_size, out_c, out_h, out_w = grads.shape
        _, in_c, k_h, k_w = self.W.shape
        stride = self.stride
        pad = self.padding
        
        dW = np.zeros_like(self.W)
        db = np.sum(grads, axis=(0,2,3))
        
        H_pad, W_pad = self.X_pad.shape[2], self.X_pad.shape[3]
        dX_pad = np.zeros_like(self.X_pad)
        
        for b in range(batch_size):
            for o in range(out_c):
                for i in range(out_h):
                    for j in range(out_w):
                        h_start = i * stride
                        w_start = j * stride
                        region = self.X_pad[b, :, h_start:h_start+k_h, w_start:w_start+k_w]
                        dW[o] += region * grads[b, o, i, j]
                        dX_pad[b, :, h_start:h_start+k_h, w_start:w_start+k_w] += self.W[o] * grads[b, o, i, j]
        
        if pad > 0:
            dX = dX_pad[:, :, pad:-pad, pad:-pad]
        else:
            dX = dX_pad
        
        self.grads['W'] = dW
        self.grads['b'] = db.reshape(-1)
        return dX
    
    def clear_grad(self):
        self.grads = {'W' : None, 'b' : None}
        
class ReLU(Layer):
    """
    An activation layer.
    """
    def __init__(self) -> None:
        super().__init__()
        self.input = None

        self.optimizable =False

    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        self.input = X
        output = np.where(X<0, 0, X)
        return output
    
    def backward(self, grads):
        assert self.input.shape == grads.shape
        output = np.where(self.input < 0, 0, grads)
        return output

class MultiCrossEntropyLoss(Layer):
    """
    A multi-cross-entropy loss layer, with Softmax layer in it, which could be cancelled by method cancel_softmax
    """
    def __init__(self, model = None, max_classes = 10) -> None:
        super().__init__()
        self.model = model
        self.max_classes = max_classes
        self.inputs = None   # 保存前向的输入（预测值）
        self.labels = None   # 保存标签
        self.optimizable = False  # 损失层不需要优化参数
    
    def __call__(self, predicts, labels):
        return self.forward(predicts, labels)
    
    def forward(self, predicts, labels):
        """
        predicts: [batch_size, D]
        labels : [batch_size, ]
        This function generates the loss.
        """
        # / ---- your codes here ----/
        self.inputs = predicts
        self.labels = labels
        
        probs = softmax(predicts)
        batch_size = predicts.shape[0]
        correct_probs = probs[range(batch_size), labels]
        correct_probs = np.clip(correct_probs, 1e-15, 1 - 1e-15)
        loss = -np.mean(np.log(correct_probs))
        return loss
    
    def backward(self):
        # first compute the grads from the loss to the input
        # / ---- your codes here ----/
        # Then send the grads to model for back propagation
        probs = softmax(self.inputs)
        batch_size = self.inputs.shape[0]
        one_hot = np.zeros_like(probs)
        one_hot[range(batch_size), self.labels] = 1
        grad = (probs - one_hot) / batch_size
        self.model.backward(grad)
        
    def cancel_soft_max(self):
        self.has_softmax = False
        return self
    
class L2Regularization(Layer):
    """
    L2 Reg can act as weight decay that can be implemented in class Linear.
    """
    pass
       
def softmax(X):
    x_max = np.max(X, axis=1, keepdims=True)
    x_exp = np.exp(X - x_max)
    partition = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / partition

class Dropout(Layer):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p
        self.mask = None
        self.optimizable = False

    def __call__(self, X, training=True):
        return self.forward(X, training)

    def forward(self, X, training=True):
        if training:
            self.mask = (np.random.rand(*X.shape) > self.p) / (1.0 - self.p)
            return X * self.mask
        else:
            return X

    def backward(self, grad):
        return grad * self.mask if self.mask is not None else grad