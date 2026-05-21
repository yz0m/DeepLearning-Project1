from .op import Layer, conv2D, ReLU, Linear, Dropout
import pickle

class Model_MLP(Layer):
    """
    A model with linear layers. We provied you with this example about a structure of a model.
    """
    # def __init__(self, size_list=None, act_func=None, lambda_list=None):
    #     self.size_list = size_list
    #     self.act_func = act_func

    #     if size_list is not None and act_func is not None:
    #         self.layers = []
    #         for i in range(len(size_list) - 1):
    #             layer = Linear(in_dim=size_list[i], out_dim=size_list[i + 1])
    #             if lambda_list is not None:
    #                 layer.weight_decay = True
    #                 layer.weight_decay_lambda = lambda_list[i]
    #             if act_func == 'Logistic':
    #                 raise NotImplementedError
    #             elif act_func == 'ReLU':
    #                 layer_f = ReLU()
    #             self.layers.append(layer)
    #             if i < len(size_list) - 2:
    #                 self.layers.append(layer_f)
    

    # def __call__(self, X):
    #     return self.forward(X)

    # def forward(self, X):
    #     assert self.size_list is not None and self.act_func is not None, 'Model has not initialized yet. Use model.load_model to load a model or create a new model with size_list and act_func offered.'
    #     outputs = X
    #     for layer in self.layers:
    #         outputs = layer(outputs)
    #     return outputs

    # Dropout正则化
    def __init__(self, size_list=None, act_func=None, lambda_list=None, dropout_prob=0.0):
        self.size_list = size_list
        self.act_func = act_func
        self.dropout_prob = dropout_prob

        if size_list is not None and act_func is not None:
            self.layers = []
            for i in range(len(size_list) - 1):
                layer = Linear(in_dim=size_list[i], out_dim=size_list[i + 1])
                if lambda_list is not None:
                    layer.weight_decay = True
                    layer.weight_decay_lambda = lambda_list[i]
                self.layers.append(layer)
                # 非最后一层添加激活函数和 Dropout
                if i < len(size_list) - 2:
                    if act_func == 'Logistic':
                        raise NotImplementedError
                    elif act_func == 'ReLU':
                        self.layers.append(ReLU())
                    if dropout_prob > 0:
                        self.layers.append(Dropout(dropout_prob))
                    
    def forward(self, X, training=True):
        assert self.size_list is not None and self.act_func is not None, 'Model has not initialized yet.'
        outputs = X
        for layer in self.layers:
            if isinstance(layer, Dropout):
                outputs = layer(outputs, training)
            else:
                outputs = layer(outputs)
        return outputs

    def __call__(self, X, training=True):
        return self.forward(X, training)


    def backward(self, loss_grad):
        grads = loss_grad
        for layer in reversed(self.layers):
            grads = layer.backward(grads)
        return grads

    def load_model(self, param_list):
        with open(param_list, 'rb') as f:
            param_list = pickle.load(f)
        self.size_list = param_list[0]
        self.act_func = param_list[1]

        for i in range(len(self.size_list) - 1):
            self.layers = []
            for i in range(len(self.size_list) - 1):
                layer = Linear(in_dim=self.size_list[i], out_dim=self.size_list[i + 1])
                layer.W = param_list[i + 2]['W']
                layer.b = param_list[i + 2]['b']
                layer.params['W'] = layer.W
                layer.params['b'] = layer.b
                layer.weight_decay = param_list[i + 2]['weight_decay']
                layer.weight_decay_lambda = param_list[i+2]['lambda']
                if self.act_func == 'Logistic':
                    raise NotImplemented
                elif self.act_func == 'ReLU':
                    layer_f = ReLU()
                self.layers.append(layer)
                if i < len(self.size_list) - 2:
                    self.layers.append(layer_f)
        
    def save_model(self, save_path):
        param_list = [self.size_list, self.act_func]
        for layer in self.layers:
            if layer.optimizable:
                param_list.append({'W' : layer.params['W'], 'b' : layer.params['b'], 'weight_decay' : layer.weight_decay, 'lambda' : layer.weight_decay_lambda})
        
        with open(save_path, 'wb') as f:
            pickle.dump(param_list, f)
        

class Model_CNN(Layer):
    """
    A model with conv2D layers. Implement it using the operators you have written in op.py
    """
    def __init__(self):
        super().__init__()
        # 单卷积层：1通道 -> 2通道，核3x3
        self.conv = conv2D(1, 2, kernel_size=3, stride=1, padding=0)
        self.relu = ReLU()
        # 输出特征图大小 26x26，展平后 2*26*26 = 1352
        self.fc = Linear(1352, 10)
        self.layers = [self.conv, self.relu, self.fc]
    def __call__(self, X):
        return self.forward(X)

    def forward(self, X):
        X = X.reshape(-1, 1, 28, 28)
        X = self.conv(X)
        X = self.relu(X)
        self.conv_out_shape = X.shape
        X = X.reshape(X.shape[0], -1)
        X = self.fc(X)
        return X
    
    def backward(self, loss_grad):
        grad = self.fc.backward(loss_grad)
        grad = grad.reshape(self.conv_out_shape)
        grad = self.relu.backward(grad)
        grad = self.conv.backward(grad)
        return grad

    
    def load_model(self, param_list):
        import pickle
        with open(load_path, 'rb') as f:
            params = pickle.load(f)
        idx = 0
        for layer in self.layers:
            if hasattr(layer, 'params'):
                layer.params = params[idx]
                layer.W = layer.params['W']
                layer.b = layer.params['b']
                idx += 1
        
    def save_model(self, save_path):
        import pickle
        params = []
        for layer in self.layers:
            if hasattr(layer, 'params'):
                params.append(layer.params)
        with open(save_path, 'wb') as f:
            pickle.dump(params, f)