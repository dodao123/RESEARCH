import torch
import torch.nn as nn

class SimpleBoundaryLoss(nn.Module):
    """
    Boundary Loss approximation using Max Pooling.
    Penalizes the discrepancy between the boundaries of the 
    predicted mask and ground truth. Works exactly like morphological gradient
    (Dilation(X) - X) but is 100% differentiable and fast on Cuda.
    """
    def __init__(self, apply_nonlin=None):
        super().__init__()
        self.pool = nn.MaxPool3d(kernel_size=3, stride=1, padding=1)
        self.apply_nonlin = apply_nonlin

    def forward(self, net_output, target):
        """
        net_output: (B, C, Z, Y, X) raw logits or probabilities.
        target: (B, 1, Z, Y, X) class labels.
        """
        if self.apply_nonlin is not None:
            net_output = self.apply_nonlin(net_output)

        shp_x = net_output.shape
        shp_y = target.shape
        
        # Create one-hot target
        with torch.no_grad():
            if len(shp_x) != len(shp_y):
                target = target.view((shp_y[0], 1, *shp_y[1:]))
            if all([i == j for i, j in zip(net_output.shape, target.shape)]):
                y_onehot = target
            else:
                target = target.long()
                y_onehot = torch.zeros(shp_x, device=net_output.device)
                y_onehot.scatter_(1, target, 1).float()

        # Dilation(X) - X is a fast way to get boundaries
        # Ignore class 0 (background) to focus purely on organ edges
        pred_boundary = self.pool(net_output[:, 1:]) - net_output[:, 1:]
        true_boundary = self.pool(y_onehot[:, 1:]) - y_onehot[:, 1:]

        # Mean Squared Error penalizes boundary deviation heavily
        mse_loss = torch.mean((pred_boundary - true_boundary) ** 2)
        
        return mse_loss
