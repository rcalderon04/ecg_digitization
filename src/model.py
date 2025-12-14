import torch
import torch.nn as nn
import torchvision.models as models

class ECGModel(nn.Module):
    def __init__(self, num_leads=12, seq_len=1000, pretrained=True, hidden_dim=512, dropout_rate=0.2):
        """
        Args:
            num_leads (int): Number of ECG leads to predict.
            seq_len (int): Length of the output time series per lead.
            pretrained (bool): Whether to use pretrained backbone.
            hidden_dim (int): Hidden dimension size for the prediction head.
            dropout_rate (float): Dropout probability.
        """
        super(ECGModel, self).__init__()
        self.num_leads = num_leads
        self.seq_len = seq_len
        
        # Backbone: ResNet18
        # We need to adapt the first layer if inputs are grayscale, but usually we load RGB via cv2
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        
        # Remove the original fc layer
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        # Prediction Head
        # Output size: num_leads * seq_len
        # Using a simple MLP head
        self.head = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, num_leads * seq_len)
        )

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input images of shape (B, C, H, W)
        Returns:
            torch.Tensor: Predicted signals of shape (B, num_leads, seq_len)
        """
        # Feature extraction
        features = self.backbone(x)
        
        # Prediction
        flat_output = self.head(features)
        
        # Reshape to (B, num_leads, seq_len)
        output = flat_output.view(-1, self.num_leads, self.seq_len)
        
        return output
