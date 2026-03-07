"""
LSTM Temporal Model Architecture
Temporal behavioral modeling using BiLSTM with Attention for fatigue detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class AttentionLayer(nn.Module):
    """Scaled Dot-Product Attention mechanism."""
    
    def __init__(self, hidden_size: int, num_heads: int = 4):
        """
        Initialize attention layer.
        
        Args:
            hidden_size: Size of hidden states
            num_heads: Number of attention heads
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.fc_out = nn.Linear(hidden_size, hidden_size)
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply attention.
        
        Args:
            query: (batch_size, seq_len, hidden_size)
            key: (batch_size, seq_len, hidden_size)
            value: (batch_size, seq_len, hidden_size)
            
        Returns:
            (output, attention_weights)
        """
        batch_size = query.shape[0]
        
        Q = self.query(query)
        K = self.key(key)
        V = self.value(value)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attention_weights = F.softmax(scores, dim=-1)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        
        # Concatenate heads
        context = context.transpose(1, 2).contiguous()
        context = context.view(batch_size, -1, self.hidden_size)
        
        output = self.fc_out(context)
        
        return output, attention_weights


class LSTMTemporalModel(nn.Module):
    """
    BiLSTM-based Temporal Model with Attention for Drowsiness Detection.
    
    Architecture:
    - Input: (batch_size, seq_len, feature_dim)
    - BiLSTM layers for temporal modeling
    - Attention mechanism for temporal importance weighting
    - Dense layers for classification
    - Output: (batch_size, num_classes)
    """
    
    def __init__(self, config: dict):
        """
        Initialize LSTM model.
        
        Args:
            config: Model configuration dictionary
        """
        super().__init__()
        self.config = config
        
        # Extract config parameters
        feature_dim = config.get('features', {}).get('total_feature_dim', 10)
        hidden_size = config.get('lstm', {}).get('hidden_size', 128)
        num_layers = config.get('lstm', {}).get('num_layers', 2)
        dropout = config.get('lstm', {}).get('dropout', 0.3)
        num_classes = config.get('output', {}).get('num_classes', 3)
        use_attention = config.get('attention', {}).get('use_attention', True)
        num_heads = config.get('attention', {}).get('num_heads', 4)
        dense_dims = config.get('dense', {}).get('hidden_dims', [256, 128, 64])
        dense_dropout = config.get('dense', {}).get('dropout_rates', [0.3, 0.2, 0.1])
        
        # LSTM Layer
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        lstm_output_size = hidden_size * 2  # bidirectional
        
        # Attention Layer
        self.use_attention = use_attention
        if use_attention:
            self.attention = AttentionLayer(lstm_output_size, num_heads)
        
        # Batch Normalization
        self.use_batch_norm = config.get('regularization', {}).get('use_batch_norm', True)
        if self.use_batch_norm:
            self.bn_lstm = nn.BatchNorm1d(lstm_output_size)
        
        # Dense Layers
        dense_layers = []
        in_dim = lstm_output_size
        
        for i, out_dim in enumerate(dense_dims):
            dense_layers.append(nn.Linear(in_dim, out_dim))
            dense_layers.append(nn.ReLU())
            dense_layers.append(nn.Dropout(dense_dropout[i]))
            in_dim = out_dim
            
        self.dense_net = nn.Sequential(*dense_layers)
        
        # Output layer
        self.output_layer = nn.Linear(in_dim, num_classes)
        self.output_activation = nn.Softmax(dim=1)
        
        logger.info(f"Initialized LSTMTemporalModel: {feature_dim}→LSTM({hidden_size})→Attn→Dense({dense_dims})→{num_classes}")
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, seq_len, feature_dim)
            
        Returns:
            Output logits (batch_size, num_classes)
        """
        # LSTM
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Apply attention
        if self.use_attention:
            attended_out, attention_weights = self.attention(lstm_out, lstm_out, lstm_out)
            self.attention_weights = attention_weights
        else:
            attended_out = lstm_out
            
        # Global average pooling over time dimension
        pooled = torch.mean(attended_out, dim=1)  # (batch_size, hidden_size*2)
        
        # Batch normalization
        if self.use_batch_norm:
            pooled = self.bn_lstm(pooled)
            
        # Dense layers
        dense_out = self.dense_net(pooled)
        
        # Output
        logits = self.output_layer(dense_out)
        
        return logits
        
    def forward_with_attention(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with attention weights returned.
        
        Returns:
            (logits, attention_weights)
        """
        # LSTM
        lstm_out, _ = self.lstm(x)
        
        # Apply attention
        if self.use_attention:
            attended_out, attention_weights = self.attention(lstm_out, lstm_out, lstm_out)
        else:
            attended_out = lstm_out
            attention_weights = None
            
        # Pooling
        pooled = torch.mean(attended_out, dim=1)
        
        if self.use_batch_norm:
            pooled = self.bn_lstm(pooled)
            
        # Dense layers
        dense_out = self.dense_net(pooled)
        
        # Output
        logits = self.output_layer(dense_out)
        
        return logits, attention_weights


class ResidualLSTMBlock(nn.Module):
    """Residual LSTM block with skip connections."""
    
    def __init__(self, feature_dim: int, hidden_size: int, dropout: float = 0.3):
        """Initialize residual block."""
        super().__init__()
        self.lstm = nn.LSTM(
            feature_dim,
            hidden_size,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )
        self.fc = nn.Linear(hidden_size * 2, feature_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply residual LSTM block."""
        lstm_out, _ = self.lstm(x)
        out = self.fc(lstm_out)
        out = self.dropout(out)
        
        # Skip connection
        if out.shape == x.shape:
            out = out + x
            
        return out


class AdvancedTemporalModel(nn.Module):
    """
    Advanced temporal model with residual connections and multi-scale features.
    
    Useful for capturing both short-term fluctuations and long-term trends.
    """
    
    def __init__(self, config: dict):
        """Initialize advanced model."""
        super().__init__()
        self.config = config
        
        feature_dim = config.get('features', {}).get('total_feature_dim', 10)
        hidden_size = config.get('lstm', {}).get('hidden_size', 128)
        num_classes = config.get('output', {}).get('num_classes', 3)
        
        # Multi-scale LSTM processing
        self.short_term_lstm = nn.LSTM(feature_dim, hidden_size, batch_first=True, bidirectional=True)
        self.long_term_lstm = nn.LSTM(feature_dim, hidden_size, batch_first=True, bidirectional=True)
        
        # Fusion layer
        self.fusion = nn.Linear(hidden_size * 4, hidden_size * 2)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with multi-scale processing."""
        # Short-term processing (use all frames)
        short_out, _ = self.short_term_lstm(x)
        short_pooled = torch.mean(short_out, dim=1)
        
        # Long-term processing (skip frames - stride=2)
        long_out, _ = self.long_term_lstm(x[:, ::2, :])
        long_pooled = torch.mean(long_out, dim=1)
        
        # Fuse representations
        combined = torch.cat([short_pooled, long_pooled], dim=1)
        fused = self.fusion(combined)
        
        # Classify
        logits = self.classifier(fused)
        
        return logits


def create_model(config: dict, model_type: str = 'lstm') -> nn.Module:
    """
    Factory function to create models.
    
    Args:
        config: Configuration dictionary
        model_type: Type of model ('lstm', 'advanced')
        
    Returns:
        Model instance
    """
    if model_type == 'lstm':
        return LSTMTemporalModel(config)
    elif model_type == 'advanced':
        return AdvancedTemporalModel(config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test model
    config = {
        'features': {'total_feature_dim': 10},
        'lstm': {'hidden_size': 128, 'num_layers': 2, 'dropout': 0.3},
        'attention': {'use_attention': True, 'num_heads': 4},
        'dense': {'hidden_dims': [256, 128], 'dropout_rates': [0.3, 0.2]},
        'output': {'num_classes': 3},
        'regularization': {'use_batch_norm': True}
    }
    
    model = LSTMTemporalModel(config)
    x = torch.randn(32, 30, 10)
    out = model(x)
    print(f"Output shape: {out.shape}")
