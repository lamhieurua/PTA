"""
Kiến trúc 1D Transformer Encoder cho dữ liệu chuỗi Phân tích Áp suất Chuyển tiếp.
Bắt mối quan hệ phụ thuộc thời gian toàn cục giữa các pha dòng chảy Early-time, Middle-time và Late-time.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding cho 1D Time Series.
    """
    def __init__(self, d_model, max_len=500):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) # [1, Max_Len, D_Model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: [Batch, Seq_Len, D_Model]
        x = x + self.pe[:, :x.size(1), :]
        return x

class ConvTokenizer1D(nn.Module):
    """
    Tầng Tokenizer tích chập 1D đa tỷ lệ kết hợp Nhúng Vi Phân Vật Lý (Physics-Differential Tokenizer):
    Chuyển đổi chuỗi log 2 kênh + đạo hàm bậc 1, bậc 2 và chênh lệch kênh thành chuỗi vector n-gram
    giàu ngữ cảnh [Batch, Seq_Len, d_model], nắm bắt độ dốc cục bộ vi mô trước khi đưa vào Attention toàn cục.
    """
    def __init__(self, in_channels=2, d_model=128):
        super(ConvTokenizer1D, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, d_model // 2, kernel_size=5, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(d_model // 2)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(d_model // 2, d_model, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(d_model)
        
        phys_in_dim = in_channels * 3 + 1
        self.phys_conv = nn.Sequential(
            nn.Conv1d(phys_in_dim, d_model, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(d_model)
        )

    def forward(self, x):
        # x shape: [Batch, 2, Seq_Len]
        dx = x[:, :, 1:] - x[:, :, :-1]
        dx = torch.cat([dx[:, :, :1], dx], dim=-1)
        ddx = dx[:, :, 1:] - dx[:, :, :-1]
        ddx = torch.cat([ddx[:, :, :1], ddx], dim=-1)
        ch_diff = x[:, :1, :] - x[:, -1:, :]
        phys_in = torch.cat([x, dx * 5.0, ddx * 10.0, ch_diff], dim=1)

        out = self.act(self.bn1(self.conv1(x)))
        out = self.act(self.bn2(self.conv2(out)) + self.phys_conv(phys_in))
        # Chuyển về định dạng chuỗi [Batch, Seq_Len, d_model]
        return out.transpose(1, 2)

class DeepCrossAttentionTransformer1D(nn.Module):
    """
    Kiến trúc Deep Multi-Head Cross-Attention Transformer-1D SOTA Công Suất Cao:
    - Tokenizer: ConvTokenizer1D 128 chiều tích hợp vi phân bậc 1, bậc 2 và tỷ số kênh Bourdet.
    - Mã hóa vị trí: Sinusoidal Positional Encoding.
    - Deep Transformer Encoder: 6 tầng Attention, 8 Heads, Feedforward 512, Pre-LN (LayerNorm trước).
    - Class-Specific Cross-Attention Queries: 8 vector truy vấn chuyên biệt cho từng Flow Regime
      tự động định vị vùng thời gian quyết định của từng chế độ dòng chảy.
    - Multi-Head Attention Pooling Head: Trích xuất trọng số chú ý (Attention Maps)
      theo trục thời gian để giải thích trực quan thời điểm xuất hiện của từng flow regime.
    """
    def __init__(self, in_channels=2, seq_len=128, num_classes=8, d_model=128, nhead=8, num_layers=6, dim_feedforward=512, dropout=0.15):
        super(DeepCrossAttentionTransformer1D, self).__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.num_classes = num_classes
        
        self.tokenizer = ConvTokenizer1D(in_channels=in_channels, d_model=d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=seq_len + 32)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        
        # Attention Pooling Head (Học trọng số quan trọng của từng điểm thời gian)
        self.attn_pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.attn_pool_proj = nn.Linear(d_model, 1)
        
        # Class-Specific Cross-Attention Queries (Mỗi chế độ dòng có 1 query riêng)
        self.class_queries = nn.Parameter(torch.randn(1, num_classes, d_model) * 0.02)
        self.class_key_proj = nn.Linear(d_model, d_model)
        self.class_val_proj = nn.Linear(d_model, d_model)
        self.class_out_proj = nn.Linear(d_model, 1)
        
        # Nhánh phân vùng 3 giai đoạn thời gian (Early / Middle / Late)
        self.region_classifier = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, 128),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes)
        )
        
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes)
        )

    def extract_sequence_features(self, x):
        """Trích xuất chuỗi đặc trưng ẩn sau Transformer Encoder [Batch, Seq_Len, d_model]."""
        tokens = self.tokenizer(x)
        tokens = self.pos_encoder(tokens)
        feats = self.transformer_encoder(tokens)
        return feats

    def get_attention_weights(self, x):
        """
        Tính phân phối Attention Weights [Batch, Seq_Len] trên trục thời gian:
        Cho biết điểm đo / chu kỳ nào ảnh hưởng mạnh nhất đến quyết định chẩn đoán.
        """
        feats = self.extract_sequence_features(x)
        scores = self.attn_pool_proj(feats).squeeze(-1) # [Batch, Seq_Len]
        weights = F.softmax(scores, dim=-1)             # [Batch, Seq_Len]
        return weights

    def forward(self, x):
        feats = self.extract_sequence_features(x)       # [Batch, Seq_Len, d_model]
        
        # 1. Global Attention Pooling
        scores = self.attn_pool_proj(feats)             # [Batch, Seq_Len, 1]
        attn_weights = F.softmax(scores, dim=1)         # [Batch, Seq_Len, 1]
        pooled = torch.sum(feats * attn_weights, dim=1) # [Batch, d_model]
        logits_global = self.classifier(pooled)         # [Batch, num_classes]
        
        # 2. Class-Specific Cross-Attention
        keys = self.class_key_proj(feats)               # [Batch, Seq_Len, d_model]
        vals = self.class_val_proj(feats)               # [Batch, Seq_Len, d_model]
        scale = 1.0 / math.sqrt(self.d_model)
        # [1, C, D] x [B, D, L] -> [B, C, L]
        cls_scores = torch.matmul(self.class_queries, keys.transpose(1, 2)) * scale
        cls_attn = F.softmax(cls_scores, dim=-1)        # [B, C, L]
        cls_ctx = torch.matmul(cls_attn, vals)          # [B, C, D]
        logits_cls = self.class_out_proj(cls_ctx).squeeze(-1) # [B, C]
        
        # 3. Multi-Region Temporal Pooling (Early / Middle / Late)
        early_f = torch.mean(feats[:, :32, :], dim=1)
        mid_f = torch.mean(feats[:, 32:96, :], dim=1)
        late_f = torch.mean(feats[:, -32:, :], dim=1)
        reg_feats = torch.cat([early_f, mid_f, late_f], dim=1)
        logits_reg = self.region_classifier(reg_feats)
        
        return logits_global + 0.5 * logits_cls + 0.5 * logits_reg

class PTA1DTransformer(nn.Module):
    """
    Transformer Encoder Classifier chuẩn cho 2 kênh log-time series.
    """
    def __init__(self, in_channels=2, seq_len=128, num_classes=8, d_model=64, nhead=4, num_layers=3, dim_feedforward=128, dropout=0.2):
        super(PTA1DTransformer, self).__init__()
        
        self.input_proj = nn.Linear(in_channels, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=seq_len + 10)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        # x shape ban đầu: [Batch, 2, Seq_Len]
        # Chuyển đổi về: [Batch, Seq_Len, 2]
        x = x.transpose(1, 2)
        
        x_emb = self.input_proj(x)
        x_emb = self.pos_encoder(x_emb)
        
        feats = self.transformer_encoder(x_emb) # [Batch, Seq_Len, D_Model]
        pooled = torch.mean(feats, dim=1)        # Global Average Pooling
        
        logits = self.classifier(pooled)         # [Batch, Num_Classes]
        return logits
