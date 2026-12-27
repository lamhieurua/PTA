# 04. Pipeline Triển khai & Kế hoạch Chi tiết

## Quy trình 5 bước thực nghiệm:

```
[1. Forward Model] ──> [2. Preprocessing & Noise] ──> [3. Dataset Split]
                                                              │
                                                              ▼
[5. Real Well Testing] <── [4. Training & Explainability (Grad-CAM)]
```

### Tiêu chí Đánh giá (Evaluation Metrics):
1. **Độ chính xác nhận diện chế độ:** F1-Macro $\ge 92\%$.
2. **Độ ổn định với nhiễu:** Kiểm tra F1-score khi tăng mức nhiễu $\sigma$ từ $1\%$ lên $10\%$.
3. **Thời gian suy luận:** $< 50$ ms cho một đường cong thử vỉa.
