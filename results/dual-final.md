# Phase 6 · 独立复核结果

累计按申请全额预留 1657/2160 GPU 分钟。原始源域 865 组已复算，外部两阶段重新按物理深度行号核验 11,880 行逐井结果。未调用 FORCE 外层测试。
固定 T=128。GRU 和 Transformer 使用 Reg-Seq2Seq 重叠平均，XGBoost 使用同段覆盖窗口摘要，SwiGLU 使用当前点。18 井等权 RMSE，单位 g/cm³。两列训练数据不同，差值仅作描述。

|   inputs | model       |   rmse_transfer |   rmse_local |   local_minus_transfer |
|---------:|:------------|----------------:|-------------:|-----------------------:|
|        5 | GRU         |       0.0879369 |    0.0755258 |             -0.0124110 |
|        5 | SwiGLU      |       0.0848634 |    0.0760008 |             -0.0088627 |
|        5 | Transformer |       0.0926806 |    0.0771223 |             -0.0155583 |
|        5 | XGBoost     |       0.0850500 |    0.0763432 |             -0.0087068 |
|        3 | GRU         |       0.1215124 |    0.0921014 |             -0.0294110 |
|        3 | SwiGLU      |       0.1155070 |    0.0932945 |             -0.0222125 |
|        3 | Transformer |       0.1238789 |    0.0979366 |             -0.0259422 |
|        3 | XGBoost     |       0.1206235 |    0.0977776 |             -0.0228458 |

巴西五输入按数值代理使用 DT 和 RESD，三输入完全去掉两者后重新拟合。两组使用同一套五输入齐备井段，不代表更宽的覆盖范围。零样本预测先封存，再评分。零样本结果封存后才拟合本地模型。T=98 对照仅改变冻结模型的输入长度。

Bione et al. (2024), CC BY 4.0, https://zenodo.org/records/10680486 . NPHI percent divided by 100. DT in µs/ft is a sonic proxy with wave type unconfirmed. RESD is documented as ohm/m. No conversion to Ω·m is asserted. DT_RESD removes both in training and inference. RHOB in g/cm³.
