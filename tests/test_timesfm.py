import numpy as np
import timesfm

# 1. 加载预训练的 TimesFM 2.5（200M PyTorch 权重，Apache-2.0 开源许可证）
model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
    "google/timesfm-2.5-200m-pytorch"
)

# 2. 编译模型推理配置（例如预测未来 28 天）
model.compile(
    timesfm.ForecastConfig(
        max_context=1024,
        max_horizon=28,
        normalize_inputs=True,
        use_continuous_quantile_head=True,
        return_backcast=True,  # 后续调用 XReg 接口时需要开启
    )
)

# 3. 传入多条不等长历史序列（模型自动完成左填充与前缀掩码对齐）
# 示例：第一条为 365 天成熟单品，第二条为刚上架 14 天的短历史新品
inputs = [
    np.sin(np.linspace(0, 20, 365)) * 15 + 100,
    np.array(
        [
            12.0,
            15.0,
            14.0,
            18.0,
            22.0,
            25.0,
            20.0,
            16.0,
            19.0,
            21.0,
            24.0,
            28.0,
            30.0,
            26.0,
        ]
    ),
]

# 4. 零样本前向推理：同时返回点预测 [2, 28] 与分位数预测 [2, 28, 10]
point_forecast, quantile_forecast = model.forecast(
    horizon=28,
    inputs=inputs,
)

# 5. 打印预测结果
print("Point Forecast:\n", point_forecast)
print("Quantile Forecast:\n", quantile_forecast)


# 6. create an image visualization of the forecasts
import matplotlib.pyplot as plt

for i, (point, quantile) in enumerate(zip(point_forecast, quantile_forecast)):
    plt.figure(figsize=(10, 4))
    plt.plot(range(len(inputs[i])), inputs[i], label="History")
    plt.plot(range(len(inputs[i]), len(inputs[i]) + 28), point, label="Point Forecast")
    plt.fill_between(
        range(len(inputs[i]), len(inputs[i]) + 28),
        quantile[:, 0],  # lower quantile
        quantile[:, -1],  # upper quantile
        color="gray",
        alpha=0.3,
        label="Quantile Forecast",
    )
    plt.title(f"Forecast for Series {i + 1}")
    plt.legend()
    plt.show()
