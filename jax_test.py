import jax
import jax.numpy as jnp
import torch
import torch.nn as nn
from flax import nnx

def test_linear_mse(in_dim=8, out_dim=16, batch=64, key=jax.random.PRNGKey(0)):
    # 拆分随机数种子：用于 Linear 参数、输入、GT
    k_params, k_x, k_gt = jax.random.split(key, 3)

    # 初始化 Linear（nnx 需要 nnx.Rngs，而不是普通字典）
    linear = nnx.Linear(in_dim, out_dim, rngs=nnx.Rngs(k_params))

    # 随机输入和 GT（正态分布）
    x = jax.random.normal(k_x, (batch, in_dim))
    gt = jax.random.normal(k_gt, (batch, out_dim))

    # 前向
    y = linear(x)

    # 均方差
    mse = jnp.mean((y - gt) ** 2)
    return y, gt, mse


def test_linear_mse_torch(in_dim=8, out_dim=16, batch=64, device="cpu", seed=0):
    torch.manual_seed(seed)

    # 初始化 Linear
    linear = nn.Linear(in_dim, out_dim, bias=True, device=device)
    # 使初始化方式更接近 JAX/Flax（LeCun normal for weights, zeros for bias）
    with torch.no_grad():
        torch.nn.init.normal_(linear.weight, mean=0.0, std=1.0 / (in_dim**0.5))
        # torch.nn.init.xavier_uniform_(linear.weight)
        # if linear.bias is not None:
        #     torch.nn.init.zeros_(linear.bias)
    nn.init.xavier_uniform_(linear.weight)
    # nn.init.zeros_(linear.weight)
    # 随机输入和 GT（正态分布）
    x = torch.randn(batch, in_dim, device=device)
    gt = torch.randn(batch, out_dim, device=device)

    # 前向
    y = linear(x)

    # 均方差
    mse = torch.mean((y - gt) ** 2)
    return y, gt, mse

# 示例运行
if __name__ == "__main__":
    y, gt, mse = test_linear_mse()
    print("y shape:", y.shape)
    print("gt shape:", gt.shape)
    print("JAX MSE:", float(mse))

    y_t, gt_t, mse_t = test_linear_mse_torch()
    print("torch y shape:", tuple(y_t.shape))
    print("torch gt shape:", tuple(gt_t.shape))
    print("torch MSE:", float(mse_t))