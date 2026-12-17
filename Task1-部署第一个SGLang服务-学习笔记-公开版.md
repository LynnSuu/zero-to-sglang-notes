# Task 1｜部署你的第一个 SGLang 服务 · 学习笔记

> 教程原文：https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part0/Part0-部署你的第一个SGLang服务.md

## 1. 步骤

| 步骤 | 命令 | 目的 |
| --- | --- | --- |
| 1. 检查显卡 | `nvidia-smi` | 确认有 N 卡，记下 CUDA Version |
| 2. 建独立环境 | `conda create -n sglang python=3.12 -y` 然后 `conda activate sglang` | 避免依赖和其他项目冲突 |
| 3. 安装 | `pip install uv` 然后 `uv pip install --prerelease=allow sglang` | CUDA Version 是 12.x 时，再补跑教程里 CUDA 12 的三条命令 |
| 4. 下载加速 | `export HF_ENDPOINT=https://hf-mirror.com` | 模型在国外，国内直连很慢 |
| 5. 启动服务 | `python3 -m sglang.launch_server --model-path Qwen/Qwen3-0.6B --host 0.0.0.0 --port 30000` | 看到日志出现 `The server is fired up and ready to roll!` 即成功 |
| 6. 发请求 | `curl http://localhost:30000/health`，再发第 6 步下方的对话请求 | 返回里有模型回答即完成 |

第 6 步的对话请求：

```bash
curl -s http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "用一句话介绍一下你自己。"}],
    "max_tokens": 512
  }'
```

实测效果（健康检查返回 200，对话请求返回模型的回答）：

![部署成功截图](images/task1-deploy-success.png)

## 2. 问题与解决方案

| 问题 | 解决方案 |
| --- | --- |
| 没有 NVIDIA 显卡 | 在 AutoDL 等平台按小时租一张入门级 GPU（原本以为可以用双系统，但是Linux系统没有api等等，所以我就还是决定用SWL2）|
| 代理卡了很久 | 重启也没用，可以重新登录换线路 |
| CUDA 相关错误 | 装了 CUDA 13 失败了，可以再装一遍，我还以为有什么地方出错了，后面发现只需要再执行一次就好了 |
| address already in use | 端口被占用，启动时加 `--port 30001` |


## 3. 心得

- **先看最适合的方式是什么再开始。** `nvidia-smi` 的 CUDA Version 决定后面用哪组命令，看错了就会在启动时报 CUDA 错误。
- **设置和启动要在同一个终端。** `export` 只对当前终端有效，换一个终端就失效，下载会卡住却不报错。
- **启动服务的终端不能关。** 关掉终端服务就停了，后面的操作要新开终端。
