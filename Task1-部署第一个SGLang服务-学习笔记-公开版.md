# Task 1｜部署你的第一个 SGLang 服务 · 学习笔记

> 教程原文：https://github.com/datawhalechina/zero-to-sglang/blob/main/course-material/ch/part0/Part0-部署你的第一个SGLang服务.md

## 1. 概念

**这一课要做的事：把模型装到显卡上，开一个服务窗口，然后向它提问。**

| 概念 | 一句话解释 |
| --- | --- |
| 模型（Qwen3-0.6B） | 约 1.5 GB 的"大脑"，本身不会对外服务 |
| 推理引擎（SGLang） | 把模型加载到显卡上、接收请求、算出回答；好的引擎能让同一块显卡扛下多好几倍的请求 |
| 服务（server） | 引擎开出的窗口，通过网络向它发请求 |
| CUDA Version | `nvidia-smi` 右上角的数字，决定安装时选哪组命令 |
| token | 模型处理文字的最小单位，`max_tokens` 限制回答的长度 |

## 2. 步骤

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

补充两点：

- SGLang 的接口与 OpenAI API 兼容，用 Python 时把 `openai` 库的 `base_url` 换成 `http://127.0.0.1:30000/v1` 即可。
- Qwen3 会先输出一段思考过程，这是正常设计，在请求里加 `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` 可以关闭。

## 3. 问题与解决方案

| 问题 | 解决方案 |
| --- | --- |
| 没有 NVIDIA 显卡，或是 Windows / macOS | 在 AutoDL 等平台按小时租一张入门级 GPU，从第 2 步开始 |
| 显存不够（OOM） | 启动时加 `--mem-fraction-static 0.6 --context-length 8192` |
| RTX 20 系 / T4 等老卡报错 | 启动时加 `--attention-backend triton` |
| CUDA 相关错误 | 驱动是 CUDA 12 却装了 CUDA 13 的依赖，补跑 CUDA 12 的三条命令 |
| 模型下载卡住 | `HF_ENDPOINT` 只对当前终端有效，必须在启动服务的那个终端里设置 |
| address already in use | 端口被占用，启动时加 `--port 30001` |
| 终端提示 `curl: command not found` | 换用 Python 发请求：`python3 -c "import urllib.request as u; print('HTTP', u.urlopen('http://localhost:30000/health').status)"` |

**实测补充（RTX 2080 Ti）：** 只加 `--attention-backend triton` 还不够，启动时会编译一个算子并报 CUDA 版本错误，原因是环境里的编译器和运行库版本不一致。把两者统一后即可正常启动：

```bash
uv pip install "nvidia-cuda-nvcc==13.5.79" "nvidia-cuda-crt==13.5.79" "nvidia-cuda-runtime==13.5.76"
```

提问时附上完整命令、完整报错文字、`nvidia-smi` 输出和 SGLang 版本号。

## 4. 心得

- **先看环境再装。** `nvidia-smi` 的 CUDA Version 决定后面用哪组命令，看错了就会在启动时报 CUDA 错误。
- **设置和启动要在同一个终端。** `export` 只对当前终端有效，换一个终端就失效，下载会卡住却不报错。
- **启动服务的终端不能关。** 关掉终端服务就停了，后面的操作要新开终端。
- **老显卡要多调一步。** 按教程加参数后仍可能报错，把报错文字看完整、找到版本不一致的地方，比盲目重装更有效。
