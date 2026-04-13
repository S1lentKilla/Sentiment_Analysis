# Transformer Sentiment Analysis（中文文档）

一个支持多语言情感分析的 Transformer 项目，提供训练、评估、API 服务和可视化 Web 页面。

Github账号:S1lentKilla

## 功能概览

- 三分类情感识别：negative / neutral / positive
- 默认多语言模型（中文、英文及其他语言可用）
- 可选英语专用模型（英文输入优先路由）
- 一键 PowerShell 脚本：自动安装依赖、自动准备模型、启动 API 并打开页面
- Web 页面可视化概率、模型标签、语言标签

## 目录结构

- `src/train.py`：训练脚本
- `src/evaluate.py`：离线评估脚本
- `src/predict.py`：命令行单条预测
- `src/api.py`：FastAPI 服务
- `web/`：前端页面资源
- `install-deps.ps1`：一键安装依赖
- `prepare-model.ps1`：下载并准备模型目录
- `run-all.ps1`：一键运行全流程

## 环境要求

- Windows PowerShell 5.1+
- Python 3.9+

## 快速开始

### 1) 一键安装依赖

```powershell
.\install-deps.ps1
```

可选：先升级 pip

```powershell
.\install-deps.ps1 -UpgradePip
```

### 2) 一键启动（默认准备多语言 + 英语模型）

```powershell
.\run-all.ps1
```

脚本会自动：

- 检查并安装依赖（可跳过）
- 检查并准备默认多语言模型目录 `artifacts_cn_3class`
- 检查并准备英语模型目录 `artifacts_en_3class`（除非手动跳过）
- 启动 API 并打开 `http://127.0.0.1:8000/`

## 常用参数（run-all.ps1）

- `-SkipInstall`：跳过依赖安装
- `-UpgradePip`：安装前升级 pip
- `-ApiHost` / `-Port`：自定义监听地址和端口
- `-ModelDir` / `-ModelName`：自定义默认多语言模型
- `-EnModelDir` / `-EnModelName`：自定义英语模型
- `-SkipEnglishModel`：不准备英语模型，也不传 `--en-model-dir`
- `-NoAutoPrepareModel`：严格模式，模型目录无效时直接退出
- `-HfEndpoint`：模型下载镜像（默认 `https://hf-mirror.com`）

示例：仅用多语言模型启动

```powershell
.\run-all.ps1 -SkipEnglishModel -SkipInstall
```

## 单独准备模型

准备默认多语言模型：

```powershell
.\prepare-model.ps1 -ModelDir artifacts_cn_3class -ModelName "cardiffnlp/twitter-xlm-roberta-base-sentiment" -HfEndpoint "https://hf-mirror.com"
```

准备英语模型：

```powershell
.\prepare-model.ps1 -ModelDir artifacts_en_3class -ModelName "cardiffnlp/twitter-roberta-base-sentiment-latest" -HfEndpoint "https://hf-mirror.com"
```

## 手动运行 API

仅多语言模型：

```powershell
python src/api.py --model-dir artifacts_cn_3class --host 0.0.0.0 --port 8000
```

多语言 + 英语模型：

```powershell
python src/api.py --model-dir artifacts_cn_3class --en-model-dir artifacts_en_3class --host 0.0.0.0 --port 8000
```

## 训练与评估

训练：

```powershell
python src/train.py --data-path data/train.csv --output-dir artifacts
```

评估：

```powershell
python src/evaluate.py --model-dir artifacts --data-path data/test.csv --output-dir artifacts
```

命令行预测：

```powershell
python src/predict.py --model-dir artifacts_cn_3class --text "这款产品我非常喜欢"
```

## 数据格式

CSV 至少包含两列：

- `text`
- `label`（`negative` / `neutral` / `positive`）

示例：

```csv
text,label
This product is amazing,positive
The quality is poor,negative
It is okay,neutral
```

## 页面与接口

- Web 页面：`http://127.0.0.1:8000/`
- 健康检查：`GET /health`
- 推理接口：`POST /predict`

请求示例：

```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d '{"text":"I absolutely love this product!"}'
```

## 常见问题

- 在 `C:\Users\Administrator\Desktop\project` 运行 `run-all.ps1` 会失败：
  - 需要在项目目录 `C:\Users\Administrator\Desktop\project\transformer` 执行。
- 页面显示“英文模型未启用”：
  - 说明未准备英语模型目录或启动时使用了 `-SkipEnglishModel`。
