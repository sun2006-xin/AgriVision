# AgriVision - 智慧农业病虫害监测与诊断平台

<p align="center">
  <strong>多模型图像分析 · 实时监控 · 边缘采集</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/License-Apache--2.0-green" alt="License">
  <img src="https://img.shields.io/badge/System_A-FastAPI-009688?logo=fastapi" alt="System A">
  <img src="https://img.shields.io/badge/System_B-Flask-000?logo=flask" alt="System B">
</p>

---

<p align="center">
  <img src="docs/images/banner.png" alt="AgriVision Banner" width="80%">
</p>

## 项目简介

AgriVision 是一个面向温室和田间场景的开源病虫害监测与辅助诊断平台。

项目将 ESP32-CAM 图像采集、计算机视觉、多模型 AI 推理、实时监控和告警通知连接起来。既可以上传单张作物图片进行多模型分析，也可以接入多路摄像头持续观察作物状态。

### 核心功能

- **智能诊断**：结合病害分类、目标检测、实例分割与图文匹配，展示各模型的分析结果，并生成中文辅助诊断报告。
- **实时监控**：接入 ESP32-CAM / IP 摄像头，采用 OpenCV HSV 和 YOLOv8 双引擎检测，结合多帧证据筛查异常。
- **现场数据管理**：支持独立摄像头任务、拍照及 SD 卡图片同步、历史记录、趋势统计和钉钉分级告警。
- **算法评估**：支持分层准确率、混淆矩阵、校准指标和现场阈值分析，并通过样本与模型哈希审计评估数据。
- **离线事件同步**：支持有界本地事件缓存和可选 HTTP / MQTT 同步；自动外发默认关闭。

## 系统架构

<p align="center">
  <img src="docs/images/architecture.png" alt="系统架构图" width="90%">
</p>

| 系统 | 定位 | 核心能力 |
|------|------|----------|
| **System A** | 智能诊断站 | 单张图像分析、五引擎诊断、辅助报告 |
| **System B** | 实时监控站 | 多摄像头接入、双引擎检测、多帧融合、告警 |

两个系统通过 REST API 松耦合，可独立部署。System B 可将当前帧发送给 System A 的 `/report` 接口进行深度诊断。

### System A：五引擎智能诊断站

```text
上传图片 → 分类 / 检测 / 分割 / 图文匹配 → 汇总视觉证据 → Qwen2-VL 辅助报告
```

| 引擎 | 模型 | 职责 |
|------|------|------|
| 分类 | ResNet-18（ONNX Runtime） | 12 类病害分类 |
| 目标检测 | YOLOv8n | 目标类别与边界框 |
| 实例分割 | YOLOv8n-seg（COCO 预训练） | 通用实例轮廓与面积信息 |
| 图文匹配 | Chinese-CLIP | 12 类中文描述的零样本匹配 |
| 报告生成 | Qwen2-VL-2B-Instruct | 综合图片与视觉证据，提供中文解释和建议 |

分类与图文匹配提供不确定性和拒识信息，检测与分割提供辅助视觉证据。Qwen2-VL 负责解释已有结果，不作为独立的诊断真值判定器。

### System B：双引擎实时监控站

```text
ESP32-CAM / IP 摄像头 → 图像采集 → HSV + YOLOv8 → DualVerifier → 多帧融合 → 告警 / 历史
```

| 引擎 | 作用 |
|------|------|
| OpenCV HSV | 按颜色阈值筛查异常区域，计算颜色占比 |
| YOLOv8n | 检测目标并提供边界框与类别证据 |
| DualVerifier / TemporalFusion | 综合两种检测结果，并按摄像头独立融合多帧证据 |

监控面板支持摄像头切换、多路大屏、检测历史和三级告警（通知 / 警告 / 严重），可使用钉钉 Webhook 接收通知。

> **使用边界**：项目用于实验与辅助筛查。仓库尚未公开可复核的真实标注集，未发布田间准确率、误报率或漏报率。通用分割模型不能直接视为专业病斑分割器，AI 报告也不能替代植保专业判断。真实设备长时间运行和生产环境部署仍需现场验证。

## 快速开始

### 环境要求

- Python 3.11+
- CPU 可运行；GPU 推理需安装与 CUDA 环境匹配的依赖。Qwen2-VL 完整报告生成需要充足的内存或显存
- ESP32-CAM 开发板（可选，用于边缘采集）

### 1. 克隆项目

```bash
git clone https://github.com/sun2006-xin/AgriVision.git
cd AgriVision
```

### 2. 安装依赖

```bash
# System A
pip install -r requirements-a.txt

# System B
pip install -r requirements-b.txt

# 可选：本地测试、MQTT 和浏览器冒烟依赖
pip install -r requirements-test.txt
pip install -r requirements-mqtt.txt
pip install -r requirements-ui-test.txt
```

### 3. 准备模型文件

公开仓库包含小型运行时权重，克隆后请确认模型文件完整。Chinese-CLIP 与 Qwen2-VL 权重会下载至 HuggingFace 缓存目录：

```
system_a/models/
├── best_model.onnx          # ResNet-18 导出的 ONNX 模型
├── best_model.pth           # ResNet-18 PyTorch 权重（训练与导出）
├── yolov8n.pt               # System A 目标检测模型
├── yolov8n-seg.pt           # 通用实例分割模型
└── hf_cache/                # Chinese-CLIP & Qwen2-VL (首次运行自动下载)

system_b/models/
└── best.pt                  # System B YOLOv8 病害/虫害检测模型
```

模型准备与替换方法详见 [System A 指南](docs/system-a-guide.md) 和 [System B 指南](docs/system-b-guide.md)。HuggingFace 缓存不纳入 Git；模型权重的再分发许可需单独核对。直接依赖版本已固定，传递依赖仍由 pip 解析。

ResNet-18 分类器可使用 `system_a/core/train_classifier.py` 训练，并由 `convert_to_onnx.py` 导出 ONNX。

### 4. 启动服务

```bash
# 方式一：一键启动全部（Windows）
start_all.bat

# 方式二：分别启动
start_a.bat    # System A → http://127.0.0.1:8000
start_b.bat    # System B → http://127.0.0.1:5000

# 方式三：手动启动（分别打开两个终端，均从仓库根目录执行）
# System A（本机默认回环地址）
cd system_a/core
python -m uvicorn app_fastapi:app --host 127.0.0.1 --port 8000

# System B
cd system_b/core
python app.py
```

### 5. 访问

| 服务 | 地址 | 说明 |
|------|------|------|
| System A 前端 | http://127.0.0.1:8000 | 五引擎诊断站（根路由直接返回 frontend.html） |
| System A API 文档 | http://127.0.0.1:8000/docs | FastAPI 自动生成的 Swagger UI |
| System B 监控面板 | http://127.0.0.1:5000 | 双引擎实时监控 |

## 项目结构

```text
AgriVision/
├── system_a/                # FastAPI 智能诊断站
│   ├── core/                # 推理 API、前端、数据库、训练与评估工具
│   └── models/              # 分类、检测、分割模型与 HF 缓存
├── system_b/                # Flask 实时监控站
│   ├── core/                # 多摄像头、检测、融合、告警、离线同步
│   ├── firmware/            # ESP32-CAM Arduino 固件
│   └── models/              # 监控模型
├── docs/                    # 技术文档、使用指南、路线图与图片
├── tools/                   # 评估、审计及测试工具
├── cameras.json             # 摄像头配置
├── start_all.bat            # Windows 一键启动 A+B
├── start_a.bat
├── start_b.bat
├── requirements-a.txt
├── requirements-b.txt
└── LICENSE
```

## 技术栈

| 层级 | 技术 |
|------|------|
| **后端框架** | FastAPI (System A) · Flask (System B) |
| **AI 推理** | ONNX Runtime · PyTorch · Ultralytics YOLOv8 · Transformers · Chinese-CLIP · Qwen2-VL |
| **图像处理** | OpenCV · Pillow |
| **前端** | 原生 HTML/CSS/JS |
| **数据存储** | SQLite（System A 诊断数据 · System B 检测历史） |
| **告警通知** | 钉钉 Webhook (三级告警: 通知/警告/严重) |
| **边缘设备** | ESP32-CAM (Arduino · MJPEG · SD卡自动存储) |
| **通信协议** | HTTP REST · 可选 MQTT 事件同步 |

## 详细文档

| 文档 | 内容 |
|------|------|
| [总体技术文档](docs/tech-doc.md) | 架构概览、快速启动、服务器部署指引 |
| [System A 指南](docs/system-a-guide.md) | 五引擎详解、API 文档、模型训练、Nginx 部署 |
| [System B 指南](docs/system-b-guide.md) | 双引擎架构、多摄像头配置、告警系统、ESP32 固件 |
| [算法评估与现场闭环](docs/algorithm-evaluation.md) | 严格评估清单、分层指标、校准、OOD/不确定性和多帧融合 |
| [System B 架构收口](docs/architecture-hardening.md) | Blueprint 路由、参数边界、任务生命周期和远程媒体认证 |
| [项目规划与技术路线图](docs/roadmap.md) | 开发阶段、完成记录、验收标准和后续计划 |

## 服务器部署

简要步骤（详见 [总体技术文档 - 服务器部署](docs/tech-doc.md#6-服务器部署概览)）：

1. **System A**：安装 Python + 模型文件（GPU 可选） → 设置 `AGRIVISION_API_TOKEN` → `uvicorn app_fastapi:app` 或 `deploy/start_system_a.ps1` → Nginx 反向代理 → 配置 HTTPS
2. **System B**：安装 Python + 模型文件 → 设置 `AGRIVISION_API_TOKEN` → `python app.py` → Nginx 反向代理 → 配置摄像头地址
3. **ESP32-CAM**：Arduino IDE 编译固件 → 修改 `config.h` 中的 WiFi 和服务器地址

System A/B 默认只监听本机；对外部署需配置至少 16 个字符的 `AGRIVISION_API_TOKEN`。自动事件同步默认关闭，按需配置 HTTP / MQTT；安全和同步配置详见使用指南。也可以直接使用：

```bash
docker compose -f docker-compose.system-b.yml up --build
```

Docker Compose 会从环境变量或 `.env` 读取 token，模型目录以只读方式挂载，运行数据写入 Docker volume。详细认证、限流、Webhook 和探针说明见 [System B 指南](docs/system-b-guide.md) 与 [System A 指南](docs/system-a-guide.md)。

> 如果模型下载受网络环境限制，可按 [System A 指南](docs/system-a-guide.md) 提前准备模型缓存。

## 贡献

欢迎 Issue 和 Pull Request！

## 许可证

本项目基于 [Apache License 2.0](LICENSE) 开源。衍生作品需保留 NOTICE 文件中的创始人声明。详见 [NOTICE](NOTICE)。

## 致谢

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — 目标检测与分割
- [Chinese-CLIP](https://github.com/OFA-Sys/Chinese-CLIP) — 中文图文对比学习
- [Qwen2-VL](https://github.com/QwenLM/Qwen2-VL) — 多模态大语言模型
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) — 跨平台推理加速
- [PlantDoc Dataset](https://github.com/prakhar21/PlantDoc-Dataset) — 植物病害图像数据集
