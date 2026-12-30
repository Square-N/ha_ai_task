# AI Task (DashScope) for Home Assistant

<p align="center">
  <img src="custom_components/ha_ai_task/brand/icon.png" alt="AI Task icon" width="128" />
</p>

[![hacs_badge](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=Square-N&repository=ha_ai_task&category=integration)

接入阿里云百炼（DashScope）的 Home Assistant 自定义集成，提供 **Conversation（对话代理）**、**AI Task（智能任务）**、**STT（语音转文字）** 与 **TTS（文字转语音）** 能力。

> Fork 自 [yanfeng17/yanfeng_ai_task](https://github.com/yanfeng17/yanfeng_ai_task)，已将模型平台替换为阿里云百炼（DashScope）。语音平台结构参考了 [RockJesus/ha-ai](https://github.com/RockJesus/ha-ai)（MIT License，Copyright (c) 2026 RockJesus）。

## 主要特性

- **对话代理（Conversation）**：接入 Home Assistant Assist，支持绑定设备控制 API（`Assist`）。
- **AI Task 实体**：支持在自动化或脚本中调用百炼文本与图像模型，支持 `ai_task.generate_data`、`ai_task.generate_image` 和 `ai_task.evaluate`。
- **语音能力（STT / TTS）**：配置语音模型后，创建 STT/TTS 实体，支持 `zh-CN`、`en-US`、`ja-JP`、`ko-KR`。
- **提供常用模型选择，并可自定义模型**：
  - 文本 / 多模态：`qwen3.6-flash`、`qwen3.7-flash`、`qwen3.8-flash`、`qwen-plus`、`qwen-max`
  - 图像：`qwen-image-2.0-pro`
  - 语音识别：`qwen3-asr-flash`
  - 语音合成：`cosyvoice-v3-flash`（默认音色 `longanyang`）、`cosyvoice-v3-plus`、`qwen3-tts-flash`（默认音色 `Cherry`）

## 安装

### 方式一：通过 HACS 安装（推荐）

1. 点击上方 **Open your Home Assistant instance** 徽章，或在 **HACS → 集成 → 右上角菜单 → 自定义存储库** 中添加仓库地址：
   ```text
   https://github.com/Square-N/ha_ai_task
   ```
   类别选择 **Integration（集成）**。
2. 在 HACS 中搜索 **ha AI Task** 并下载。
3. 重启 Home Assistant。

### 方式二：手动安装

1. 下载本仓库中的 `custom_components/ha_ai_task/` 目录。
2. 将其复制到 Home Assistant 配置目录下的 `custom_components/ha_ai_task/`。
3. 重启 Home Assistant。

## 配置

1. 前往 **设置 → 设备与服务 → 添加集成 → 搜索 `AI Task (DashScope)`**。
2. 填写阿里云百炼（DashScope）API Key，选择默认对话模型、图像模型、可选的 STT / TTS 模型及采样参数（Temperature、Max Tokens）。如需使用决策模型，填写百炼业务空间 ID 并选择地域；也可以稍后在集成条目上通过“重新配置”补充。
3. 添加完成后，可在条目下的 **AI Conversation** / **AI Task** 子条目中分别调整提示词（Prompt）、绑定的 Home Assistant API、模型参数与语音模型。

## 兼容性

- **0.5.0+**：适配 Home Assistant **2026.11+**（新增决策模型 / `ai_task.evaluate`）
- **0.4.1**：适配 Home Assistant **2026.10+**
- **0.4.0**：适配 Home Assistant **2026.9**
- **0.3.10**：适配更早版本的 Home Assistant

## 说明

本项目是 Vibe Coding 产物，基于上游仓库修改，开发所用模型为 **DeepSeek V4.1 Flash 1214**，代码审查模型为 **Gemini 4 Hydrogen**。已经过实际部署验证，但用于生产环境仍建议复核配置与代码。

## License

[MIT](LICENSE)
