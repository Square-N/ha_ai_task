# AI Task (DashScope) for Home Assistant

<p align="center">
  <img src="custom_components/ha_ai_task/brand/icon.png" alt="AI Task icon" width="128" />
</p>

[![hacs_badge](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=Square-N&repository=ha_ai_task&category=integration)

接入阿里云百炼（DashScope）的 Home Assistant 自定义集成，提供 **Conversation（对话代理）** 与 **AI Task（智能任务）** 能力，支持中文智能家居控制、多轮对话与图像生成。

> Fork 自 [yanfeng17/yanfeng_ai_task](https://github.com/yanfeng17/yanfeng_ai_task)，已将模型平台替换为阿里云百炼（DashScope）兼容接口。

## 主要特性

- **对话代理（Conversation）**：接入 Home Assistant Assist，支持绑定设备控制 API（`Assist`）。本地快捷设备控制依赖 Assist 流水线中启用「优先在本地处理命令」。
- **AI Task 实体**：支持在自动化或脚本中调用百炼文本与图像模型，支持自定义提示词与采样参数。
- **决策模型（Decision）**：配置百炼业务空间 ID 后，现有 AI Task 实体同时支持 `ai_task.evaluate`，可对文本或图片做是非判断、多选一和有序评分，返回概率分布。
- **内置常用百炼模型**：
  - 文本 / 多模态：`qwen3.6-flash`、`qwen3.7-flash`、`qwen3.8-flash`、`qwen-plus`、`qwen-max`
  - 图像：`qwen-image-2.0-pro`
  - 同时支持手动输入自定义模型名称。
- **标准 AI Task 服务**：使用 Home Assistant 自带的 `ai_task.generate_data`、`ai_task.generate_image` 和 `ai_task.evaluate`。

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
2. 填写阿里云百炼（DashScope）API Key，选择默认对话模型、图像模型及采样参数（Temperature、Max Tokens）。如需使用决策模型，填写百炼业务空间 ID 并选择地域；也可以稍后在集成条目上通过“重新配置”补充。
3. 添加完成后，可在条目下的 **AI Conversation** / **AI Task** 子条目中分别调整提示词（Prompt）、绑定的 Home Assistant API 与模型参数。

## 兼容性

- **0.5.3+**：移除本地 Layer 1 意图识别，本地快捷设备控制交由 Home Assistant Assist 流水线处理
- **0.5.0+**：适配 Home Assistant **2026.11+**（新增决策模型 / `ai_task.evaluate`）
- **0.4.1**：适配 Home Assistant **2026.10+**
- **0.4.0**：适配 Home Assistant **2026.9**
- **0.3.10**：适配更早版本的 Home Assistant

## 说明

本项目是 Vibe Coding 产物，基于上游仓库修改，开发所用模型为 **DeepSeek V4.1 Flash 1214**，代码审查模型为 **Gemini 4 Hydrogen**。已经过实际部署验证，但用于生产环境仍建议复核配置与代码。

## License

[MIT](LICENSE)
