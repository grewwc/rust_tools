# 模型注册表（models/）

`a` 的模型配置拆分为本目录下的独立 JSON 文件，每个文件对应一个模型
（替代原根目录单文件 `models.json`）。加载器（`src/bin/ai/model_names.rs`）
按文件名排序读取所有 `*.json`，跳过 `README.md` 等非 JSON 文件。

## 约定

- 文件名 = `NN-<key>.json`：`NN` 为两位序号（`01` 起），**保留历史顺序**——
  顺序有语义（`default_candidate_rank` 用索引做平手裁决，影响默认模型选择），
  新增模型请追加到末尾（下一个序号），不要插入中间。
- 每个文件内容是一个模型对象（也支持 JSON 数组形式，便于用户侧合并文件）。
  字段含义见 `ModelDef` 的文档注释（`src/bin/ai/model_names.rs`）。
- 删除模型 = 删除对应文件；调整偏好 = 改对应字段。
- 同一模型多凭证集/多平台 = 追加带后缀的独立条目，用 `platform` 字段
  区分展示名（handle = `name-platform`）：`-alibaba` 走按量计费的
  dashscope 端点 + `api_key`；`-tokenplan` 走 Token Plan 端点
  （`token-plan.cn-beijing.maas.aliyuncs.com`）+ `token_plan.api_key`
  （经 `api_key_config_key` 引用，凭证不通用，见 `config_schema.rs`）。

## 输出上限与 Chat Completions 兼容性

- 通常用 `max_output_tokens`（别名 `max_tokens`）声明预算，并让 `context_window_tokens` 大于它。OpenAI 官方 Chat，以及 `*.openai.azure.com`、`*.services.ai.azure.com` 上的 `/openai/v1/chat/completions`，使用 `max_completion_tokens` 发送上限；旧版 Azure deployment 路由、自定义域名和其它兼容网关默认发送 `max_tokens`。
- 严格要求现代字段的网关可配置 `"max_completion_tokens": "8k"`。**迁移注意**：这个配置名原先只是预算别名，现在也决定 Chat 的请求字段。若网关只收 `max_tokens`，请改用 `max_output_tokens` 并保留原值。三个预算名只能选一个。
- 若只想选字段、不想给普通请求设上限，可设 `"use_max_completion_tokens": true`。普通请求不会因此多发上限；有单独预算的请求（例如关键前提复核）会用现代字段。Responses 和 Messages 仍使用各自协议的字段。

## 用户覆盖

- 新格式（推荐）：`~/.config/rust_tools/models/` 目录，约定同上；目录存在时优先。
- 旧格式（兼容）：`~/.config/rust_tools/models.json` 单文件覆盖。