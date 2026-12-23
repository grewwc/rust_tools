# Model registry (models/)

`a`'s model configuration is split into separate JSON files in this directory, one file per model
(replacing the former single `models.json` file at the root). The loader (`src/bin/ai/model_names.rs`)
reads all `*.json` files sorted by file name, skipping non-JSON files such as `README.md`.

## Conventions

- File name: the loader reads every `*.json` file sorted by file name (lexicographic), so the file name defines the load
  order. The `NN-<key>.json` prefix is a convention, not something the loader enforces (`NN` is a sequence number starting
  at `01`; several existing files omit it). **Preserve the historical order** — the order is semantic
  (`default_candidate_rank` uses the load index as a tie-breaker, affecting the default model choice), so append new
  models at the end instead of inserting them in the middle.
- Each file holds one model object (a JSON array is also supported, for merged files on the user side).
  Field meanings are documented on `ModelDef` (`src/bin/ai/model_names.rs`).
- Delete a model = delete the corresponding file; adjust preferences = change the corresponding field.
- Same model with multiple credential sets/platforms = append separate suffixed entries, using the `platform` field
  to distinguish display names (handle = `name-platform`): `-alibaba` uses the pay-as-you-go
  dashscope endpoint + `api_key`; `-tokenplan` uses the Token Plan endpoint
  (`token-plan.cn-beijing.maas.aliyuncs.com`) + `token_plan.api_key`
  (referenced via `api_key_config_key`; credentials are not interchangeable, see `config_schema.rs`).

## Output limits and Chat Completions compatibility

- Normally declare the budget with `max_output_tokens` (alias `max_tokens`) and keep `context_window_tokens` larger than it. OpenAI's official Chat, and `/openai/v1/chat/completions` on `*.openai.azure.com` and `*.services.ai.azure.com`, send the limit as `max_completion_tokens`; legacy Azure deployment routes, custom domains, and other compatible gateways send `max_tokens` by default.
- Gateways that strictly require the modern field can configure `"max_completion_tokens": "8k"`. **Migration note**: this config name was previously only a budget alias, but now it also determines the Chat request field. If the gateway only accepts `max_tokens`, switch to `max_output_tokens` and keep the original value. Only one of the three budget names can be chosen.
- To only choose the field without setting a limit for ordinary requests, set `"use_max_completion_tokens": true`. Ordinary requests will not send a limit because of it; requests with a separate budget (e.g. critical-premise review) use the modern field. Responses and Messages still use the fields of their own protocols.

## User overrides

- New format (recommended): the `~/.config/rust_tools/models/` directory, with the same conventions as above; it takes precedence when the directory exists.
- Old format (compatibility): single-file override via `~/.config/rust_tools/models.json`.