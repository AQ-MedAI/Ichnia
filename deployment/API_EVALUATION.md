# 使用远程 API 运行三种 harness

`api_run.py` 不启动 vLLM，也不使用本机 GPU。它先对三种 harness 各运行样本中的第 1 题，要求最终答案非空，轨迹中有成功的 search 和 visit，再执行其余 99 题。首题计入完整评测，不重复采集。默认并发 6 个题目。

```bash
python3 deployment/api_run.py --settings /absolute/path/to/run-settings.json
```

配置 JSON 需要 `repo`（仓库绝对路径）、`root`（共享输出根目录）、`local`（节点本地暂存目录）、`model`、`summary_model`、`judge_model`、`model_endpoint`、`tools_endpoint`、`credentials_file`。模型端点是完整的 `/v1/chat/completions` URL，工具端点支持 jina-search/jina-read genericCall。可另设 `judge_endpoint` 和 `judge_credentials_file`。判分服务仅支持 Responses 时，设置 `judge_api: "responses"` 并把 `judge_endpoint` 指向完整的 `/v1/responses`；仅接收模型身份匹配、完整结束且非空的文本，不把不完整流当作有效判分。`gateway_port` 与 `pack_ports`（按三种 variant 名称映射）建议显式固定，以保持判分缓存的端点身份稳定。

凭据文件必须在仓库外且权限为 0600，内容为 `{"API_KEY":"...","EXTRA_HEADERS":{"X-Custom-Token":"..."}}`，`EXTRA_HEADERS` 可省略。凭据只由本地 API 代理读取；运行配置和轨迹不写入上游密钥。代理只监听 loopback。

模型采用 OpenAI-compatible API；本地 Qwen/vLLM 的模板参数不会发送给远程服务。三种 harness 的工具、轮数、折叠阈值、自我验证及候选选择逻辑保持原配置。网页摘要由 `summary_model` 执行并关闭 thinking。当前入口要求 summary_model 与主模型一致。

find/read 的原有证据容量保护需要精确 token 数。API 代理向相同模型发送 `max_tokens=1` 请求并读取 `usage.prompt_tokens`，作为服务端 tokenizer 的准确计数；不会执行该计数请求返回的工具调用。计数会产生少量额外 API 请求，缺失有效计数时拒绝继续，不能用字符估算冒充精确计数。

每个 harness 使用独立共享目录。逐轮检查点和完成索引保存在 `committed-packs/node-0`，完整轨迹保存在 `artifact-packs/slot-*`。日志暂存于 `local`，完成时一起打包并回读验证。`manifest.json` 固定输入、源码、API 启动代码和运行配置；更改这些配置需要新的输出根目录。

同一主机上重新执行原命令可跳过有完成凭据的题目，并从未完成题的已提交检查点继续。不要让两个控制器同时管理同一个输出根目录。控制器和 pack 服务须保持原本地暂存目录；共享盘上的提交序号在异常退出后也会校验。若某题失败，保存故障日志及检查点，最终报告 `rollout_incomplete`，不将失败题当作已完成。

所有题完成后调用现有判分入口，按各 harness 自身的有效非空答案统计。沿用仓库中的固定 BrowseComp 判分提示和解析规则；逐题判分结果持久化保存。运行阶段写入 `root/events`，`smoke_passed.json` 保存真实首题验证证据。

本入口支持 `--smoke-only`，仅运行首题验证。若任一首题未产生有效答案，或未证明 search/visit 成功，不自动启动 300 条正式轨迹。

首题还会拒绝出现过 `model_error` 的轨迹，即使随后强制作答获得答案也不能通过。上游明确返回特定 prefill schema 400 时，对完全相同的请求最多尝试三次并记录每次重试；持续失败仍返回错误。其他参数错误不按此策略重试。
