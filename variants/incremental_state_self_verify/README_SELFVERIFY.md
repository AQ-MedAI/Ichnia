# incremental_state_self_verify · forced-final-choice-v2

本变体在共享 `harness/` 之上启用**有界自检 + 强制最终选择**。它与 `incremental_state`
共用同一套源码，仅通过本目录的 `suite.json` / `template.yaml` 打开 `self_verification`
开关；相关实现位于共享 `harness/` 中（见下方代码入口）。

## 当前行为

1. 使用 incremental_state（含 commit_research_state / state_delta）完成首次作答 C0。
2. 最多 3 次独立自检。某次判断 correct，则立即提交当前答案。
3. 自检 incorrect 或无法解析，携带自检反馈重新搜索作答，最多生成 C1、C2、C3，总共最多 4 份作答记录。
4. 第 3 次检查仍未通过时，最后一次重答完成后，额外执行**仅选择答案**的模型调用。它比较原问题、已有候选及自检反馈，必须选出 C0—C3 中一个有效候选；程序原样取出该候选作为最终答案。这个步骤不再搜索，也不生成第 5 份答案。

第 4 份候选不再开启第 4 次反思；其可与之前候选一起参与最终选择。初答若没有有效答案，则显式保留失败，不伪造候选。重答为空白或 `No \boxed{} content found in the final answer.` 时保留记录，但不会进入选择池。自检未通过但最终选出答案时，`verification_passed` 仍为 false，保留真实的最后一次 verdict，不能伪装成验证通过。

选择器使用同一个主模型，仅返回 `{"candidate_id":"C0","rationale":"简短比较理由"}`。关闭工具，输出预算 8192 tokens；编号或格式错误最多尝试 3 次，范围外编号/合并答案/新答案均拒绝。3 次选择格式都不合格时，显式退回最近一次有效的已有候选并记录 fallback。网络、存储或模型基础设施错误会抛出，由同任务检查点恢复；不会伪装成格式 fallback。

## 代码入口（均在共享 `harness/` 中）

- `harness/recipe/web_search/agent/orchestrator.py`：有界自检/重答流程、收集候选、触发最后选择、最终输出归档。
- `harness/recipe/web_search/agent/candidate_selection.py`：无工具强制选择、候选编号解析、格式修正、持久化和恢复。
- `harness/recipe/web_search/config.py`：`SelfVerificationConfig` 自检配置（本变体通过 yaml 打开 `enabled`，并限制重答次数、禁止外层任务重试/sweep 放大）。
- `../../deployment/protocol.py`：按 `suite.json` 注入增量状态与自检配置。
- `validate_reflection.py` / `validate_forced_selection.py`：自检与强制选择的离线验证脚本。

## 审计与恢复

主轨迹 `metadata.self_verification` 保存完整 `answer_candidates`，以及 `forced_final_selection` 的提示词、每次模型响应、选择编号、理由、是否模型选择或格式兜底、是否重放已完成决策。原自检与重答子轨迹仍保存在 `self_verification/`。

选择决策按原题、任务 ID、候选池和 release 身份绑定，在任务 checkpoint root 下保存 `selection.json`；已有 pack 服务时写入同一共享归档。已完成的选择恢复时直接复用，格式修正到第几次也会恢复。候选池/题目/release 不一致则拒绝复用。不读取标准答案，不读取 judge 分数，不按 ground truth 挑候选。

## 数据集说明

本变体最初在 289 题 BrowseComp-zh 数据上评测。当前仓库统一提供原 BrowseComp 输入的前 100 条记录，suite 的题数和哈希与该样本一致。自我验证逻辑按每道题独立执行。
