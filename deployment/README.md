# 部署与判分

从仓库根目录操作，先按顶层 README 安装 `harness[deployment,serving]`，再复制并填写 `deployment/env.example`。

## 必需配置

| 变量 | 用途 |
|---|---|
| `ICHNIA_ROOT` | 本次评测的共享输出根目录 |
| `ICHNIA_WEIGHTS` | 本机可见的模型权重目录 |
| `ICHNIA_VARIANT_DIR` | 包含 suite.json 和 template.yaml 的变体目录 |
| `ICHNIA_LLM_ENDPOINT` | 摘要模型的 chat completions 端点 |
| `ICHNIA_SEARCH_ENDPOINT` | 接受 jina-search/jina-read genericCall 请求的网关 |
| `ICHNIA_SECRETS_DIR` | 凭据文件所在目录 |
| `ICHNIA_LLM_TOKEN_FILE` | 摘要服务凭据文件名或绝对路径 |
| `ICHNIA_SEARCH_TOKEN_FILE` | 搜索和阅读凭据文件名或绝对路径 |
| `ICHNIA_PACK_TOKEN_FILE` | pack 服务认证凭据文件 |

可选的 `ICHNIA_KEY_POOL_FILE` 指向 mode-0600 JSON 文件，内容为两份不同凭据组成的 `{"keys":[...]}`。配置该文件后搜索和阅读请求轮换使用两份凭据，省略时使用单个搜索凭据文件。

## 普通进程启动

```bash
set -a
source deployment/.env
set +a
export ICHNIA_VARIANT_DIR="$PWD/variants/incremental_state"
python3 deployment/serve_and_roll.py --node-rank 0
```

默认一个节点，每节点四个 TP=2 服务。设置 `ICHNIA_NODE_COUNT` 可指定固定节点总数，各节点使用相同值和独立编号，题目按全局 slot 静态分配。各节点都启动自己的 pack/helper，默认只监听 loopback。完整题目归档由不同节点的 `committed-packs/node-<rank>/` 分别持有。

端口配置为 `ICHNIA_GATEWAY_PORT_BASE`、`ICHNIA_MODEL_PORT_BASE`、`ICHNIA_HELPER_PORT`、`ICHNIA_PACK_PORT`。启动器、探测器和 worker 使用同一份 settings。`ICHNIA_WORK_DIR` 提供本地暂存根目录，运行 release 指纹也写入该目录。

启动链路为 `serve_and_roll → boot_ds → probe_ds → manager_ds → worker_ds`。管理器对所选变体验证逐轮检查点恢复后再扩大并发。

## 备用 chroot 启动

该路径需要 Linux 的 chroot/mount 权限，以及预先装好 Python、CUDA、vLLM 和依赖的 rootfs 压缩包。

```bash
export ICHNIA_ROOTFS_ARCHIVE='/absolute/path/to/rootfs.tar.gz'
export ICHNIA_ROOTFS_SHA256='<archive-sha256>'
export ICHNIA_WORK_DIR='/local/scratch/ichnia-runtime'
export ICHNIA_SHARED_MOUNT='/absolute/shared/mount'
python3 deployment/launch_node.py --node-rank 0
```

入口复制完整仓库到本地 runtime，映射仓库、工作目录和共享挂载中的配置路径，执行 CPU 预检后调用同一份 `serve_and_roll.py`。权重、运行输出和凭据路径需要位于这些可映射目录中。rootfs 的 `/usr/bin/python3` 需要满足项目 Python 版本要求。`activate_host.py` 提供同一主机入口的兼容名称，`autonomous_manager.py` 转发到当前 `manager_ds.py`。

## 当前运行的判分

```bash
export ICHNIA_JUDGE_ENDPOINT='https://your-provider.example/v1/chat/completions'
export ICHNIA_JUDGE_MODEL='your-judge-model'
export ICHNIA_JUDGE_TOKEN_FILE='/absolute/path/to/judge-token'
python3 deployment/judge/boot.py --prepare-only
python3 deployment/judge/boot.py
python3 deployment/judge/boot.py --report-only
```

判分入口读取当前 `ICHNIA_ROOT` 的归档，校验数据集、题目、模型、slot、文件 SHA 和最终答案身份。它要求本轮所有题目具有完成记录，按有效非空答案计算判分输入，并另外保存答案产出率。

逐题判分记录保存在共享目录 `ICHNIA_ROOT/judge/verdict-cache/`，本地缓存位于 `ICHNIA_WORK_DIR/judge-cache/`。归一化输入、覆盖率、有效协议和汇总保存在 `ICHNIA_ROOT/judge/` 下的内容寻址子目录，运行时会打印具体路径。更换判分模型或端点会产生独立协议哈希。`--report-only` 可利用已有记录重建统计。
