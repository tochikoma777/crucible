# 步骤 3 · 代码风险清单（M9）

> 只读体检，不就地重构。每条已核对 `文件:行号` 原文。优先级 P1（建议本阶段文档说明或后续授权修复）/ P2（backlog）。无 P0。

## P1

| # | 位置 | 现象 | 影响 | 建议 |
|---|---|---|---|---|
| R1 | `api/report.py:99-102` | `build_dispersion` 对损坏 / 不可读 `m2_matrix.json` 静默 `continue` | 采集事故的「读失败」被当成「无数据」，离散度报告 silently 少组 | 累计 skipped 文件数并在报告输出，不静默 |
| R2 | `backends/llmcompressor.py:239-244` | `reset_session()` 失败被 `except Exception: pass` 吞掉 | evaluate 阶段可能与残留 CUDA 状态争显存，表现为无日志 OOM（M5 7B RTN OOM 类问题更难定位） | 至少 warning 日志，失败可见 |
| R3 | `scripts/m8_cloud.sh:60,98,103,200-205` | SSH 上传 / 下载零自动化测试；`StrictHostKeyChecking=accept-new` 首次不校指纹；`/root/miniconda3/bin/python3` 硬编码（:44-45） | 付费 GPU 阶段失败代价高；首次连接存在中间人风险；换实例路径不同需靠 `M8_PYTHON` 覆盖 | 固定 known_hosts 指纹、加 shell 模拟测试；路径已可被 `M8_PYTHON` 覆盖，文档写明 |

## P2

| # | 位置 | 现象 | 影响 | 建议 |
|---|---|---|---|---|
| R4 | `ci/m1_qwen_w4a16.py:70-71`、`ci/m2_methods.py:82-83`、`backends/llmcompressor.py:262-263`、`core/hashing.py:168-171` | 宽 `except` 静默吞版本探测，env digest 缺字段而 Run 仍成功 | 可复现性元数据缺失但无提示 | 记录缺失字段到 provenance 或日志 |
| R5 | `api/contract.py:19` | 占位告警仍写「待 M4/M5 采集」 | M7 已有 36 层真值，回退 mock 时该文案误导 UI（步骤 1 已实测发现） | 改为「待真值采集」等中性表述 |
| R6 | `api/app.py:21` | FastAPI `version="0.4.0"` 与 tag `v0.9.0` 漂移 | API 元信息与交付版本不一致 | 下个代码里程碑同步版本；纯文档阶段不动 tag |
| R7 | `api/app.py:22-27` | CORS `allow_origins=["*"]`、GET 无鉴权 | 任意站点可浏览器跨域读本地全量 Run 数据 | 本地工具可接受；若开放网络部署则限制来源 |
| R8 | `web/src/main.js:4` | `http://localhost:8000` 硬编码（可被 `window.CRUCIBLE_API` 覆盖） | 换端口 / 部署需注入覆盖 | 已有覆盖机制，文档写明即可 |
| R9 | `web/__init__.py:1` | 注释「placeholder until M3」过期 | 误导维护者 | 更新注释 |
| R10 | 测试覆盖 | `eval/worker.py`、`eval/gguf_worker.py`、`ci/m2_methods.py`（phase/resume 状态串接）、`scripts/m8_cloud.sh`、`api/app.py`、`backends/llmcompressor.py` 无直接单测，多为间接覆盖 | 进程隔离续跑、付费脚本、版本探测回归无直接门禁 | 按风险补针对性单测（本阶段只列清单，不实现） |

## 核对通过的项（无需处理）

- 无硬编码密钥 / token / 口令 / 私钥；凭据只读 `M8_HOST` / `M8_PORT` / `M8_USER` / `M8_KEY` 等环境变量（步骤 1 grep 与 M8 脚本一致）。
- 层边界干净：`core/` 未 import `api/` / `web/`；`methods/` 无评测逻辑；`api/contract.py` 派生字段不写回 schema（步骤 1 不变量已实测：`quality.recovery` 无存储字段）。
- `--eval-dataset*` 经 `getattr` 读取，非死配置；argparse / env 均被消费。
- schema 封闭、canonical hash 幂等、失败 Run 保留、社区结果不进 RunStore —— 步骤 1 全部实测通过。
