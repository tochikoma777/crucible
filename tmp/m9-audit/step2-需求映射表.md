# 步骤 2 · 需求 / 决策 → 实现映射表（M9）

> 来源：`docs/参考/原始需求.md` §一–§四（原文 + 已定决策清单 21 条）、`docs/决策台账.md` 当前有效决策速览 + 文末现行条目。
> 状态：`✅` 实现 / `⚠️` 部分 / `❌` 未达成 / `不做（已裁决）`。「已裁决不做」不等于「未达成」。证据路径均为本仓库现行文件。

## 2.1 原始需求（第一轮原文 §一 + 补充拍板 §二）

| 需求 | 实现 / 裁决 | 证据路径 | 状态 |
|---|---|---|---|
| (1) 主流成熟量化方案一键运行 | llmcompressor W4A16 RTN / GPTQ（g64/g128）/ AWQ（ASYM 两步）统一 CLI | `ci/m2_methods.py`、`backends/llmcompressor.py`、`README.md` §M2/§M4 | ✅ |
| (2) 方便扩展最新方案、持续迭代 | 三档插件接入（黑盒 / 整包 adapter / 组件组合）；一文件 + recipe + 冒烟 | `ci/plugin_template/example_adapter.py`、`methods/base.py`、`设计方案.md` §3.2、`README.md` §M4 | ✅ |
| (3) 测试 / 性能分析 / 比较，基于基准模型 | 四阶段流水线 + 统一协议矩阵 + 多 seed / 第二数据集离散度 + 7B 正式评测 | `runners/pipeline.py`、`eval/harness.py`、`ci/m2_methods.py`、`ci/tiny_model.py`、数据源手册 §8/§11/§13 | ✅ |
| (4) 丰富、美观、易操作可视化面板 | React + ECharts 四类图 + 点图下钻；优先级低于核心功能（2026-11-22 裁定） | `api/app.py`、`api/contract.py`、`web/src/`、`README.md` §M3/§M7、决策台账「界面（UI）口径」 | ✅（首版）· ⚠️ 交互体验需持续迭代 |
| (5) 测试私有量化方案（含(1)） | 白盒交代码接 L2、黑盒只交产物走 `prebuilt` / `gguf_llamacpp`；记录强制标注 `visibility` | `methods/base.py`、`backends/prebuilt.py`、`backends/gguf_llamacpp.py`、决策台账「白盒/黑盒分开支持」 | ✅ |
| 双基准（3B 验流程 / 7B 出结论） | 3B Qwen2.5-3B 全链路 CI；7B Qwen2.5-7B 正式评测；同协议、不混算 | 决策台账「双基准」、`ci/m2_methods.py`、数据源手册 §10/§13 | ✅ |
| CPU 路线 | GGUF 黑盒产物 + llama.cpp 统一评测；PPL 直调引擎动态库 | `backends/gguf_llamacpp.py`、`eval/llamacpp_engine.py`、`ci/m5_gguf.py`、决策台账「CPU 路线」 | ✅ |
| Qwen2.5-7B-Instruct、锁 commit | M5/M8 锁 `a09a35458c702b33eeacc393d103063234e8bc28`；3B 锁 `aa8e7253…` | 数据源手册 §10/§13、`core/records.py` FLOATING_REVISIONS | ✅ |
| 名称 Crucible / 许可证 Apache-2.0 | 已定 | `LICENSE`、`README.md` 头 | ✅ |
| 英文 README 收尾阶段建 | M5 已建，明确不产生新结论 | `README.en.md`、文档维护日志 §1 | ✅ |

## 2.2 决策台账「当前有效决策速览」逐条

| 决策主题 | 实现 / 裁决 | 证据路径 | 状态 |
|---|---|---|---|
| 定位：研究/算法开发实验台 | 核心资产 = 协议 / Run Record / 扩展契约，非某算法 | `设计方案.md` §1、`功能总览.md` §1 | ✅ |
| 核心缺口：四阶段可审计流水线 | quantize→validate→evaluate→compare + 失败保留 + 血缘 | `runners/pipeline.py`、`core/records.py`、`core/store.py` | ✅ |
| 扩展机制优先于内置方案数 | 插件模板 + 冒烟 + 门禁先于方案库 | `ci/plugin_template/`、`ci/recovery_gate.py` | ✅ |
| 插件三档 / 两步分解仅 L2 可选语义 | 黑盒 / 整包 adapter / Transform+Mitigation 三档 | `methods/base.py`、`设计方案.md` §3.2 | ✅（两步分解未单独实现，作为 recipe 组合语义由 llmcompressor 承接）· ⚠️ |
| 白盒 / 黑盒分开 + 可见性标注 | `visibility` 入 schema，图上可筛选 | `core/records.py`、`api/contract.py`、`web/src/charts.js` | ✅ |
| 面板 / UI：四类图 + 下钻，功能优先 | M3 四类图，M7 热力图读真值 | `web/src/charts.js`、`README.md` §M3 | ✅ |
| 3B 小基准型号锁定 | `aa8e7253…`，Research License，仅研究用 | 决策台账「3B 小基准型号」、数据源手册 §10 | ✅ |
| M1 RTN 结果口径 | 0.725 标为 RTN 负结果，非 W4A16 结论 | `README.md` §M1、决策台账同名条目 | ✅ |
| 验收报告八段 + 归档 | M1–M8 已归档（M0 未归档 ⚠️） | `docs/记录/验收报告/README.md` | ✅ / ⚠️ M0 |
| CPU 路线 GGUF 边界与 PPL 路径 | 黑盒产物接入，不自实现量化生产 | `backends/gguf_llamacpp.py`、`eval/llamacpp_engine.py`、决策台账「CPU 路线」 | ✅ |
| 文档体系 / 无 SSOT 只读 / 一致口径 | 由 Code Agent 全权维护，任务卡入仓 | `CODEBUDDY.md`、`docs/文档维护日志.md`、决策台账「Code Agent 全权维护与阶段隔离」 | ✅ |
| AWQ 纳入 M4，M2 不回头补 | M4 已实测 0.9219（ASYM，同协议 scheme 不同） | `ci/m2_methods.py`、`README.md` §M4、数据源手册 §9 | ✅ |
| 阶段收尾 `/end` + clear/init/start | 流程固化于命令文件 | `.codebuddy/commands/start.md`、`end.md`、`经验固化.md` E1/E2 | ✅ |
| 逐层 FP16↔量化重建误差 | 2026-11-29 裁决不做（M7 为 baseline-free 代理） | 决策台账、`README.md` §未覆盖、数据源手册 §12 | 不做（已裁决） |

## 2.3 任务卡点名单列的后续裁决落点

| 裁决 | 落点 | 证据路径 | 状态 |
|---|---|---|---|
| 双基准 | 3B 只验流程、7B 出结论；M8 3B 无 offload 对照分列 | 决策台账「双基准」、数据源手册 §13、`runs/m8-3b-noload/` | ✅ |
| UI 口径 | 界面优先级低于核心功能，但主要功能完成后要补充好用交互；否决的是「以界面为核心」 | 决策台账「界面（UI）口径」（2026-11-22 澄清）、`README.md` §M3 | ✅（M3 首版）· ⚠️ 好用交互仍 backlog |
| GGUF 边界 | 只做黑盒产物接入，不自实现量化生产；PPL 直调引擎 | 决策台账「CPU 路线」M5 边界、`CODEBUDDY.md` §1.2、`README.md` §M5 | ✅ |
| 无卡模式 | M8 准备阶段在无卡模式完成，GPU 只跑实测，凭据外置 | `scripts/m8_cloud.sh`、`经验固化.md` E4、`README.md` §M8 | ✅ |
| M8 为最终代码里程碑 | M9 只审查 / 定稿 / 结项，不产生新 tag，`v0.9.0` 不移动 | `docs/状态.md` 头、`任务卡-阶段十一-M9…md` 头、M8 验收报告修订说明 | ✅ |

## 2.4 映射结论

- 原始需求 5 条全部有对应实现，核心（一键量化 / 扩展 / 分析比较 / 面板 / 私有方案）✅。
- 已定决策清单功能项全部落地；两项 ⚠️：插件「两步分解」未作为独立组件语义实现（由 llmcompressor recipe 组合承接）、UI 好用交互仍属 backlog（首版四类图已交付）。
- 一项 ❌ 未归档：M0 验收报告（已知空态，非功能失败）。
- 三项「不做（已裁决）」：逐层 FP16↔量化重建误差、vLLM kernel、GGUF 量化生产——均按负责人裁决，不计为未达成。
- 无空项，状态与证据一一对应。
