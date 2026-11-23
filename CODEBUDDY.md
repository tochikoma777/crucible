# CODEBUDDY

> **文件名**：CODEBUDDY.md（固定，不带版本号）
> **当前版本**：v1.2 · **对应 tag**：`v0.1.0` · **生成日期**：2026-11-23（/end 必写下一阶段卡）
> **维护方**：Code Agent（全权负责本仓库代码与文档）
> **上游文档**：docs/设计方案.md · docs/执行手册.md · docs/文档维护日志.md · docs/决策台账.md
> **标注约定**：🔒 已定 · ⚠️ 待实测 · ❌ 已否决 · `—` 空态
> **本文档唯一回答的问题**：在这个仓库里干活要守什么

**地位**：本仓库内全部代码与文档均由 Code Agent 负责和维护，**不存在 SSOT 只读约束**。负责人只做关键决策与审核输出，不编写任务卡、不维护文档。给人看的安装与贡献规范见 CONTRIBUTING，本文不重复。

**开工入口 🔒**：每次 clear/init 后的新会话，负责人**只需输入 `/start`**（自定义命令，`.codebuddy/commands/start.md`），我会自动读 `docs/状态.md` → 本文件 → 当前任务卡并开工，**无需额外提示词**。若本文件被 `/init` 重新生成导致规约丢失，按 `docs/状态.md` 与 `docs/执行手册.md` 重建关键规约。**不得凭记忆假设任何状态**；文档与记忆冲突时以文档为准。

**首版局限**：M0 骨架已建立（Git 仓库、模块目录、`core` / `methods` / `runners`、CPU 冒烟与测试）；真实量化算法、GPU 路径、质量指标与 3B / 7B 基准尚未建立。**不得编造命令或实测数据**。

**协作模式 🔒（负责人 2026-11-22 重新裁定）**：
- **负责人（人）**：唯一决策者；只做关键决策、审核输出。
- **Code Agent**：全权维护代码和文档、编写任务卡、执行开发、跑测试、提交打 tag、输出验收报告。
- 任务卡由 Code Agent 按 `docs/执行手册.md` §7 骨架自行编写，落盘 `docs/任务卡/`（首次写卡时建目录），阶段完成后归档到 `tmp/` 待删。
- 每个阶段完成后，负责人先执行 `/end` 收尾，再执行 clear + init 进入下一阶段；上下文按阶段隔离，本阶段交付必须全部落盘或在会话输出完毕。
- 无 Chat 助手、无总控 / 子阶段对话、无 sha256 人工核对、无「F 类只读」。

---

## 0. 常用命令（M0 实测）🔒

要求 Python ≥ 3.10，零第三方运行时依赖，纯 CPU。全部从仓库根执行。

| 目的 | 命令 |
|---|---|
| 恢复状态并开工 | `/start`（`.codebuddy/commands/start.md`） |
| 阶段收尾 | `/end`（`.codebuddy/commands/end.md`） |
| 阶段切换 | `/end` → `/clear` → `/init` → `/start` |
| 跑全部测试 | `python3 -m unittest discover -s tests -t . -v` |
| 跑单个测试 | `python3 -m unittest tests.test_pipeline.PipelineTest.test_rerun_is_idempotent_for_the_artifact -v` |
| CPU 四阶段冒烟 | `python3 -m ci.tiny_model --workdir runs/smoke --seed 7 --samples 64` |
| 查冒烟记录条数 | `python3 -c "from core.store import RunStore; print(RunStore('runs/smoke/crucible.db').count())"` |

`-t .` 不可省略（`tests/` 按包导入）。无需安装步骤；`pyproject.toml` 仅供后续打包，M0 未验证安装流程；当前无 build / lint 命令。冒烟只验证接线，不产出质量指标。

## 1. 这个仓库是什么

Crucible，本地优先的 LLM 量化实验台。系统规格、契约、指标、模块结构看 `docs/设计方案.md`，本文不复述。

### 1.1 架构骨架（需读多个文件才能拼出的部分）

- **分层 → 目录**：L0 `env/` · L1 `registry/` · L2 `methods/` + `backends/` · L3 `runners/` · L4 `core/` · L5 `api/` + `web/` · L6 `ci/`。各层职责与「不负责」边界见 `设计方案.md` §2、§7。
- **唯一数据流**：`quantize → validate → evaluate → compare`。黑盒（`prebuilt` / `gguf_llamacpp`）跳过 quantize，validate / evaluate / compare 不跳；阶段失败仍必须写 Run Record（`status=failed` / `interrupted`），不删。
- **三个跨层契约**（英文名从第一行代码起固定）：`MethodAdapter`（白盒/黑盒收敛到同一个 `produce` 出口，幂等靠内容寻址）、`Recipe`（声明式，随产物写回元数据）、`RunRecord`（JSON schema 是前端唯一数据源，指标 `quality` / `efficiency` / `diagnostic` 分列不合并）。
- **贯穿全系统的验收口径**：任何对比结论都要能从图上的点下钻到那次 Run 的完整血缘（recipe → 环境 → 校准集 → seed → 指标 → 产物路径）；CPU 与 GPU 效率口径分列，不进同一张 Pareto 图。

---

## 2. 权威顺序与冲突

- 对 Code Agent：`任务卡 > CODEBUDDY > 执行手册 > 设计方案 > 决策台账 > 其他文档`，只用于范围、粒度与验收标准。
- **负责人当场决策 > 文档既有结论**；冲突时以负责人决策为准，并同步更新相关文档。
- 文档之间互斥、任务卡与代码现状冲突：**停下** → 输出冲突报告（引双方原文 + 你的倾向） → **等负责人裁决**；不得自行取舍，不得用低优先级覆盖高优先级。**高优先级不等于正确**。
- 补漏不算冲突：高优先级文档没说、低优先级文档有规定 → 按低优先级执行，并在验收报告注明引用来源。

---

## 3. 红线（条文以 `docs/执行手册.md` §4 为准）

本文只列主题，不复制条文。

- 协作：交付必给文件；删除先列清单等确认；一次只做一件事；**Agent 有异议可直接提**。
- 数据与证据：实测优先，估算不冒充实测；真实运行证据非空；断言不打在注释 / 说明文字；时间驱动逻辑不只测当天；失败与中断的 Run 保留、`model_revision` 锁 commit、CPU / GPU 效率口径分列。
- 每阶段完成即停下，等负责人 `/end` 收尾与 clear/init；不自行开始下一阶段。

---

## 4. 模块地图与「改哪跑什么」

模块结构以 `docs/设计方案.md` §7 为准。命令见 §0；下表只给测试范围。

| 改动模块 | 必须覆盖的测试范围 |
|---|---|
| `core/` · Run Record · RunStore | schema 校验、`config_hash` 稳定性、失败 / 中断运行保留、重跑一致性 |
| `methods/` · `backends/` | `MethodAdapter` 契约、三档接入（黑盒不执行算法）、recipe 编译、组件组合语义 |
| `runners/` | 四阶段编排；黑盒跳过 quantize；阶段失败仍写 Run Record |
| `eval/` | 指标采集口径、按 `execution.backend` 分列、恢复率计算 |
| `registry/` · `env/` | 内容寻址缓存与 LRU 清理、硬件探测、VRAM 预算估算 |
| `api/` · `web/` | Run Record JSON 契约、四类图用 mock 数据可渲染、点图下钻 |
| `ci/` | 插件模板冒烟、恢复率门禁、小基准回归 |
| 文档 / 配置 | 引用完整性；重命名后旧名 grep 为 0 |

---

## 5. 每阶段收尾（/end）

负责人输入 `/end` 后，严格按 `.codebuddy/commands/end.md` 执行；不再临时拼收尾步骤。

```
复跑测试 + 冒烟 → 校验 DoD / tag / git 干净
→ 刷新文档（CODEBUDDY / README / CHANGELOG / 文档维护日志 / 状态；
   开发日志 / 数据源手册 / 成本预算只有真实数据才建正文）
→ 写下一阶段任务卡（必写；已预写则校验不重写）
→ 将已完成 / 失效卡 `git mv` 归档到 `tmp/`（删除仍需确认）
→ 输出验收报告八段 + 收尾清单 → 停下
```

- `tag` 只由代码里程碑触发；纯文档阶段 tag 不变。文档刷新提交不产生新 tag。
- 收尾自检：真实运行证据非空且不是单测冒充；`⚠️` / `❌` 没被写成 `✅`；「没做到」与「做到了」分开写；**未开始下一阶段**。
- 验收报告八段按 `docs/执行手册.md` §6 口径，**在会话输出，不落成文件**；缺段视为未完成。

---

## 6. 文档体系

| 位置 | 内容 | 维护 |
|---|---|---|
| 根目录 | `CODEBUDDY.md`（本文件）· `README.md` · `CONTRIBUTING.md` · `CHANGELOG.md` | Code Agent |
| `docs/` 必读 | `状态.md`（开工第一必读）· `设计方案.md` · `执行手册.md` · `文档维护日志.md` · `决策台账.md` · `任务卡/` | Code Agent |
| `docs/` 参考 | `参考/原始需求.md` · `参考/协作规程.md` · `参考/输出规范.md` · `参考/经验库/全量.md` · `参考/经验库/执行版.md`（后两份按章节查，禁止全读） | Code Agent |
| `docs/` 占位 | `记录/数据源手册.md` · `记录/开发日志.md` · `记录/成本预算.md` · `记录/经验固化.md` · `记录/功能总览.md` | Code Agent |
| `tmp/` | 待删文档暂存；删除前必须列清单等负责人确认 | Code Agent |

---

## 7. 空态登记 ⚠️

| 项 | 值 |
|---|---|
| 代码 tag | `v0.1.0`（2026-11-23 产生） |
| 测试状态 | 28 个 unittest 全绿（M0 实测）；覆盖率未采集 ⚠️ |
| Agent 验收报告原文 | 阶段二 M0 八段报告已在会话输出（2026-11-23），按规约不落盘 |
| 本项目实测数据 | 仅 CPU 接线冒烟与测试结果；模型质量 / 效率实测 `—` |
