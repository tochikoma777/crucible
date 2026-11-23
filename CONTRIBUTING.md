# 贡献指南

> **当前版本**：v0.2 · **对应 tag**：`v0.1.0` · **更新日期**：2026-11-23
> 给 Agent 的仓库规约在根目录 `CODEBUDDY.md`，本文只写人参与的路径。

## 环境

- Python ≥ 3.10，纯 CPU 即可；
- M0 无第三方运行时依赖，不需要虚拟环境；
- M1 起引入量化 / 评测依赖后，以 `docs/记录/数据源手册.md` 的实测版本为准。

## 运行与测试

```bash
# 冒烟：四阶段跑通并落 Run Record
python3 -m ci.tiny_model --workdir runs/smoke --seed 7 --samples 64

# 全部测试（28 个，M0 实测）
python3 -m unittest discover -s tests -t . -v

# 单个测试
python3 -m unittest tests.test_hashing.HashingTest.test_recipe_hash_ignores_key_order -v
```

## 门禁

- 测试全绿，且冒烟产出非空的 Run Record 与 compare 输出；
- 单测通过不能替代端到端证据；
- 失败 / 中断的 Run 必须保留；不得删除已有 Run Record；
- 命令、版本、指标只写实测结果；估算标 ⚠️ 并注明「推算，待实测」；
- CPU 与 GPU 效率口径分列，不混入同一张 Pareto 图。

## 提交规范

- 一个 commit 一类改动（骨架 / 功能 / 测试 / 文档分开）；
- 不使用 `git add -A`，按路径显式加入；
- 禁止 `git clean -fd`；删除文件前先列清单并取得确认；
- tag 只由代码里程碑触发，纯文档刷新不打新 tag；
- 代码、配置项、CLI 输出、Run Record 字段名用英文；说明文档用中文。

## 贡献一个方法

一个贡献 = 一个实现 `MethodAdapter` 的 Python 文件 + 一份 recipe + 一组冒烟测试：

```python
class MyMethod:
    name = "my-method"
    visibility = "whitebox"          # 或 "blackbox"
    backend = "custom"               # llmcompressor / gguf_llamacpp / prebuilt

    def describe(self, ctx): ...     # -> MethodMeta
    def produce(self, ctx): ...      # -> ArtifactRef
```

把产物写入 `ctx.workdir/artifacts/`，用 `methods.save_artifact` 得到内容寻址的 `ArtifactRef`；
黑盒方法不实现量化，直接返回已有产物的引用。评测层不区分白盒 / 黑盒。

## 文档分工

| 想回答的问题 | 去哪 |
|---|---|
| 系统怎么设计 | `docs/设计方案.md` |
| 流程、红线、验收口径 | `docs/执行手册.md` |
| 当前进度与下一步 | `docs/状态.md` |
| 为什么这么定 | `docs/决策台账.md` |
| 文档版本与 tag 对齐 | `docs/文档维护日志.md` |
