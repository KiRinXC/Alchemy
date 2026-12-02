# autopaper

Alchemy 的自主科研工作区。研究负责人 Agent 在一个会话中组织调研、实现、实验与独立审阅，并通过文件保存进度。新增工作集中在本目录，复用 Alchemy 的环境与只读输入。

| 入口 | 用途 |
|---|---|
| [AGENTS.md](AGENTS.md) | 自主协作、写入范围和停止规则 |
| [program.md](program.md) | 科研目标、B 的合法输入、实验比较口径 |
| [state.md](state.md) | 当前状态、计算预算、下一步和恢复信息 |
| [research.md](research.md) | 七轮历史、后续机制实验、新 Lab02 与原始来源 |
| [src/](src/README.md) | 新方法及确需复用的实现 |
| [experiments/](experiments/README.md) | 按实验编号保存协议、入口、结果与权重 |

## 启动

在 Alchemy 根目录打开独立 VS Code 窗口：

```bash
code -n autopaper
```

使用已登录的 Codex 扩展，新建对话并启动 `/goal`。根目录与本目录的 `AGENTS.md` 共同生效。保持该工作区可用；不用另配推理服务或 API Key。

下面是**以本机最多 8 GPU 小时为例**的完整启动目标。预算只是示例，可在发送前更改；项目建立本身没有启动训练或授予这笔额度。

```text
/goal
作为 Alchemy/autopaper 的研究负责人，自主完成一个研究周期。
先读取 AGENTS.md、program.md、state.md 和 research.md，核实当前状态。

围绕合法可见微调状态如何弥补有限查询，自主选择研究问题，完成
必要的原始文献调研、机制推导、方法实现、实验及独立审阅。
参考已有正向证据与失败路线，但允许修改假设，不默认修补旧方法。
使用原生子 Agent 分工并自行汇总决策，不要求我在角色之间传话。

本轮允许使用现有本机 GPU，正式实验累计最多 8 GPU 小时，
单个 GPU 训练任务顺序执行，不使用付费云资源。将此预算写入 state.md。
所有新增内容放在 autopaper/；复用原始输入和环境，保持其余目录不变。

一项候选失败后继续判断下一步。在形成有证据的阶段结论、用完预算，
或遇到真正需要我决定的边界变化时结束。持续保存可恢复状态，
最终交付实际结果、代码入口、独立审阅意见和下一步判断。
```

## 恢复

在同一工作区继续原会话；新开会话时使用：

```text
/goal
读取 AGENTS.md、program.md、state.md 和有关实验记录，接续当前研究周期。
先核实运行中的任务及剩余预算，保留已有成果，继续执行尚未完成的下一步。
不要重跑已经完成的实验，不要重置本轮已用预算。
```

启动和子 Agent 能力采用 Codex 原生功能：[持续工作](https://learn.chatgpt.com/docs/long-running-work) · [子 Agent](https://learn.chatgpt.com/docs/agent-configuration/subagents) · [目录指令](https://learn.chatgpt.com/docs/agent-configuration/agents-md)。仓库科研工具见 [research-tools.md](../docs/research-tools.md)。
