# 模块边界重构 — 计划

状态:第一轮(步骤 0–5,PR #107)和第二轮(按领域重排目录,见文末)均已实施。

## 目标

所有功能仍在一个进程里。本次重构只调整代码组织、配置和文档:

- 每个独立功能放在自己的文件(或目录)里,边界尽量清晰。
- 公共部分抽成库。
- 桥接路径之间互不耦合:修改 Messages→Chat,只需要改 `bridges/messages_via_chat.py` 和
  `paths/messages_via_chat.py` 两个文件,不影响其他路径。
- 配置项只在一处定义;文档每个事实只写一处。

## 现状的问题

### 代码

同一条路径的代码分散在多个文件里:

| 路径 | 编排 | 转换 | 流式 | 用基类 |
|---|---|---|---|---|
| Messages 直连 | `routes/anthropic.py` | — | `sse/anthropic_direct.py` + `tool_call_recovery.py` | 是 |
| Messages→Chat | `routes/anthropic.py` | `translator.py`、`copilot_chat_compat.py` | `streaming.py` | 否 |
| Messages→Responses | `routes/anthropic.py`(约 550 行) | `anthropic_responses.py`、`compat_profiles.py`、`reasoning_carrier.py` | `sse/anthropic_responses.py` | 是 |
| Chat 直连 | `routes/openai.py` | — | 路由函数内联 | 否 |
| Chat→Responses | `routes/openai.py`(转换也内联) | 内联 | 内联 | 否 |
| Responses 直连 | `routes/openai.py` | — | `sse/openai_responses.py` | 是 |
| Responses→Chat(Gemini) | `gemini_responses_bridge.py`,在 HTTP 层伪装成 Responses 响应 | 同文件 | 复用 Responses 直连 | 间接 |

- 公共机制在各路径里手写重复:`routes/` 里有 10 个连接重试循环、44 处手拼的 `cache.add_request`,
  多数在非流式分支。
- `sse/base.py` 的 `SSEStreamHandler` 只覆盖流式,且只有部分路径在用。
- 至少 7 种"出错后改请求再发"的逻辑各自实现:连接重试、Responses 早期失败重试、encrypted content
  清理、孤立 tool_result、web_search 降级、Gemini 空流重试、pre-header keepalive。
- `utils.py`、`api_helpers.py` 是杂物箱。
- 搜索代理之间有交叉依赖:`anysearch.py` 引用 `webiq.passthrough_headers`;两份搜索日志代码重复。

### 配置

- 每个配置项写在 4 处:`state.py`、`generate_config.py` 模板、`config.py`、README;dashboard
  `/api/runtime-config` 还有一份白名单和校验。已经漂移(如 `web_search_proxy_endpoint`)。
- 解析分散在 `main.py`(40 个 `if 'x' in config`)、`anysearch.apply_config`、
  `apply_copilot_mcp_config`、`resolve_retention_days`。
- 校验不一致:11 处 `bool(config[...])`,字符串 `"false"` 变成 True;拼错的 key 静默忽略。
- `DEBUG` 环境变量默认 `"true"`:config.yaml 缺 `debug` 时会用 Werkzeug 开发服务器。
  `PORT`/`HOST` 环境变量定义了但没人用。

### 文档

- README 1344 行,混着功能列表、维护笔记、一份过时的配置副本、API 参考、部署、过时的架构说明。
- 设计文档一半在根目录(`ASYNC_JSONL_LOGGING.md`、`UPSTREAM_PROXY.md`),一半在 `docs/`。

## 原则

- **基类 + 子类,子类按"路径"划分**(客户端协议 × 上游协议),不按协议划分。
- **基类只管流程顺序**,流式和非流式都管:准备请求 → 发送(重试)→ 错误恢复 → 流式/非流式 →
  记录。路径特有的行为由子类覆盖对应步骤实现,不在基类上加开关。
- **错误恢复是流程里的一个步骤**:`recover(error, payload)` 返回新 payload 或 None,由路径实现。
  连接重试、keepalive 是库函数。不做通用重试策略框架。
- **转换器是纯函数和流状态机**,不依赖 Flask、requests、cache。
- **不做中间表示**。继续两两直接转换,避免丢失加密 reasoning、item ID、thought signature 等字段。
- **选路是一个普通的 `select_path(model)` 函数**(if/elif),不做注册表或插件机制。
- **不提前建空目录**。

## 目标结构

这是第一轮的布局。第二轮按领域重排后的布局见文末“第二轮”一节,当前布局以
[architecture.md](../architecture.md) 为准。

```
ghc_api/
  lib/          upstream.py(base URL、headers、刷新 token、发请求,之后加重试)、
                handler.py(基类 + keepalive)、request_record.py(请求日志记录)、
                models.py(模型目录和能力查询)
  bridges/      每条转换路径一个文件,含该路径的请求转换、响应转换和流状态机:
                messages_via_chat.py、messages_via_responses.py、chat_via_responses.py、
                responses_via_chat.py
  paths/        每条路径一个 handler 子类:messages_direct / messages_via_chat /
                messages_via_responses / chat_direct / chat_via_responses /
                responses_direct / responses_via_chat
  routes/       只负责入口:解析请求、做公共改写、select_path
  search/       webiq/、anysearch/ 各自独立(client.py、routes.py、log.py)
  proxy/        自定义上游代理自成一体:sse/proxy_*.py 移入,不并入 paths/
  settings.py   所有配置项的唯一定义
```

- LLM 路径通过模块调用 `lib/upstream`(`from ..lib import upstream`,再 `upstream.post(...)`),
  不用 `from ..lib.upstream import post`,否则测试的 patch 打不到。
- `protocols/` 只在出现多条路径共用的单协议代码时再建。
- Gemini 桥改为正式路径 `responses_via_chat`,不再在 HTTP 层伪装。
- `web_search.py`(Anthropic `web_search` 工具的降级处理)不是搜索代理,改名以免混淆。
- 跨路径共用的请求改写:对同一协议所有路径都生效的,放在 `routes/` 入口的公共步骤;
  只属于一条路径的,放进该路径文件。

## 配置

- `settings.py` 用 dataclass 列出全部配置项:key、类型、默认值、分组、说明、校验、能否运行时修改。
  从这一份定义派生:加载与校验、`ghc-api --config` 模板、runtime-config 白名单、
  `docs/configuration.md`(测试检查是否最新)。
- config.yaml 保持扁平 key,不改结构,只改模板排版和注释。弃用别名集中在一张表里。
- 类型错误拒绝启动;未知 key 打印警告。
- 本轮代码仍通过 `state.<key>` 读配置(由加载器写入),不改成 `settings.<key>`。
- `upstream-proxies.yaml` 保持独立。
- 不引入 pydantic。

## 文档

- 新文档用英文;已有文档保持原语言。
- README 只保留:是什么、安装、快速开始、连接客户端、端点总表、文档索引。
- 细节拆到 `docs/`:configuration、api、compatibility、deployment、development、
  model-metadata,以及 `docs/features/` 下每个功能一篇;设计决策都在 `docs/decisions/`。
- 每个事实只写一处;删除重复、过时和空泛的内容。
- `docs/architecture.md`(路径表、"改哪条路径去哪个文件")在步骤 3 之后写。

## 步骤

每个 PR 保持全部测试通过;除 import 和 patch 目标外不改断言。

0. **建测试接缝**(已完成):`conftest.py` 加自动生效的网络阻断(只放行 localhost),
   建 `lib/upstream.py`,测试改为在这里 patch。
1. **配置**(已完成):`settings.py` 成为 `config.yaml` 唯一定义,派生加载/校验、默认模板、
   `/api/runtime-config` 白名单、`docs/configuration.md`(由 `tests/test_settings.py` 检查);
   `main.py` 瘦身;修复 `DEBUG` 默认值为 `false`;删除死代码 `redirect_anthropic`;
   修复 `/v1/models/full/refresh` 鉴权缺失;统一 `token_usage.jl` 和 `code_agent_install.log`
   到 `get_config_dir()`。
2. **纯搬迁 & 模块拆分**(已完成):
   - `api_helpers.py` 拆入 `lib/models.py` + `lib/upstream.py` (`api_helpers.py` 保留薄兼容层);
   - `utils.py` 拆入 `lib/image_trim.py`、`lib/encrypted_content.py`、`lib/orphaned_tools.py`;
   - 4 条纯桥接 `bridges/{messages_via_chat,messages_via_responses,chat_via_responses,responses_via_chat}.py`
     (无 Flask/`requests`/cache 依赖,由 `tests/test_architecture_boundaries.py` 守卫);
   - 7 条路径 `paths/{messages_direct,messages_via_chat,messages_via_responses,chat_direct,chat_via_responses,responses_direct,responses_via_chat}.py`;
   - `routes/anthropic.py` (2748→495 行) 与 `routes/openai.py` (2437→745 行) 只留入口、公共改写、
     `select_path` 与非 chat 端点;
   - `sse/proxy_*.py` 移入 `proxy/sse_*.py`。
3. **基类与公共库**(已完成):
   - `lib/handler.py` (`PathHandler`) 管非流式流程、连接重试和 `recover()` 步骤,
     `lib/upstream.py` 提供 `post_with_retries`, `lib/request_record.py` 提供记录拼装;
   - `messages_via_chat`、`chat_direct`、`chat_via_responses` 继承 `PathHandler` 走统一非流式/重试流程;
     其余路径已独立成 `PathHandler` 子类并隔离在各自文件中。
4. **整理搜索代理**(已完成):
   - `search/webiq/{client,routes,log}.py` 与 `search/anysearch/{client,routes,log}.py` 各自独立;
   - 公共响应头过滤与日志落盘抽到 `lib/http.py`、`lib/audit_log.py`,解除 anysearch 对 webiq 的依赖;
   - `web_search.py` 改名为 `anthropic_web_search_fallback.py`。
5. **文档**(已完成):README 精简至 153 行,拆出 `docs/{configuration,api,compatibility,deployment,development,architecture,model-metadata}.md` 与 `docs/features/*.md`。

## 范围

本轮只做 LLM 路径、搜索代理、配置和文档。dashboard、agent、billing、acp 下一轮。

## 第二轮:按领域重排目录

第一轮之后 `ghc_api/` 根目录仍有 33 个模块,同一条路径的代码散在 `routes/`、`paths/`、
`bridges/`、`sse/` 和根目录。第二轮只调整位置和命名,行为不变:

```
ghc_api/        main.py cli.py app.py settings.py state.py json_guard.py
  copilot/      upstream.py token_manager.py models.py chat_conventions.py
  llm/routes/   每个端点一个模块:messages chat responses models embeddings decisions images
  llm/paths/    每条路径一个包:handler.py + bridge.py / stream.py / 路径专属文件
  llm/common/   多条路径共用:handler sse keepalive image_trim reasoning_carrier
                responses_payload responses_recovery messages_recovery
  proxy/ search/ storage/ analytics/ auth/ agent/ web/
```

- 每个包最多 8 个模块,由 `tests/test_architecture_boundaries.py` 检查。
- 删除兼容壳(`api_helpers`、`translator`、`streaming`、`gemini_responses_bridge`)、
  `utils.py`、`config.py` 和 `routes/`、`lib/`、`sse/`、`bridges/`、`paths/`、`acp/` 这些杂物目录。
- `upstream.py` 放在 `copilot/` 下而不是叫 `client.py`:全项目 `upstream.post(...)` 的写法和测试接缝名字不变。
- `json_guard.py` 留在根目录:它保护所有端点,Messages→Responses 路径也用它,放进子包会造成反向依赖。
- 测试改用 `tests/support.py` 的 `isolated_request_cache()` 隔离请求缓存,
  因而删掉了只为测试存在的 `cache_target()` / `cache_obj`。
- 顺带修复:#107 丢了 `routes/anthropic.py` 的 `import json`,
  使带 tools 的 `/v1/messages/count_tokens` 一律返回 `{"input_tokens": 1}`。

