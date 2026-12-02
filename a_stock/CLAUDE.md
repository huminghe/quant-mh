# a_stock — CLAUDE.md

## 技术栈

- **数据源**：tushare（日线/财务/资金流）、akshare（免费补充数据）
- **交易接口**：待定（MiniQMT/XtQuant 或 XTP）
- **回测**：自实现 pandas/numpy 回测（vectorbt 因 LLVM 依赖冲突未装成，实际全部脚本走此方案）→ Qlib（因子积累后迁移）；期货用 vnpy 自带回测
- **部署**：本地 Mac 开发，实盘考虑云服务器（Linux 优先）
- **运行环境**：脚本一律用项目根目录 `venv/bin/python`（唯一同时装有 tushare+akshare）；`.venv` 缺 akshare，系统 python 缺 tushare
- **数据刷新**：回测脚本只读本地缓存，不会自动刷新。刷新需调用 `data/fetch_data.py` 的 `run_update(codes=...)`，会全量覆盖对应 ETF 缓存（431只约几分钟），执行前先与用户确认

## 交易限制

交易成本、T+1、涨跌停、回测验收标准详见 `.claude/rules/trading-standards.md`。

- 无公开交易所 API，只能通过券商客户端接口
- A 股个股不适合趋势策略（T+1/无法做空/散户主导/政策市），商品期货 CTA 才是正确载体
- 因子选股时需过滤 ST 股和上市不足 6 个月的新股

## 策略方向

**这张表是 A 股各策略线的总览入口，一句话状态+指向详情文档。IMPORTANT：每次某条策略线产出阶段性结论（新方向验证完成/候选通过或证伪/接入实盘等）后，必须回来同步对应这一行，不能只更新 research 文档或 memory——这是过去实际发生过的疏漏（第四十六轮候选进展写了 research 文档和 memory，忘了同步这里）。**

| 策略 | 仓位 | 接口 | 优先级 |
|------|------|------|--------|
| ETF 趋势轮动 | 30% | MiniQMT | 45只手工标的池模拟盘已暂停并放弃；**2026-11-30 回测地基修完并统一重跑：降级为"多资产动量 beta"**——PIT 池基线夏普 0.341/年化 7.10%/回撤 -36.2%，flow 与行业 cap=1 的夏普差 95% 区间都跨 0，基线对 PIT 池等权的 alpha t=1.06，DSR p=0.17；线上已退回 PIT 候选池+纯基线（flow 关闭），模拟盘未真实下单，旧配置四段按次日成交口径累计超额 -0.41pp（到 2026-12-01 结算）；**模拟盘结束条件（用户 2026-12-02 决定）：观察新配置 6 次信号到 2027-05，2027-06 首个交易日复盘后结束，只查按时/与回测一致/回撤不超 -30%，不看超额正负**，定时任务缺 token 不可用、每月手动运行（见 `docs/ETF轮动实盘_模拟盘记录.md`）；期货对冲因1手规模鸿沟不可行的结论不变（见 `docs/research_etf_rotation.md`"地基修复后统一口径重跑"） |
| 多资产 ETF 底仓（纯 beta） | - | MiniQMT | **2026-12-02 三个预设方案回测完成后搁置：用户决定暂时只做 A 股，债券/黄金/纳指先不考虑（搁置，不是证伪），未投入资金**——沪深300/十年国债/黄金/纳指，月度再平衡，2018-03~2026-11：等权夏普 0.833/年化 10.63%/回撤 -13.9%，逆波动 1.359/7.43%/-4.0%，风险平价与逆波动无法区分（不保留）；逆波动约七成是十年国债，相对等权的夏普优势在债券超额压到 0 后不显著；30% 轮动卫星仓没有改善底仓夏普（夏普差为负、区间跨 0），建议不超过 10%~20%；前瞻收益低于回测，不是 alpha（详见 `docs/research_multi_asset_base.md`） |
| 指数增强（多因子选股） | 30% | MiniQMT | 因子选股方向遇到较大困难；指数样本股调整效应（事件驱动）效应基本成立但资金贡献太小，**2026-11-30用户决定不做**；2026-11-30审计："alpha结构性稀缺"说得过强（只在沪深300/中证500月频只做多框架下测过），组合回测成本是项目标准的2.4倍；第五十二轮四类换源来源（海外机构研报/学术论文/博客社区/国内量化社区+交易所公告清单）全部重测，命中率0%，四类来源均已穷尽，换源调研暂无新待办方向，累计已排除52类以上（2026-10-14，详细进度见 memory 和 `docs/research_index_enhancement.md`）；**2026-12-02 roadmap 第 4 步中证1000 有界检验：SUE 前 20% 等权勉强通过预设标准（年化超额 +3.71%，t=2.11，区间 [+0.38%, +7.10%]），但超额集中在样本前半段、可执行的 Top50 无超额（t=0.12），不足以接入实盘；盈利稳定性未通过；用户 2026-12-02 决定：留作备选，不再投入**（见 `docs/research_index_enhancement.md`"roadmap 第 4 步"小节） |
| 商品期货 CTA | 30% | CTP + vnpy | 暂时不做（2026-11-30用户决定）；调研备忘见 `docs/status_overview.md` |
| 可转债双低 | - | MiniQMT | **2026-11-30 标准双低重测完成：可执行规格未通过，不接入实盘，现在不适合入场**——Top10/Top20 相对全市场等权的年化超额 +1.49%（t=0.29）/ +4.88%（t=1.35），样本外（2024-12 起）超额为负；宽版 Top20% 全样本超额显著（t=2.65）但样本外归零；全市场双低中位数在 98.8% 分位；宽版 Top20% 留作备选、现在不投入（用户 2026-11-30 决定）。原"已证伪"建立在公式多乘 100 上，已撤回（详见 `docs/research_convertible_bond.md`） |
| 期权备兑开仓 | - | 期权经营机构 | "ETF轮动增强层"设计已证伪（2026-10-19）：实盘持仓命中有期权标的比例仅5.6%，动量轮动与备兑开仓标的筛选目标结构性相悖；若要做须单开独立策略线（固定持有宽基ETF不参与轮动），暂不投入（详见 `docs/research_options_covered_call.md`） |
| 北向资金持仓跟随 | - | - | 已证伪，不接入实盘（2026-10-19）：行业配置变体无数据源；个股Top50变体赖以成立的日频持仓数据已被交易所永久停发（上证发〔2024〕106号，2024-08-19生效），当前仅季度快照，非数据商问题无替代渠道（详见 `docs/research_northbound_following.md`） |

## 数据约定

数据复权方式、字段名、前视偏差处理详见 `.claude/rules/trading-standards.md`。

## 研究日志

研究过程和结论按策略线拆分记录：ETF 轮动追加到 `docs/research_etf_rotation.md`，指数增强追加到 `docs/research_index_enhancement.md`，可转债追加到 `docs/research_convertible_bond.md`，期权备兑追加到 `docs/research_options_covered_call.md`，北向资金跟随追加到 `docs/research_northbound_following.md`，多资产 ETF 底仓追加到 `docs/research_multi_asset_base.md`；跨策略/跨项目通用内容留在 `docs/research.md`。格式规范参考 `crypto/docs/background/research_workflow.md`（数据范围/测试规模/参数选择理由/过拟合风险等要素）。

## 参考文档

- **四条策略线状态总览（查询入口）**：`docs/status_overview.md`
- **后续研究路线图（2026-11-30 审计后制定，跨会话执行）**：`docs/roadmap.md`
- 券商选型、数据源、交易接口：`docs/broker_and_cost.md`
- 跨策略通用的因子计算要点、回测工具选型：`docs/strategy_notes.md`
- ETF 轮动策略细节：`docs/ETF轮动调研.md`；调研日志：`docs/research_etf_rotation.md`；实盘/模拟盘表现记录：`docs/ETF轮动实盘_模拟盘记录.md`
- 多因子选股（指数增强）策略细节（含风险控制规则）：`docs/多因子选股调研.md`；调研日志：`docs/research_index_enhancement.md`
- 可转债双低策略调研（2026-11-30 重测完成，可执行规格未通过）：`docs/research_convertible_bond.md`
- 多资产 ETF 底仓调研（2026-12-02 回测完成后搁置）：`docs/research_multi_asset_base.md`
- 期权备兑开仓调研（增强层设计已证伪）：`docs/research_options_covered_call.md`
- 北向资金跟随调研（已证伪）：`docs/research_northbound_following.md`
- 跨策略/跨项目通用调研结论：`docs/research.md`
