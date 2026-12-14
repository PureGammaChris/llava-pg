# DeepSeek V4.1 Flash 1214 与华为昇腾

由 PG 维护。此页适用于当前源码，使用 Python 3.10 或更高版本。独立的对照工具保留原有 LLaVA 流程。请先在仓库根目录执行下列命令。

## 选择运行方式

| 用途 | 模型与运行环境 |
| --- | --- |
| 原生推理 | [按原指南安装模型依赖](ASCEND_RUNTIME.md)，使用 TorchNPU 加载 OneVision |
| 本地对照 | 单独部署支持 `deepseek_v41` 和图文输入的推理服务。默认只请求 `127.0.0.1:8001`，不会自动切换云端 |
| 官方 API | 显式使用 `--hosted`。官方 `deepseek-flash` 随服务更新，2026-12-14 对应 1214，不能用它锁定历史版本 |

DeepSeek [更新日志](https://api-docs.deepseek.com/zh-cn/updates/)说明本次训练使用英伟达 GPU 与昇腾 950DT。PG 尚未在昇腾实卡上验证 1214 的算子、精度、显存占用或吞吐量。不要将此权重交给原生 LLaVA 加载器。部署时应确认推理引擎支持该架构、FP8 权重、视觉编码器和实际设备的并行方案。

## 获取权重并离线检查

[Hugging Face](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ModelScope](https://modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [官方推理参考](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/main/inference)

下载完整权重需要数百 GB 空间。只有自托管才需要下载。安装 Hugging Face CLI 后，可按下面的发布提交下载。使用 ModelScope 时，请在该平台独立记录版本，并将本地目录传给同一个检查命令。

```bash
python -m pip install -e ./ascend
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe --local-dir ./models/flash-1214
python -m pg_llava.deepseek check ./models/flash-1214
```

`check` 读取配置、对话模板、可选索引和 48 个原始分片的文件头，核对张量偏移和文件长度。它不执行模型代码，也不读取全部权重。相同布局的旧版本或等长数据损坏可能通过检查。请保留下载版本和发布方文件摘要，另行比对。转换过的权重需要用对应引擎检查。

## 用同一张图做对照

```bash
python -m pg_llava infer --device npu:0 --offline --model /models/onevision-0.5b --image page.png --prompt '只返回发票总额'
python -m pg_llava.deepseek infer --port 8001 --image page.png --prompt '只返回发票总额'
```

服务必须支持 `/v1/chat/completions` 并返回请求的模型名。服务使用自定义别名时加 `--served-model`。名称匹配只检查路由，权重版本需在服务端确认。单次请求接受一张不超过 8 MiB 的 PNG 或 JPEG。输出含模型名、单次请求耗时和回答。未正常结束的回答会报错。

仅在允许外发且已设置 `DEEPSEEK_API_KEY` 时使用下面的命令。它将提示词和选定的图片发送至官方付费服务。请使用脱敏样本。

```bash
python -m pg_llava.deepseek infer --hosted --image sample.png --prompt '只返回发票总额'
```

## 复读有争议的文档字段

在仓库根目录安装上面的源码包和 `pg_documents/requirements.txt` 中的依赖。先用 [OneVision 多页抽取](../pg_document_workflow/README.md)生成报告。假设发票总额在第 1 页和第 2 页有冲突，先看复核队列，再请本机的 1214 服务独立读取第 2 页。

```bash
python -m pg_document_review queue --report extraction.json --output review.json
python -m pg_document_review second-read --report extraction.json \
  --source invoice.pdf --page 2 --port 8001 --output page-2-second-read.json
```

`--page` 从 1 开始。PDF 传原件，多张图片按抽取时的顺序传对应的那一张原图。程序按报告中的 DPI 和资源限制重新渲染，核对原件与所选页 PNG 的 SHA-256。没有待复核字段、摘要不符或输出文件已存在时，不请求模型。

此子命令只访问 `127.0.0.1`，要求服务返回完整模型名 `deepseek-ai/DeepSeek-V4.1-Flash-1214`。请求包含整张所选页图像、页码、待复核字段名和抄录说明，提示词不附上次模型的答案。请确认该本机服务允许处理整页内容。

结果文件保留报告摘要、页码、复读值和该页的对照结果。比如 `match` 表示去除首尾空白并统一 Unicode NFC 后一致，`primary_unread` 表示原始抽取未读出字段区。即使金额一致，仍须回看原件，按[人工复核流程](../pg_document_review/README.md)另行填写决定。模型返回错误页码、多余字段或不完整答案时，命令退出码为 2，不写入新结果。

## 离线核对多页复读结果

若要核对同一份发票的第 1 页和第 2 页，复读时加 `--include-response`，在私有文件中保留校验过的原始回答。默认输出及旧版文件仅保留解析值和摘要，无法重放，需要重新复读。

```bash
python -m pg_document_review second-read --report extraction.json \
  --source invoice.pdf --page 1 --include-response --output read-1.json &&
python -m pg_document_review second-read --report extraction.json \
  --source invoice.pdf --page 2 --include-response --output read-2.json &&
python -m pg_document_review queue --report extraction.json \
  --second-read read-1.json --second-read read-2.json --output assisted-review.json
```

最后一条命令可以断网执行，无需原图或模型服务。它会核对报告原始字节的摘要、页码、栅格图标识、模型名和提示词摘要，重新解析保存的回答并逐字段比对。重复页面、跨报告引用、摘要不符或复读结果与保存的回答矛盾，都会让整个操作以退出码 2 结束，不生成队列。校验只能发现文件间的不一致，不能证明服务身份或权重来源。

在队列的 `second_reads.fields` 中按字段查看各页复读结果，`pages` 记录文件和回答摘要。只传一页也可以，`pages_without_second_read` 会列出未复读的页面，避免与已复读但返回空值的情况混淆。原始回答不会复制进队列，字段值仍需妥善保管。复读意见不改变原始候选值或人工决定模板。仅 1214 读出的新金额需要人工对照原件后填写 `correct`，不能直接 `accept`。

## 质量和耗时如何一起比较

[官方模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)给出的 Terminal-Bench 4.1 得分从 1017 的 39.2 提高到 1214 的 61.1，OSWorld V2.1 从 78.9 提高到 83.3。官方将等待时间的改善归因于并行调用工具。以上是上游评测。PG 对照时需要单独测量本地端到端时间。

固定样本、硬件、并发、预热、工具权限和评分规则。用独立评分器生成两份 JSON 数组，每项包含唯一任务编号、是否通过和端到端毫秒数。保留失败与超时，计入重试和工具等待。示例数据仅用于验证命令。

```bash
printf '%s\n' '[{"id":"page-1","passed":true,"elapsed_ms":900}]' > baseline.json
printf '%s\n' '[{"id":"page-1","passed":true,"elapsed_ms":750}]' > candidate.json
python -m pg_llava.deepseek compare baseline.json candidate.json
```

任务集合必须相同。通过数不减少、耗时中位数不增加，且至少一项严格改善时，`pareto_improvement` 为真。即使总体改善，也要逐个复核 `regressed_ids`。单次示例不能用于推断硬件性能。

## 电脑操作和递归自我改进

- [Computer Use](https://api-docs.deepseek.com/guides/computer_use/) 需要有权限的客户端执行动作并返回新截图。可先比较脱敏截图中的下一步建议，再在隔离桌面中测试多步任务，记录成功率和工具等待。此命令只返回文本，不执行点击、键盘输入或系统命令。
- 官方强调了编写训练算子和设计基础设施的能力。PG 的迭代建议是从开发集失败案例提出修订，人工审阅后重跑固定评测，再用保留集验收。多页文档可用[人工复核记录](../pg_document_review/README.md)追踪字段冲突和页码。推理不会自动修改模型权重或上线新版本。
