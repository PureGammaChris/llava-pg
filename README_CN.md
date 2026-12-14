# LLaVA PG

**由 PG 维护。** 本仓库将上游 LLaVA、LLaVA-NeXT 和 LLaVA-OneVision 接入本地图像、视频和多页文档工作流。主要加速路径使用华为昇腾、CANN 与 TorchNPU。模型、权重与研究仍归上游项目署名。

## DeepSeek V4.1 Flash 1214

[权重下载、昇腾部署前检查与图文对照](docs/DEEPSEEK_1214.md)涵盖 48 个分片的离线检查、性能与耗时的帕累托比较、电脑操作和自我改进评测。官方使用英伟达 GPU 与华为昇腾 950DT 联合训练。PG 尚未完成 1214 昇腾实卡验收。

如果 OneVision 对同一张发票的不同页面给出了不同金额，可用 [1214 单页复读](docs/DEEPSEEK_1214.md#复读有争议的文档字段)核对原图。程序会先验证原件和栅格图摘要，复读意见单独保存。多页结果可[离线汇入人工复核队列](docs/DEEPSEEK_1214.md#离线核对多页复读结果)，按字段查看分歧和缺页，最终决定由人工记录。

## 在华为昇腾卡上运行

在目标主机安装与设备匹配的驱动、固件、CANN、PyTorch、TorchNPU 和 torchvision。按[环境兼容与安装说明](docs/ASCEND_RUNTIME.md#install-on-ascend)选择版本。下面的命令假设环境已激活，且 OneVision 权重已复制到本地目录。

```bash
npu-smi info
python -m pip install -e './ascend[model,video]' -r pg_documents/requirements.txt
python -m pg_llava probe --device npu:0

python -m pg_llava infer --device npu:0 --offline \
  --model /models/onevision-0.5b --image ./page.png \
  --prompt '读取这张图片中可见的文件编号。'
```

多页扫描件使用[文档抽取 CLI](pg_document_workflow/README.md)。下面仍指定昇腾设备，并为整份文档只加载一次权重。

```bash
python -m pg_document_workflow extract --device npu:0 \
  --model /models/onevision-0.5b --pdf ./invoice.pdf \
  --field invoice_id --field amount --tables --output extraction.json
```

流程逐页记录字段、表格与来源。如果模型只在完整 JSON 外增加 Markdown 围栏，可显式传入 `--allow-json-fence`，其余校验继续执行。跨页发现多个不同值时，将冲突交给[人工复核](pg_document_review/README.md)。准备评测集时，可用[数据准备工具](pg_dataset/README.md)将媒体与参考答案分开保存。

选择 `npu:0` 时，设备初始化失败会终止运行。当前版本的公开权重实测来自 CPU，未记录 PG 昇腾实机精度或性能结果。
