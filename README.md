# KMLOPS

KMLOPS 是一个可以在笔记本或三到五台机器上跑起来的通用机器学习 / 深度学习平台骨架。它管图像、视频和文本数据集，按任务训练，把模型导出成 ONNX，再用插件转换成不同芯片能带走的包。

平台保持通用：没有具体公司、产品或业务场景。仓库里的示例是程序画出来的常见物体（人、自行车、汽车、狗、瓶子）。

## 它做什么

1. **数据集。** 图像的标注格式是 COCO JSON，折线写在可选的 `polyline` 字段。视频和文本共用同一套版本。文件放在本地磁盘（或一块共享卷）上。
2. **任务目录。** 五种图像任务，加上视频的逐帧检测与跟踪、视频分类，文本的分类和序列标注，以及页面的预处理、版面分析、印刷/手写识别、公式与表达式识别。训练入口统一为：数据版本、配置、框架、指标。
3. **训练适配器。** 框架可以替换。训练和部署的边界是 ONNX。
4. **芯片插件。** 输入 ONNX、校准数据和量化配置，输出一个压缩包。内置通用运行时包、动态 INT8、FP16 和带校准的静态 INT8。瑞芯微、晶晨、Jetson 和地平线插件只调用本机已经安装的公开工具链，仓库里不放 SDK。
5. **实验与模型库。** 每次训练记下数据集版本、任务、框架、超参、指标和产物。评估门禁通过后才能导出和登记，登记的版本可以回滚。

不使用数据湖、特征仓库或额外的版本管理系统。一块本地目录就够了。

## 架构

```text
网页 (47123)  →  API (47121)  →  SQLite + 本地目录
                      ↑
                 任务执行器
                      │
        数据集版本 → 按任务投影 → 训练适配器 → 指标
                                              │
                                         评估门禁
                                              │
                                    导出 ONNX → 芯片插件 → 模型库（可回滚）
```

| 目录 | 作用 |
| --- | --- |
| `backend/app/coco` | 校验 COCO，并按任务投影 |
| `backend/app/training` | 训练适配器。`pytorch` 可运行，`external` 是占位 |
| `backend/app/plugins` | 芯片转换插件。通用路径和厂商插件都在这里，额外插件用 `KMLOPS_PLUGINS` 追加 |
| `backend/app/text_annotators` | 文本标注器。`label_studio` 可用，`external` 会拒绝 |
| `sample_data/coco_mini` | 内置微型图像示例 |
| `sample_data/video_mini` | 内置微型视频示例，含帧图 |
| `sample_data/text_mini` | 内置微型文档示例 |
| `sample_data/page_mini` | 内置合成页面，含页边、版面、文字和表达式 |
| `data/` | 运行时数据，不提交到仓库 |

折线是唯一的格式扩展：标注对象上的 `polyline`，扁平点列，写法和 COCO 多边形一样。其余字段保持标准 COCO。不认识这个字段的训练器可以忽略它。

更丰富的几何可以派生更简单的几何，例如多边形、折线或关键点可以生成矩形框。只有框的标注不会被编造成掩码或折线。

## 用 Docker 启动

需要 Docker Compose。只启动平台：

```bash
docker compose up --build
```

平台和官方 CVAT Community 一起启动：

```bash
bash scripts/up.sh
```

`scripts/up.sh` 会把 CVAT 的发布标签克隆到 `third_party/cvat`（不提交、不改源码），创建名为 `kmlops` 的网络，再启动两边。默认标签是 `v2.28.0`，可以用环境变量 `CVAT_VERSION` 换。默认还会用 `deploy/label-studio.yml` 启动 Label Studio 社区版镜像，不改它的源码。不想启动时：

```bash
WITH_LABEL_STUDIO=0 bash scripts/up.sh
```

镜像名可以用 `LABEL_STUDIO_IMAGE` 换，默认 `heartexlabs/label-studio:1.13.1`。

- 网页：<http://127.0.0.1:47123>
- API 文档：<http://127.0.0.1:47121/docs>
- 图像和视频标注：<http://localhost:8080>
- 纯文本标注：<http://localhost:8081>

第一次构建会下载 PyTorch CPU 包，镜像比较大。CVAT 还会拉它自己的镜像。`api` 提供接口并在首次启动时导入示例数据集，`worker` 执行训练和转换，`web` 是网页。三者共用一块名为 `kmlops-data` 的卷。

浏览器访问的是本机 API 地址 `http://127.0.0.1:47121`。网页和 API 使用同一个主机名，例如都用 `127.0.0.1`。登录 cookie 记在 API 的主机上，页面主机名要和它一致。如果网页和 API 不在同一台机器上，构建网页时改 `NEXT_PUBLIC_API_BASE`，并把它写进 `KMLOPS_WEB_ORIGINS`。

停止平台：

```bash
docker compose down
```

停止标注服务时，在 `third_party/cvat` 里执行 `docker compose down`。停止文本标注：

```bash
docker compose -f deploy/label-studio.yml down
```

## 登录

首次启动会创建默认工作区和管理员：

- 用户名 `admin`
- 密码 `changeme-admin`

登录后在「账号」页修改。启动前也可以设置 `KMLOPS_ADMIN_USERNAME` 和 `KMLOPS_ADMIN_PASSWORD`。已经存在的管理员不会被重置，除非再设 `KMLOPS_ADMIN_RESET=1` 启动一次。

角色：

| 角色 | 能做的事 |
| --- | --- |
| 管理员 | 账号、审计、删除数据集，以及成员能做的事 |
| 成员 | 导入、训练、转换、创建标注任务并冻结版本 |
| 标注员 | 浏览数据集，打开标注链接 |

组织目录和单点登录还没接。入口在 `backend/app/auth/providers.py`，用 `KMLOPS_IDENTITY_PROVIDER` 选择，本阶段只有 `local`。

## 标注服务

平台不自带画框界面，使用官方 CVAT Community 的 REST 接口和回调。

| 变量 | 作用 |
| --- | --- |
| `KMLOPS_CVAT_URL` | 平台访问 CVAT 的地址。Compose 里是 `http://cvat_server:8080` |
| `KMLOPS_CVAT_UI_URL` | 浏览器打开任务的地址，默认 `http://localhost:8080` |
| `KMLOPS_CVAT_USERNAME` / `KMLOPS_CVAT_PASSWORD` | CVAT 账号。`scripts/up.sh` 创建 `cvat` / `cvat-local` |
| `KMLOPS_CVAT_WEBHOOK_SECRET` | 回调签名密钥。请求头是 `X-Signature-256: sha256=` 加上正文的 HMAC-SHA256 |
| `KMLOPS_PUBLIC_API_URL` | CVAT 能访问到的平台地址。本机 Compose 是 `http://api:47121` |
| `KMLOPS_CVAT_MODE` | `auto`、`live` 或 `simulate`。没有地址时自动变成演练 |

创建任务时，平台会建立 CVAT 项目和任务、上传图像或视频、同步类别。带关键点的类别建成 skeleton，其余类别用 `any`，这样可以画框、多边形、掩码和折线。每个类别带一个 `text` 属性，用来记图像里的文字。

完成后，CVAT 向 `/api/cvat/webhook` 发送 `update:job` 或 `update:task`。签名不对会拒绝。平台导出 COCO 1.0（框、多边形、掩码）和 COCO Keypoints。官方 COCO 不含折线，所以再导出 Datumaro 1.0，必要时用 CVAT XML，把折线写入 `polyline`。然后冻结一个新版本。回调没到时，在数据集页点「手动导出并冻结」。

多台机器时，让 CVAT 的 webhook 容器能访问 `KMLOPS_PUBLIC_API_URL`，平台容器能访问 `KMLOPS_CVAT_URL`。`deploy/cvat.override.yml` 把 CVAT 的服务接到同一个 `kmlops` 网络。不要假设 CVAT 企业版的单点登录。

没启动 CVAT 时，页面会提供「演练冻结」。它只是把当前版本抄成新版本，用来检查回写，不会打开绘图界面。

## 纯文本标注

图像和视频仍走 CVAT。图像里的文字留在 COCO 的可选 `text` 字段，或由 CVAT 的 `text` 属性回写，不送到文本标注器。

纯文档有两条路，可以并存：

- 直接导入 JSONL。每行 `id`、`text`、`labels`、`spans`（`start`、`end`、`label`）。
- 在数据集页创建 Label Studio 任务。平台调用 `backend/app/text_annotators` 里的 `create_task` 和 `pull`：建立项目、导入原文、注册回调。每篇文档都有标注后，向 `/api/label-studio/webhook` 拉回 `labels` 和 `spans`，冻结成同一个数据集的新版本。回调没到时点「手动导出并冻结」。

| 变量 | 作用 |
| --- | --- |
| `KMLOPS_LABEL_STUDIO_URL` | 平台访问 Label Studio 的地址。Compose 里是 `http://label-studio:8080` |
| `KMLOPS_LABEL_STUDIO_UI_URL` | 浏览器打开项目的地址，默认 `http://localhost:8081` |
| `KMLOPS_LABEL_STUDIO_USERNAME` / `KMLOPS_LABEL_STUDIO_PASSWORD` | 账号。镜像启动时创建 `labelstudio` / `labelstudio-local` |
| `KMLOPS_LABEL_STUDIO_TOKEN` | 可选。设置后不再用账号换令牌 |
| `KMLOPS_LABEL_STUDIO_WEBHOOK_SECRET` | 回调密钥。请求头是 `X-Kmlops-Token` |
| `KMLOPS_LABEL_STUDIO_MODE` | `auto`、`live` 或 `simulate`。没有地址时自动变成演练 |

没启动 Label Studio 时，页面提供「演练冻结」。它只是把当前文档抄成新版本，不会编造标注。`external` 这个适配器仍然直接拒绝，并提示改用 JSONL 或已登记的实现。

## 视频和文本

视频 JSON 包含 `videos`、`categories`、`tracks`、`segments`。`tracks.frames` 可以有 `bbox`、`polyline` 和帧号；跟踪编号放在 `track_id`。`segments` 用 `start_sec` 和 `end_sec` 表示片段分类。图像和视频标注仍可以送到 CVAT。

训练使用同一个 PyTorch 适配器：

- **逐帧检测与跟踪**：每帧一个主框（面积最大）加跟踪编号。输入仍是单帧 RGB，方便沿用 ONNX 和校准。
- **视频分类**：优先用片段的 `label`。没有片段时，用跟踪类别代表整段。示例网络把最多 4 帧取平均后再分类。
- **文本分类**：JSONL 的 `labels`，多个时取第一个。
- **序列标注**：JSONL 的 `spans`，按字符打标签。

帧图放在 `frames/<视频文件名>/000.png`。内置示例已经带上。自行导入的视频如果没有帧图，本机有 ffmpeg 时会抽帧，否则训练会说明缺什么。

文本和视频训练结束后走同一套门禁。通过后可以导出 ONNX，再做芯片转换，并登记到模型库。图像里的文字数据集不能单独训练。页面识别见下一节，复用这套入口，不另起训练或芯片流程。

内置示例：

- 数据集页的「示例短片」载入 `sample_data/video_mini`。
- 「示例短文」载入 `sample_data/text_mini`。

重新生成：

```bash
python scripts/generate_sample_media.py
```

## 页面识别

这一节只补四类识别和结构任务，材料用「教育场景的页面」来称呼。平台仍然是通用的：没有批改、教师审阅、成绩或作业流程。已有的检测、分割和检索也不因此变成教育产品。

| 任务 | 标注 | 门禁指标 |
| --- | --- | --- |
| 页面预处理 `page_preprocess` | `pages.quad` 为左上、右上、右下、左下 8 个数；`pages.shadow` 是可选的阴影多边形 | 页角误差、页面重叠、阴影重叠 |
| 版面分析与切题 `layout_analysis` | 标注上的 `role`、`reading_order`、`column_id`，可选 `parent_id` | 角色 F1、阅读顺序、栏号、区域重叠 |
| 印刷与手写识别 `script_recognition` | `text`、`script`（`printed` / `handwritten`）、`lang`（`zh` / `en` / `mixed`）和行框 | 字符错误率、词错误率、行框重叠 |
| 公式与表达式 `expression_recognition` | 公式：`tokens` + `latex`；口算：`expression` 树；竖式：`vertical` | 公式符号错误率、公式语法树、表达式结构 |

标注文件在 COCO 的 `images`、`annotations`、`categories` 之外增加 `pages` 和 `expressions`，顶层 `schema` 为 `kmlops.page.v1`。矩形框、类别编号仍按 COCO 写。不认识扩展字段的读取器可以忽略它们。普通图像导入如果遇到这个 schema，会拒绝并提示改走页面导入。

角色可以是 `question`、`answer`、`column`、`answer_sheet`、`figure`、`text_block`。阅读顺序是从 1 开始的整数，同一张图里的版面区域不能重复。`column_id` 是 0 到 7。`parent_id` 只表示区域之间的从属，本期不给层级单独设阈值。

文字行可以很长。英文和数字按连续字母数字成词，中文和其他符号各算一个词元，再算词错误率。示例网络每个页面输出 2 行、每行最多 8 个字符；参考文本更长时，多出来的字符会计入字符错误率。`cer_printed` 和 `cer_handwritten` 会写进指标，默认门禁不给它们单独设数字，需要时再加规则。

公式符号按语法树导出 LaTeX：分式是 `\frac{分子}{分母}`，乘号是 `\times`，空格不参与比较。口算必须能解析成表达式树，竖式必须是 `vert`、运算符、用 `#` 分开的数字组，最后一组是结果。`12+34=46` 这种整段字符串对不上竖式结构，即使字符一样也不算对。结构分只看树或竖式记录是否与标注一致，不看数值算得对不对。标注里可以存放算错的竖式，识别对了就算对。

默认阈值是内置合成样例、固定随机种子、12 个轮次上的演示余量，不是公开基准。工作区可以用 `PUT /api/gates/default` 修改；已经创建的训练仍用自己的快照。

版面：角色 F1 不低于 0.75，阅读顺序不低于 0.75，栏号不低于 0.75，区域重叠不低于 0.55，损失不高于 1.5。预处理：页角误差不高于 0.12，页面重叠不低于 0.7，阴影重叠不低于 0.45，损失不高于 1.5。文字：字符错误率不高于 0.15，词错误率不高于 0.25，行框重叠不低于 0.7，损失不高于 1.5。表达式：公式符号错误率不高于 0.15，公式结构不低于 0.75，表达式结构不低于 0.75，损失不高于 1.5。区域重叠是配对后的平均 IoU，不是检测 mAP。

示例网络是可替换的轻量占位，和原来的 PyTorch 适配器同一套 `TrainContext`。它按合成色板初始化：页角用四个色点做软定位，文字和公式符号按格子里的颜色取最近色，版面槽位按左右两半的颜色区分角色和栏号。合成字形是纯色块，手写和印刷使用同一色块，只靠 `script` 区分，不是真人笔迹。示例里的文本行框是整行区域，字形画在行内左侧。投影文件仍保留该任务的全部对象。没有接真实大模型权重，换真实页面时要换掉这个网络。

数据集页可以「导入页面」或「示例页面」。任务目录、训练、评估、导出 ONNX、芯片转换和模型库都用原来的页面，不另做业务控台。

重新生成示例：

```bash
python scripts/generate_sample_pages.py
```

本地检查：

```bash
cd backend && python -m pytest tests/test_period6.py
```

有意留到后面、本期不做的内容：作文评分、题目检索、口语评测，以及任何用教师接受率或错因标签代表批改质量、知识掌握度的指标。

## 不用 Docker 启动

```bash
bash scripts/dev.sh
```

脚本会创建虚拟环境、安装 PyTorch CPU 与后端依赖、安装前端依赖，然后同时启动 API 和网页。端口与上面相同。按 Ctrl+C 停止。

只跑测试：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements.txt
cd backend && python -m pytest
```

## 导入 COCO

网页「数据集 → 导入」支持三种方式：

- **内置示例**：直接载入 `sample_data/coco_mini`。
- **ZIP**：包内有一个包含 `images`、`annotations`、`categories` 的 JSON，以及 `file_name` 指向的图片。
- **JSON + 图片**：同时选择标注文件和图片文件。

也可以在某个数据集上「追加版本」。旧版本保留，训练时选择版本号。

示例里有意混放了几种几何：有的实例只有框，有的只有多边形，有的带 `polyline`，人的标注带有 COCO 人体关键点。打开数据集详情可以开关矩形框、分割、关键点和折线；「任务视图」里能看到派生框（虚线）和被丢掉的标注数量。

重新生成示例：

```bash
python scripts/generate_sample_coco.py
```

## 从示例训练到模型库

1. 打开网页中的示例数据集，确认能看到图片和折线。
2. 进入「训练」。数据集选示例，任务选 **图像分类**，框架选 **PyTorch**。
3. 表单下方是这次运行的评估门禁，默认比较最后一轮的任务指标和损失。提交前可以改比较符和阈值。默认 4 个轮次、边长 96。
4. 提交后打开训练详情。页面记录数据集版本、任务、框架、超参和每轮指标。训练结束时自动评估。
5. 门禁未通过时，「导出 ONNX」不可用，也不能下载、转换或登记。改阈值后点「重新评估」。
6. 通过后点「导出 ONNX」，再下载。文件会经过 ONNX 检查器。
7. 进入「芯片转换」，选择该产物。可以打成通用运行时包、做动态 INT8、转成 FP16，或用校准样本做静态 INT8。列表里只有已导出的 ONNX。没有图片时，静态 INT8 会按模型输入生成少量校准张量，并在日志里写明。
8. 回到训练详情，填写模型名称，登记 ONNX；转换完成后也可以登记芯片包。同名模型会增加版本，并把它设为当前版本。
9. 打开「模型库」，可以把当前版本回滚到更早的版本。历史文件仍可下载。「实验」页能并排查看各次运行。「监控」页汇总训练状态、门禁通过或失败、导出和登记事件，数据来自现有任务和审计，不另起观测系统。「概览」也能看到这些数量。审计页留下评估、导出、登记和回滚记录。

视频和文本可以按同样的顺序走一遍：数据集页载入示例短片或示例短文，到训练页选对应任务，在训练详情里评估、导出、登记，再到芯片转换和模型库。示例页面用边长 96、12 个轮次，任务选页面预处理、版面、文字或表达式。监控入口在侧栏。

检测、分割、关键点和折线也能用同一个 PyTorch 适配器训练，并各自使用对应的默认门禁。示例网络每张图片只监督一个主实例（面积最大，折线则取最长的一条）。任务投影文件仍保留全部实例，方便以后换成完整训练器。

默认门禁按内置示例留了余量，指标都看最后一轮。分类要求准确率不低于 0.15、损失不高于 12；检测要求框 IoU 不低于 0.1、损失不高于 12；分割要求掩码 IoU 不低于 0.02、损失不高于 20；关键点要求距离不高于 0.8、损失不高于 8；折线要求距离不高于 0.85、损失不高于 8。逐帧跟踪要求框 IoU 不低于 0.05、跟踪准确率不低于 0.2、损失不高于 20；视频分类和文本分类要求准确率不低于 0.2、损失不高于 12；序列标注要求片段 F1 不低于 0、损失不高于 20。页面四类任务的演示阈值写在上一节，同样只看最后一轮，也可以改。距离和 IoU 在 0 到 1 的归一化坐标上。工作区里的默认值可以用 `PUT /api/gates/default` 修改，已经创建的训练仍用自己的快照。

本地检查这条闭环：

```bash
cd backend && python -m pytest tests/test_registry.py tests/test_train.py tests/test_period2.py tests/test_period34.py tests/test_period6.py tests/test_vendor_plugins.py
```

占位框架「外部框架」会明确失败，不会写入假的 ONNX。

## 增加训练适配器

在 `backend/app/training/` 新建模块，实现与 `PyTorchAdapter` 相同的约定，然后登记到 `backend/app/training/registry.py` 的 `_ADAPTERS`。

```python
class MyAdapter:
    id = "my-framework"
    display_name = "我的框架"
    description = "一句话说明"
    supported_tasks = ["classification", "detection"]
    implemented = True

    def train(self, ctx: TrainContext) -> TrainResult:
        ctx.log("开始")
        # 读取 ctx.coco、ctx.images_dir、ctx.config
        # 把可通过 onnx.checker 的文件写到 ctx.work_dir / "model.onnx"
        return TrainResult(onnx_path=..., metrics={}, meta={...})
```

`TrainContext` 还提供 `report_metrics`、`should_cancel`。视频和文本训练时 `kind` 是 `video` 或 `text`，标注在 `document` 里，媒体目录仍是 `images_dir`。产物元数据建议写明输入布局和类别下标。

## 增加芯片插件

在 `backend/app/plugins/` 实现 `convert(ConvertContext) -> ConvertResult`，并登记到 `backend/app/plugins/registry.py` 的内置列表，或启动时设置：

```bash
KMLOPS_PLUGINS=my_package.my_module:MyPlugin
```

多个插件用逗号分隔，格式是 `模块:类名`。类要能无参构造。`config_schema.fields` 会变成网页上的表单。每个字段可以是 `number` 或 `select`。`select` 的选项可以是字符串，也可以是 `{value, label}`。`ConvertContext` 里有 ONNX 路径、训练时写下的 `meta`、校准数据目录和配置。把 `package.zip` 放到 `ctx.work_dir` 即可。现成的通用参照是 `generic_ort.py`、`dynamic_int8.py`、`fp16.py` 和 `static_int8.py`。

## 厂商芯片插件

芯片转换页按厂商列出插件。选好目标型号后，插件只在检测到官方工具时才把已导出的 ONNX 转成对应文件，并打成 zip。这个 zip 用训练详情里的「登记这个包」写入现有模型库。工具链缺失、目标型号不在官方列表里、或者当前机器不是目标板时，转换任务状态是失败，错误里写明缺什么和公开文档链接，不会假装成功。

仓库不包含这些工具的安装包。下面的环境变量都是可选的；不设置时，Python 类插件查看当前解释器，命令行工具查看 `PATH`。

| 插件 | 目标 | 产物 | 环境变量 | 公开文档 |
| --- | --- | --- | --- | --- |
| `rockchip_rknn2` | RK3588 系列（含 RK3588S，target 为 `rk3588`）、RK3576、RK3568、RK3566、RK3562、RV1103、RV1103B、RV1106、RV1106B、RV1126B、RK2118 | `.rknn` | `RKNN_TOOLKIT2_PYTHON` | https://github.com/airockchip/rknn-toolkit2 |
| `rockchip_rknn1` | RK3399Pro、RV1126、RV1109、RK1808 | `.rknn` | `RKNN_TOOLKIT_PYTHON` | https://github.com/airockchip/rknn-toolkit |
| `amlogic_amlnn` | A311D2（T7，ID `003`）、S905X5（ID `005`）、A311Y3（`007`）、C305X2（`008`）、A123X | `.adla` | `AMLNN_PYTHON` | https://github.com/Amlogic-NN/amlnn-toolkit |
| `amlogic_acuity` | A311D（`--kboard VIM3`）、S905D3（`--kboard VIM3L`） | `.nb` | `AML_NPU_SDK` 或 `AML_NPU_CONVERT` | https://github.com/khadas/aml_npu_sdk |
| `nvidia_jetson` | Jetson Nano、Orin Nano、Orin NX、AGX Orin，并选择 TensorRT 版本 | `.engine` | `TRTEXEC` | https://developer.nvidia.com/embedded/jetpack |
| `horizon_hb_mapper` | 旭日 X5（`bayes-e`）、X3（`bernoulli2`）、征程 J5（`bayes`） | `.bin` | `HB_MAPPER` | https://developer.d-robotics.cc/oe_x5_doc/ |

几点和官方文档有关的限制：

- RKNN-Toolkit2 与旧版 RKNN-Toolkit 不兼容，所以是两个插件、两个解释器。官方工具链还支持 RK1806，本次目标列表没有单列。
- RK2118 不走默认的 w8a8。插件在这个组合上直接拒绝。
- A123X 出现在 [amlnn-model-playground](https://github.com/Amlogic-NN/amlnn-model-playground) 的支持矩阵里，和 C305X2 同一组。`amlnn_toolkit` 的 platform 表只把 `008` 标成 C305X2，没有单独编号。选择 A123X 时仍传入 `PRODUCT_PID0XA008`，清单里会写明这一点。S905X5 的官方 ID `005` 同时标着 S905D5。
- 旧款 A311D、S905D3 不走 amlnn-toolkit。公开入口是 Khadas 整理的 `aml_npu_sdk`（Acuity）。S905D3 的 pegasus 流程不支持 int16，插件使用文档中的 `asymmetric_affine`。
- Jetson Nano 只对应 JetPack 4.6.x / TensorRT 8.2.1。Orin Nano、Orin NX、AGX Orin 可选 TensorRT 8.5.2（JetPack 5.1.x）或 10.3.0（JetPack 6.1 / 6.2.x）。`trtexec` 生成的 engine 绑在当前设备和这个 TensorRT 版本上。机器不是所选开发板，或读到的版本不一致时，不会写出 engine。
- `hb_mapper` 的 `skip` 校准是官方提供的随机数据路径，清单会标明这份 `.bin` 不能用来对精度。`default` 需要校准图片。`bernoulli2` 在文档里由 X/J3 系列共用，插件按 X3 提供这一项。

没有 SDK 时可以这样验证：

```bash
cd backend && python -m pytest tests/test_vendor_plugins.py
```

这些测试用假的工具链检查目标型号、缺工具时的错误，以及成功时 zip 里的 `manifest.json` 和产物文件名。它们不会调用真实编译器，也不能代替上板。装好工具后，在芯片转换页选择对应型号；INT8、amlnn 和旧版 Acuity 需要数据集里有校准图片。转换成功后，回到训练详情登记这个包。

## 许可

MIT，见 [LICENSE](LICENSE)。
