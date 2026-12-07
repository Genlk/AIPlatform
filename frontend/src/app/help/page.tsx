import Link from "next/link";

export default function HelpPage() {
  return (
    <article className="mx-auto grid max-w-3xl gap-6 text-sm leading-6">
      <div>
        <h1 className="font-heading text-3xl tracking-tight">说明</h1>
        <p className="mt-2 text-muted-foreground">
          KMLOPS 是一个可以在笔记本或少量机器上跑起来的通用平台骨架。它不绑定具体业务、具体芯片工具链，也不要求数据湖。
        </p>
      </div>
      <Section title="本地怎么启动">
        <p>只有平台时，在仓库根目录执行 <code className="font-mono">docker compose up --build</code>，或在没有 Docker 时执行 <code className="font-mono">bash scripts/dev.sh</code>。</p>
        <p>要连上图像、视频标注和可选的纯文本标注，用 <code className="font-mono">bash scripts/up.sh</code>。它会拉取官方 CVAT Community，并启动 Label Studio 社区版镜像，不改两边的源码。只要平台时用 <code className="font-mono">WITH_LABEL_STUDIO=0</code>。</p>
        <p>
          网页是 <span className="font-mono">127.0.0.1:47123</span>，API 是 <span className="font-mono">127.0.0.1:47121</span>，图像标注默认是 <span className="font-mono">localhost:8080</span>，纯文本标注默认是 <span className="font-mono">localhost:8081</span>。网页和 API 请用同一个主机名。
        </p>
      </Section>
      <Section title="账号">
        <p>首次启动会建立默认工作区和管理员 admin，初始密码 changeme-admin。登录后在「账号」页修改。也可以在启动前设置 KMLOPS_ADMIN_USERNAME 和 KMLOPS_ADMIN_PASSWORD。已经创建过的管理员不会被覆盖，除非设置 KMLOPS_ADMIN_RESET=1 后再启动一次。</p>
        <p>角色有三种。管理员可以管账号、看审计、删除数据集。成员可以导入、训练、转换、创建标注任务。标注员可以浏览并打开标注链接，不能训练或删除。</p>
        <p>组织目录和单点登录留在 backend/app/auth/providers.py，用 KMLOPS_IDENTITY_PROVIDER 选择。本阶段只有 local。</p>
      </Section>
      <Section title="四层">
        <ol className="list-decimal space-y-1 pl-5">
          <li>数据集：图像是 COCO JSON 加可选折线；视频和文本共用同一套版本。文件放在本地或共享磁盘。</li>
          <li>任务目录：五种图像任务，视频的逐帧检测与跟踪、视频分类，文本分类和序列标注，以及页面的预处理、版面、文字和表达式。训练接口仍是数据版本、配置、框架和指标。</li>
          <li>训练适配器：框架可以替换。统一出口是 ONNX。</li>
          <li>芯片插件：吃 ONNX、校准数据和量化配置，吐出一个包。</li>
        </ol>
      </Section>
      <Section title="图像标注闭环">
        <p>打开一个图像数据集，创建标注任务。画框、多边形、掩码、关键点和折线都在 CVAT 里完成。平台用它的 REST 接口上传图片和类别。任务或作业完成后，官方回调会带上 X-Signature-256。平台导出 COCO 1.0 和关键点，折线从 Datumaro 或 CVAT XML 合并进 polyline，再冻结成不可变的新版本。</p>
        <p>回调没到时，用「手动导出并冻结」。没有启动 CVAT 时，可以「演练冻结」，它只是把当前标注抄成新版本，用来检查回写，不是另一套标注工具。</p>
        <p>本地回调地址是 http://api:47121/api/cvat/webhook，密钥是 KMLOPS_CVAT_WEBHOOK_SECRET。多台机器时把 KMLOPS_PUBLIC_API_URL 设成标注服务能够访问的 API 地址，KMLOPS_CVAT_URL 设成平台能够访问的 CVAT 地址，KMLOPS_CVAT_UI_URL 设成浏览器打开的地址。CVAT 的管理员账号默认是 cvat / cvat-local，由启动脚本创建。</p>
      </Section>
      <Section title="COCO 与折线">
        <p>
          导入时检查 images、annotations、categories 以及官方字段。折线是唯一扩展：标注对象上的 <code className="font-mono">polyline</code>，扁平点列，写法和多边形分割一样。不读这个字段的训练器可以忽略它。
        </p>
      </Section>
      <Section title="一次标注">
        <p>
          能从掩码、多边形、折线或关键点得到框。不能从框编造掩码或折线。任务视图里的虚线框表示这个框是派生的。分类默认取面积最大的实例类别。
        </p>
      </Section>
      <Section title="从示例到模型库">
        <p>
          打开<Link className="underline" href="/datasets">数据集</Link>里的示例，或在<Link className="underline" href="/training">训练</Link>页选择「图像分类」和 PyTorch。表单里的评估门禁可以改阈值。默认大约 4 个轮次，CPU 上很快结束。
        </p>
        <p>
          训练详情会记下数据集版本、任务、框架、超参和每轮指标，并用最后一轮自动评估。门禁未通过时不能导出。通过后点「导出 ONNX」，再到
          <Link className="underline" href="/convert">芯片转换</Link>选一个插件，最后在训练详情里登记 ONNX 或转换包。
          <Link className="underline" href="/registry">模型库</Link>里可以把当前版本回滚到更早的一版。
          <Link className="underline" href="/experiments">实验</Link>页能并排查看这些记录。
          <Link className="underline" href="/monitor">监控</Link>页汇总训练状态、门禁通过或失败，以及导出和登记事件。
        </p>
        <p className="text-muted-foreground">
          检测、分割、关键点和折线也能训练，但示例网络每张图片只学习一个主实例。投影结果仍然保留全部实例，方便换成完整训练器。
        </p>
      </Section>
      <Section title="增加训练适配器">
        <p>
          在 <code className="font-mono">backend/app/training/</code> 新增一个类，实现 <code className="font-mono">train(TrainContext) -&gt; TrainResult</code>，并把它放进 <code className="font-mono">registry.py</code> 的列表。必须写出能通过检查的 ONNX，不要返回假文件。外部框架那一项就是按这个接口留下的占位。
        </p>
      </Section>
      <Section title="页面识别">
        <p>页面数据集使用 kmlops.page.v1。矩形框和类别仍是 COCO 字段。pages 记页边四角和阴影，annotations 上的 role、reading_order、column_id 记版面，text、script、lang 记文字行，expressions 记公式、口算树或竖式。</p>
        <p>四类任务走原来的训练、门禁、ONNX 和芯片转换。预处理看页角和阴影，切题看角色、顺序和栏号，文字看字符错误率和词错误率，公式和竖式看结构。这些阈值是合成示例上的演示余量，可以改。识别分数不是批改质量。</p>
      </Section>
      <Section title="视频和文本">
        <p>视频导入一份 JSON 和视频文件。videos 记录文件和帧率，tracks 记录帧级框、折线和 track id，segments 记录片段分类。图像和视频标注送到 CVAT。训练读 frames/&lt;视频名&gt;/ 下的帧图；没有帧图且本机有 ffmpeg 时会抽帧。</p>
        <p>文本有两种。图像里的文字留在 COCO 标注的 text 字段，随图像走 CVAT，不进 Label Studio。纯文档可以导入 JSONL，也可以创建 Label Studio 任务。标注完成后平台拉回 labels 和 spans，冻结成新版本。名为 external 的适配器仍然拒绝，不会编造标注。</p>
        <p>视频任务是逐帧检测与跟踪、视频分类。文本任务是文本分类和序列标注。它们使用同一个 PyTorch 适配器，训练结束后同样经过门禁、ONNX、芯片转换和模型库。</p>
      </Section>
      <Section title="监控">
        <p>监控页读取训练任务的状态、门禁通过或失败，以及审计里的导出、登记和回滚。概览页也能看到这些数量。不另外安装 Prometheus 或 Grafana。</p>
      </Section>
      <Section title="增加芯片插件">
        <p>
          在 <code className="font-mono">backend/app/plugins/</code> 实现 <code className="font-mono">convert(ConvertContext) -&gt; ConvertResult</code>，在 <code className="font-mono">registry.py</code> 登记，或用环境变量 <code className="font-mono">KMLOPS_PLUGINS=模块:类名</code> 追加。通用运行时打包、动态 INT8、FP16 和静态 INT8 不依赖厂商工具。瑞芯微、晶晨、Jetson 和地平线插件会在目录里显示，但只有本机装了公开工具链才会真正转换。
        </p>
      </Section>
    </article>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="grid gap-2">
      <h2 className="font-heading text-xl">{title}</h2>
      {children}
    </section>
  );
}
