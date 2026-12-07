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
        <p>要连上图像和视频标注，用 <code className="font-mono">bash scripts/up.sh</code>。它会拉取官方 CVAT Community 的发布标签，和平台一起启动，不改 CVAT 源码。</p>
        <p>
          网页是 <span className="font-mono">127.0.0.1:47123</span>，API 是 <span className="font-mono">127.0.0.1:47121</span>，标注界面默认是 <span className="font-mono">localhost:8080</span>。网页和 API 请用同一个主机名。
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
          <li>任务目录：检测、分割、分类、关键点、折线检测。训练接口统一为数据版本、配置、框架入口和指标。这一阶段只训练图像。</li>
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
      <Section title="视频和文本">
        <p>视频导入一份 JSON 和视频文件。videos 记录文件和帧率，tracks 记录帧级框、折线和 track id，segments 记录片段分类。可以把视频数据集送到 CVAT。这一阶段不训练视频。</p>
        <p>文本有两种。图像里的文字可以留在 COCO 标注的 text 字段，随图像标注一起走。纯文档用 JSONL，每行有 id、text、labels 和 spans。图像文字也可以单独导入，并带上 image 和 bbox。</p>
        <p>
          外部文本标注器实现 backend/app/text_annotators 里的 create_task 和 pull，再登记到列表。现在的 external 会明确拒绝，并提示改为导入 JSONL。平台不编造文本标注。
        </p>
      </Section>
      <Section title="增加芯片插件">
        <p>
          在 <code className="font-mono">backend/app/plugins/</code> 实现 <code className="font-mono">convert(ConvertContext) -&gt; ConvertResult</code>，在 <code className="font-mono">registry.py</code> 登记。用 <code className="font-mono">config_schema</code> 描述表单字段。现有的通用运行时打包和动态 INT8 可以作为参照。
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
