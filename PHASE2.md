# VisionDAQ 阶段 2 · 神经网络单行识别

## 本地使用

运行 start.cmd。打开视频，勾选“神经网络 · 下次框选单行（实验）”，在原画面框住一行，包含全部数字、负号和点，四周留少量空白，排除单位和外壳。多行使用新增通道分别框选。选项在画框时写入通道，更改后需重新框选。竖向拍摄可以在框选前选逆时针 90°。段位置、位数和小数位参数只用于传统模式。核对预览后开始提取、回看、导出 CSV。传统模式仍默认开启，网络勾选后优先。

网络模式使用 out/neural/reader.onnx，CPU 推理。line_reader.py 使用三种留白，要求结果一致、格式为可选前负号和至多一个点、3 至 6 个数字、各字符峰值最低分至少 0.95。分数不是准确概率，CSV 的 margin 在网络通道表示网络分数。空输出保留 format、disagree、uncertain 等原因。次帧确认只影响提取，下一帧未得到相同读数或无下一帧时标记 unconfirmed，不补值。固定机位快速变化的有效读数也可能因此丢失。

## 开发集结果

下表为整串匹配 / 误读 / 拒读。已排除 ?。accepted 单列，不能合并。实拍参考来自截图转录，未与仪器同步。实拍未参与梯度训练，但已用于调试裁剪与模型方案，不代表独立泛化能力。

|分组|阶段 1|同框 CRNN|同框 SVTR|自训原始|网络模式|再加次帧确认|
|---|---|---|---|---|---|---|
|original|250/0/6|1/255/0|55/201/0|244/12/0|232/2/22|208/0/48|
|blind|24/0/55|33/46/0|35/44/0|69/10/0|42/0/37|29/0/50|
|tablet|0/0/12|5/7/0|8/4/0|0/12/0|0/0/12|0/0/12|
|accepted|24/0/0|0/24/0|0/24/0|24/0/0|12/0/12|9/0/15|

阶段 1 沿用旧框和校准流程。三种网络使用 phase2.py 中相同的逐通道固定人工框，rec 人工旋转，test 人工拆成两行。第一套单行框下，第一版跨设备匹配 34/79，增强版 58/79；检查后修正裁框截断和单位混入，增强版达到 69/79，其中 10 个错误涉及 5 个点位异常和 3 个符号异常，类别可重叠。不要把框选收益算成训练收益。coin 8974、rgb 3884 两次单帧高分错误见 out/neural/transitions.png，每行正中是待测帧，左右各三帧。参考值未改。

## 训练与复现

模型 261429 参数，输入 40×160 单通道，水平步长 4，输出 40 个时间步。使用 synth.py 的字符规则和读数分布，在 GPU 上直接生成有倾斜、鬼影、亮度变化、边缘干扰、噪声及模糊的七段图。未训练 SevenSegLab 3D 数据或外部数据集。第二轮 3000 步、每步 96 张，共 288000 个随机训练样本，固定合成验证 251/256。未用真实标签训练。最终 ONNX 1047185 字节，三视图 CPU 推理回放均值约 1.54 毫秒/行，不含视频解码。ONNX 首视图和 PyTorch 在全部 371 条记录的解码文本一致。

本机 PowerShell 在 VisionDAQ 目录执行。仅训练、导出及模型对照需要额外的 PyTorch 环境。下列训练与导出会替换本地实验模型，平时直接运行 start.cmd。

~~~powershell
# 在仓库根目录运行。以下示例使用两个本地依赖目录，请按实际环境调整。
$deps=(Resolve-Path .venv/Lib/site-packages).Path
$ml=(Resolve-Path .venv-ml/Lib/site-packages).Path
$env:PYTHONPATH="$deps;$ml"
python train_neural.py --steps 3000 --batch 96
$env:PYTHONPATH="$ml;$deps"
python neural.py
$env:PYTHONPATH="$deps;$ml"
python phase2.py --prepare
$env:PYTHONPATH=$deps
python -m unittest discover
~~~

对照依赖阶段 1 的 replay.csv、本地样片、Pillow 和原有 Anshin 模型。导出时 ML 环境优先以匹配 ml_dtypes 的 NumPy 2 ABI。最终 results.csv 的 after 是阶段 1，neural 是裸网络，guarded 是 GUI 网络，confirmed 是次帧确认。metrics.json 逐组和逐通道统计。历史输出 v1.csv 和 v2_first_boxes.csv 保留首套框。17 项测试通过。

## 后续

优先解决小数点与负号的独立定位、刷新帧拒读和单位干扰。下一轮冻结单行框，独立比较模型，另设从未调参的设备。整屏定位、自动旋转、多行检测和跨帧跟踪尚未实现。平板需要另测非七段文字。样片、截图及第三方权重不随项目发布。

经核对的资料包括 [CAD2DMD-SET 与 DMDBench](https://arxiv.org/abs/2508.21732) 和 [Mendeley 实拍电表数据](https://data.mendeley.com/datasets/fnn44p4mj8/1)。前者描述 3D 合成与 1000 张实拍验证，后者列出 169 张、CC0 1.0、采集时避免反光。未下载或训练这些资料。
