# VisionDAQ 阶段 3 · SevenSegLab 3D 混合训练

## 使用

启动 start.cmd，勾选「神经网络」和「二代」，再框选一行完整读数。想减少刷新期间的误读可加选「次帧确认」，代价是丢掉部分真实变化。所有选项在画框时写入通道，旧通道需重画。预览显示 CNN2。未勾选二代时仍用一代，未勾选网络时仍用原来的校准流程。视频提取沿用时间戳、拒读状态、曲线和 CSV。模型位于 out/gen2/reader.onnx，勿清空 out。

## 评测

沿用阶段 2 的固定单行框和 rec 旋转、test 拆行。实拍组有相邻帧，accepted 单列，参考读数是人工转录。所有实拍均未用于反向传播，但开发时已查看并据此调整方案。电子秤不参与梯度训练，参与比较选择，且五款仪表共用字形，因此也不能当成独立真实验收。

下表为逐字符串匹配数。网络模式和次帧确认列按匹配 / 误读 / 拒读计。原始输出只看单次识别，GUI 用三种留白、格式检查和最低分 0.95。

|开发组|一代原始|同留白纯 2D|二代原始|二代网络模式|加次帧确认|
|---|---|---|---|---|---|
|original 256|244|251|253|251 / 1 / 4|237 / 0 / 19|
|blind 79|69|67|70|58 / 1 / 20|42 / 0 / 37|
|accepted 24|24|24|24|20 / 0 / 4|14 / 0 / 10|
|tablet 12|0|2|2|0 / 0 / 12|0 / 0 / 12|
|3D scale 500|443|453|497|397 / 1 / 102|无时序|

网络模式仍把 rgb 3884 的 2.79 读成 2.74、sampleR 145 的 20.8 读成 20.9，电子秤索引 392 的 -.1775 读成 -1775。实拍 blind 原始输出仍有 5 个点位异常、3 个负号异常，与一代相同。次帧确认只对本次标注的实拍样本未见误读，不能保证部署表现。平板仍不适用。

## 数据和模型

- render3d.py 启动独立无界面 Edge，在本机调用 SevenSegLab/meter3d 的实际 drawLCD、render、annotation。生成 2500 张 360×216 JPEG 及投影标注，随机读数、方位、俯仰、旋转、缩放、光源、玻璃、灰尘、指纹。固定 mat 场景，关闭投影阴影。没有修改公开生成器。原图在 data/studio3/images，标注在 data/studio3/labels.jsonl。
- studio_data.py 可读取目录或原生 3D ZIP，略过 review 和不可用标签。取字符四角与点的外接框，保留斜拍。field、bench、climate、panel 各 500 张，三种边距形成 6000 个训练裁剪；scale 整机 500 张固定边距。train.png 和 scale.png 底边的橙点、绿点分别标记点和负号的横坐标，仅用于检查。
- 第一代权重继续训练 800 步，每步 72 张新 2D 和 24 张重采样 3D，共 57600 次 2D、19200 次 3D 展示。使用 CTC 及列级点、负号辅助损失；训练时模拟不同留白。导出只保留读数网络，261429 参数。亮色发光笔段在普通灰度下对比度损失超过一半时尝试用最大通道，见 line_reader.luminance。
- 最终权重 out/gen2/padded.pt，方案名 padded_led。gen2.pt 是未加留白的中间实验。第一代仍在 out/neural。两代 ONNX 均为 1047185 字节。二代 CPU 双线程三视图推理及解码的本次中位数 0.68 ms、P95 1.13 ms，不含图像预处理及视频解码。871 条的 ONNX 与 PyTorch 整串和拒读结果一致。22 项测试通过。
- out/gen2/comparison.csv 保留每条原始结果及拒读原因，metrics.json 按组及通道汇总，confirmed.json 记录次帧确认结果。control 是纯 2D 续训，mixed 加 25% 3D，gen2 再加辅助损失，low 和 padded 使用 6.25% 和 25% 3D 加留白，balanced 和 blend 是权重平均。后缀 _led 启用发光屏亮度处理。pad2d_led 与最终方案用相同留白和亮度处理，但没有 3D 数据及其辅助损失。未加留白的纯 2D 续训在 blind 也达到 70/79，不能把所有收益归给 3D。单次训练结果未做多种子显著性验证。

## 本机复现

在 VisionDAQ 目录执行。已有本地数据时可跳过渲染和裁剪。渲染依赖 Windows Edge 与 websocket-client，选择新的空目录。导入网页导出的 ZIP 可用多个文件路径代替数据目录，需同时提供训练设备和 scale。训练依赖第一代 .pt，评测依赖阶段 2 的实拍缓存及 CSV。重跑会更新本地实验输出。

~~~powershell
# 在仓库根目录运行。以下示例使用两个本地依赖目录，请按实际环境调整。
$deps=(Resolve-Path .venv/Lib/site-packages).Path
$ml=(Resolve-Path .venv-ml/Lib/site-packages).Path
python render3d.py data/studio3_new --count 2500
$env:PYTHONPATH=$deps
python studio_data.py data/studio3_new
$env:PYTHONPATH="$deps;$ml"
python train_gen2.py
python phase3.py
$env:PYTHONPATH="$ml;$deps"
python phase3.py --export padded_led
$env:PYTHONPATH=$deps
python -m unittest discover
~~~

下一阶段建议先用未参与开发的真实设备冻结评测，针对小数点、负号和过渡帧专门标注，再考虑自动定位和摄像头运动跟踪。原片和第三方资源仍仅供本地实验。
