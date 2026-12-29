# VisionDAQ · 七段屏合成器

纯程序绘制，支持按种子复现。使用 Python 3.12、NumPy 1.26.4 和 opencv-python-headless 4.11.0.86。运行时不需要 GPU、外部字体、仪表图片或模型文件。

## 直接看图

解压后在浏览器中打开 out/wild/index.html（极端组）或 out/synthetic/index.html（基础组）。保留相邻图片目录。极端组点击图片可以切换同一读数的清晰原图。编号链接打开 JPEG。样图和标注来自程序，没有来自实拍仪表的数据。

## 重新生成

在当前目录运行以下命令。指定不同输出目录可以保留已有样本，相同文件名会被覆盖。

```shell
python -m pip install numpy==1.26.4 opencv-python-headless==4.11.0.86
python synth.py --count 288 --seed 42
python wild.py --count 120 --seed 42
python wild.py --count 30 --mode wet --seed 73 --out out/water
python test_synth.py
python -m unittest test_wild
```

默认示例预览拼图由 synth_preview.py 和 wild_preview.py 生成，针对默认数量与输出目录。需要大量数据时可在循环中逐次调用 synth.render(index, seed) 获得 JPEG 字节和字典，或 wild.wild(index, seed) 获得极端图、清晰图及字典，避免一次性创建巨大网页。相同环境下固定 seed 和 id 可复现；指定单一模式时还要保留 mode。基础组前 12 个读数固定为格式示例。

## 数据语义

- labels.jsonl 每行对应一张图。target 是绘图时的设定字符串，保留前导零、小数点及符号。建议直接读 JSON，表格软件可能改变 CSV 里的数字格式。
- expected 表示计划用于识别的参考文本。刷新过渡与全部极端图均为 null，不应自动把 target 当作可见真值。基础组也可能因低分辨率而不易辨认。
- 基础组 refresh 的 previous 和 target 表示切换前后两种状态。极端组 blackout 直接模拟白屏，标为 reject，其他极端图统一标为 review，等待人工核验。
- polygons 是字符槽四角，含负号，不含小数点。dot 是小数点中心或 null。坐标单位是输出图像像素，原点在左上角。它们表示原始投影位置，遮挡后仍保留。波浪形字符只标四角，不拟合曲线。水滴造成的局部折射不会调整标注。
- 极端组 clean 指向正视的清晰配对图，带少量本底噪声。标注只对应受干扰图。layers 记录干扰组合，camera 给出三轴角度。
- 每组以 12 张为周期安排条件，极端组前 24 张演示单种主干扰，此后随机叠加第二种。可用 --mode 选择 oblique、window、crack、wet、wire、flare、rolling、bleed、curve、shake、sideways、blackout。
- 这是用于压力测试的视觉近似。单位和指示灯随机生成，不能据此推断真实硬件量程、液晶物理特性或拍摄条件的实际分布。
