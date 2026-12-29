# Zentai Forge

在浏览器内按身体尺寸生成紧身衣白模，交给自己的纹理工具设计，再将设计映射到 11 个平面印花分区。项目使用 Vite、Preact、TypeScript 和 Three.js。运行网站不需要 Python、服务器端推理、AI 账户或 API 密钥。

## 本地运行

推荐 Node.js 24。开发和构建预览都固定使用 23741 端口，需分开启动。WebGPU 要求安全上下文，可使用 localhost 或 HTTPS。

```sh
npm ci
npm run dev
```

```sh
npm test
npm run build
npm run preview
```

## 操作

1. 在「量体建模」填写净尺寸，更多尺寸中可设置内腿长、颈围、四肢围度和脚长。可切换 cm / in。拖动旋转，双指缩放，双击复位。移动端轻点或上拉面板顶部把手展开。预览用的材质色不写入白模。
2. 下载标准 GLB。「导入设计」中有可复制的说明和 UV 模板。将模型、设计图交给支持原 UV 上色的外部工具。通用聊天或生图服务可能无法读写 GLB，也可能重建模型。也可轻点「试用哈士奇示例」直接查看 3D 模型与展开图。
3. 使用导出时的尺寸，导回带内嵌 PNG 或 JPEG 基础色贴图的单节点、单网格、单材质、未压缩 GLB。也可导入按同一模板绘制的 3:4 PNG、JPEG 或 WebP。建议 2400 × 3200，文件上限 48 MiB。平面照片需另行制作成 UV 贴图。导入图片时仍需在 3D 视图里检查方向、错位和接缝。
4. 「展开版图」可导出透明背景的 PNG、嵌入栅格图稿与矢量参考轮廓的 SVG，或 11 张分片 PNG 和像素坐标清单组成的 ZIP。显示参考轮廓的开关只控制预览。
5. 进入「版型对照」或访问 `/?view=pattern`。选择一片，模型同步显示所覆盖的区域。橙色线是待验证的配对边，不能用作车缝路径。
6. 进入「弹力实验」或访问 `/?view=simulation`。切换压强、拉伸、间隙或原 UV，轻点模型读取局部值。可调节实验条件并导出 JSON。静态受力解已假定缝合闭合，原 UV 可达性单独检验。参见[实验方法与结果](docs/elasticity.md)。

量体数值仅保存在当前浏览器的 localStorage 中。设计和导入文件仅在当前页面内存里处理，刷新前请自行下载。GLB 几何能反映体型，交付第三方前请留意其隐私条款。

标准白模的站姿已更新。原 ZF-Atlas-3 贴图可以直接沿用。旧站姿 GLB 的顶点位置不同，请改用其中的原 UV 贴图，或下载新版白模再上色。

## 哈士奇示例

从「导入设计」或「展开版图」选择示例，也可直接访问 `/?view=husky`。页面按需加载[无头 GLB](public/examples/husky/Husky.glb) 和[配套版图](public/examples/husky/pattern.png)。模型使用固定的 175 cm 人形，包含独立拉链和卷尾。主体沿用 11 片排位，修剪前后领口，按 8% 收踝候选线校正图案。可分别下载[主体缝线图](public/examples/husky/seams.png)和[尾巴拼片图](public/examples/husky/tail.png)。

示例使用预先展开的图稿，未验证实际压力、缝份或实物贴合度。原样下载的示例 GLB 可在 HTTPS 或 localhost 下重新导入。其他设计仍须遵循标准白模的网格和 UV。示例不会更改量体数据，版型对照和弹力实验仍按标准衣壳运行。

## 人体和衣壳

使用 [Google GNM Body v4.0](https://github.com/google/GNM/blob/main/gnm/shape/README_BODY.md) 的标准网格和线性形状基底。原始皮肤网格经过包覆、平滑和减面处理，得到含 23,502 个共享顶点和 47,000 个三角形的封闭衣壳。标准白模采用调整后的 A 姿。UV 切口会复制绘制顶点，位置和法线仍按焊接后的网格计算。

- 离线工具用 GNM 关节层级和蒙皮权重调整站姿。骨盆相对原姿势向后转 5.5°，脊柱和双腿联动，保持头、手、脚的朝向和两踝中点。关节位置随体型变化。角度记录在 [stance.py](tools/stance.py)，是用于展示的相对旋转，不能用来判断真人骨盆倾角。
- 离线工具将 GNM 的 352 维形状基底绑定到衣壳，用横截面周长及长度对形状系数的局部导数和骨骼协方差，计算正则化的线性拟合。将这一映射与形状基底相乘并量化成 15 组位移。浏览器只加载约 2.8 MiB 的衣壳与位移数据，不用下载完整模型权重。
- 浏览器用 WebGPU 计算着色器组合位移，重新测量围度，最多迭代五次。用 WebGPU 渲染，缺少支持时使用相同量化位移的本地计算和 WebGL 2。部位定位、截面与姿态有近似误差。尺寸极端或互相冲突时可能出现不自然的关节或局部穿插。测量残差不代表真人穿着误差。
- GLB 使用米，图稿使用像素。导入时检查网格、尺寸和 UV，允许顶点或三角形重排。直接使用固定 UV 取回贴图。此流程不支持任意模型的自动打版。

## 版型假设

参考图只用于估计轮廓和相对位置，原有装饰、人物和水印均未加入项目。图像左右的 L/R 编号只代表纸面左右。前身、手脚方向结合平铺正面推断。背面、掌片、拇指和足底尤其需要检查。

| 区域 | 暂定用途 | 主要依据与待确认处 |
| --- | --- | --- |
| M | 前头套、前颈、前身、双腿和脚面 | 胸中、两膝和脚背相对位置可对上。臀侧翼和裆底拼接仍不明 |
| A × 2 | 肩袖、手背和四指外侧 | 袖山至腕口的顺序一致。袖筒两侧外轮廓约 290 和 284 px |
| B × 2 | 脚底和后跟 | 长约 256 px，有足弓形收窄。需看足底 |
| C × 2 | 掌心与四指内侧 | 指端与 A 的四个凸起相对。实际指缝深度不明 |
| D × 2 | 暂作拇指补片 | 成衣有独立拇指。虎口开口和小片用途需翻面核对 |
| E × 2 | 后头套、后颈及后背 | 顶部弧约 158 px，与 M 头顶半弧约 163 px 接近。需看背中线 |

上述对比使用重描的外边，图中细内线可能是缝合线、裁切线或印花出血的边界。没有原始尺寸、缝份、对位刀口、布料经纬弹性、负松量或热转印缩率。导出结果用于设计核对，不能直接作为 1:1 生产纸样。改尺寸只改变三维衣壳，不对平面文件放码。

## 重建静态数据（维护者可选）

输入为 [GNM v4 官方权重](https://huggingface.co/google/gnm-v4/blob/8d61589a34a9d2edbaf29a36bf280421f3aab632/v4_0/gnm_body.npz)。在仓库根目录运行。已验证 Python 3.12、NumPy 2.3.5、SciPy 1.17.0、VTK 9.3.1 和 Matplotlib。使用固定版本有助于保持网格编号一致。模板变更可能导致旧 GLB 不兼容，需要同步更新模板版本。

```sh
mkdir -p /tmp/forge
python tools/shell.py /path/to/gnm_body.npz /tmp/forge/shell.npz
python tools/unwrap.py /tmp/forge/shell.npz /tmp/forge/coarse.bin
node tools/atlas.ts /tmp/forge/coarse.bin /tmp/forge/uv.bin
OPENBLAS_NUM_THREADS=1 python tools/pack.py /tmp/forge/coarse.bin /tmp/forge/uv.bin /tmp/forge/shell.bin
OPENBLAS_NUM_THREADS=1 python tools/identity.py /path/to/gnm_body.npz /tmp/forge/shell.bin /tmp/forge
cp /tmp/forge/garment.bin public/garment.bin
cp /tmp/forge/measurements.json src/engine/landmarks.json
npm test
```

重建时分别生成原 UV 参考网格和加宽臀部滤波范围的衣壳。将参考网格的髋侧顶点投影到新表面，保留原来的顶点编号、切口和 UV。临时网格在展开时收拢袖子，最后一步先恢复袖子，再将站姿变换同时应用于衣壳和形状基底。打包时检查 UV 绕序、边界交叉和轮廓采样点。三维网格只保留印花表面。通过 UV 映射实现的分区不代表实际车缝结构。

项目代码采用仓库的 MIT 许可。来自 Google GNM Body 的修改数据采用 [Apache 2.0](public/licenses/GNM.txt)，详见 [数据说明](public/licenses/NOTICE.txt)。
