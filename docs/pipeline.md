# SCOPE 操作指南

研究问题是根据术前 MRI 和临床资料，估计肝细胞癌切除术后的总生存风险。术后 H&E 提供训练阶段的患者级参照。随访时间和死亡状态用于训练或独立评估。术前预测只读取影像和指定的术前变量。

本仓库提供训练、预测和评估代码。示例文件仅用于说明输入格式和测试流程，不含患者记录。正式训练需要获授权的模型实现、权重以及经审核的影像和随访数据。当前八中心回顾性研究纳入 2,780 例患者，并在一个内部测试队列（n = 388）和七个外部测试队列（n = 1,489）中评估 SCOPE。临床使用仍需前瞻性验证和干预研究。

## 1. 先验证软件环境

从仓库根目录运行以下 PowerShell 命令。使用已有环境时可跳过前两行。每次运行请指定一个新输出目录。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scope_os demo --out outputs/demo
.\.venv\Scripts\python.exe -m pytest -q
~~~

下文的 `scope-os` 代表激活环境后安装的命令，也可以直接写成 `.\.venv\Scripts\python.exe -m scope_os`。演示训练采用小型三维卷积网络。真实配置使用外部 MARS 接口，不会自动切换到演示网络。

## 2. 建立患者清单

先按患者划分开发集和独立评估集。患者编号须去标识化、跨中心唯一，建议使用中心前缀，并将带前导零的编号按文本保存。多次扫描、多张切片或多个病灶均不能造成同一患者跨组。原始资料留在受控目录，仓库中的 [CSV](../data/) 只示范格式。可将私有配置和清单放入 Git 忽略的 local 目录。

| 字段 | 约定 |
|---|---|
| patient_id | 患者级唯一编号，大小写不同仍按重复处理 |
| center | 中心标识，用于分中心报告 |
| split | train 用于拟合。val、test、external 分开用于评估 |
| os_months | 从肝切除到死亡或末次随访的月数，须大于 0 |
| death | 1 表示死亡，0 表示右删失。不得将复发或固定年份生死标签填在此处 |
| diameter_cm | 术前最大肿瘤直径，单位 cm |
| tumour_count | 术前肿瘤数，正整数。模型采用至少 2 个与 1 个的二分类变量 |
| afp_ng_ml | 术前 AFP 原值，单位 ng/mL，取自然对数。零值或低于检出限的记录须按预先约定处理 |
| albi_score | 连续 ALBI 评分，保留原始尺度及正负号。输入前须按研究方案由白蛋白和总胆红素计算 |
| T1WI、T2WI、DWI、AP、PVP、DP | 同一患者同一目标病灶的六个独立张量文件，模型按表中顺序读取 |
| he_slide_embeddings | 训练患者一张或多张 H&E 的全切片向量，路径以半角分号分隔。预测时省略整列 |

读取 CSV 时相对路径以该 CSV 所在目录为基准。配置中的相对路径以 YAML 所在目录为基准。合并清单使用绝对路径，换机后需重新合并。程序校验重复编号、重复张量路径、重复切片、配对关系及随访格式。不同文件名下的相同影像和不同编号下的同一患者仍需要单独核查。

## 3. 准备影像与病理

### A. 术前 MRI

已有六序列标准化裁剪时可直接使用。支持 NPY、NPZ 的 volume 字段及受信任的 PyTorch 张量。单个序列形状为 [D,H,W] 或 [1,D,H,W]。同一批次所有序列需使用一致的形状、体素方向和空间参照。

从原始 NIfTI 开始时，先取得经过核查的 PVP 期目标病灶二值掩膜。已有分割结果可跳过第一步。使用本地 nnU-Net v2 时，将 DATASET_ID 换成实际模型编号，并核对折数和配置。脚本需要环境中可运行的 nnUNetv2_predict 和对应的 nnUNet_results。

~~~bash
python scripts/run_tumor_segmentation.py --cases-csv local/segmentation_cases.csv --model-dir local/segmentor --dataset-id DATASET_ID --configuration 3d_fullres --fold 0 --output-dir outputs/segmentation --output-csv outputs/masks.csv
~~~

把审核后的二值掩膜路径按患者写入 [mri_cases.csv 的 mask_path 列](../data/mri_cases.example.csv)。多标签输出应先选定肿瘤标签，多灶病例需按研究方案选定目标病灶。空掩膜或多类别掩膜会报错。

~~~bash
python scripts/preprocess_mri.py --cases-csv local/mri_cases.csv --output-dir outputs/crops --output-csv local/images.csv
~~~

预处理先重采样，随后把其余五个序列刚性配准到 PVP，按同一掩膜中心裁剪。默认体素间距按 XYZ 方向为 1.5、1.5、3.0 mm，网络输入轴序为 ZYX，默认裁剪尺寸为 96 × 160 × 160。掩膜区域第 1 和第 99 百分位数用于强度截断，随后对截断后的整幅体数据做标准化。须对照实际 MARS 权重的方向、尺寸和强度要求核定参数，并人工复核配准质量。这里的裁剪尺寸与 nnU-Net 的分割训练块是两个独立参数。

### B. H&E 表征

复制 [scope.yaml](../configs/scope.yaml) 到 local/scope.yaml，填写授权的 Prov-GigaPath 和 MARS 源码及权重路径。H&E 输入清单只纳入训练患者，格式见 [slides.example.csv](../data/slides.example.csv)。有合规的全切片特征时可跳过提取。

~~~bash
python scripts/extract_gigapath_slide_embeddings.py --config local/scope.yaml --slides-csv local/slides.csv --output-dir outputs/he
scope-os manifest --mri local/images.csv --cohort local/cohort.csv --slides outputs/he/slide_embedding_manifest.csv --out local/patients.csv
~~~

提取脚本沿用 PAIR 的本地 gigapath.pipeline 接口，调用图块编码器和全切片编码器，读取 last_layer_embed。每张切片必须对应一个长度为 slide_dim 的向量。向量表至少含 patient_id、stain 和 embedding_path。训练时按患者以门控注意力汇聚多张切片，通过生存损失学习患者级表征，随后冻结病理网络。外部切片编码器和图块编码器的权重不在该步骤更新。

## 4. 训练与消融

MARS 工厂按 `包.模块:函数名` 解析，无参调用后须返回单序列 PyTorch 模块。每路输入形状为 [B,1,D,H,W]。支持 [B,F]、[B,N,F]、[B,C,D,H,W] 输出，也支持特征列表或含 features、embedding、last_hidden_state 的字典。各尺度池化并拼接后的单路宽度应等于 feature_dim。权重严格匹配。代码以同一份参数初始化六个可独立更新的编码器。

~~~bash
scope-os train --manifest local/patients.csv --config local/scope.yaml --alignment paired --device cuda --out outputs/paired
scope-os train --manifest local/patients.csv --config local/scope.yaml --alignment none --device cuda --out outputs/no_he
scope-os train --manifest local/patients.csv --config local/scope.yaml --alignment shuffled --device cuda --out outputs/mismatched
~~~

三次训练均使用同一训练集和 MRI 初始化。paired 使用同一患者的病理表征。none 跳过病理模型。shuffled 对训练集病理向量作固定随机错配，每位患者均匹配到其他患者。只需要 MRI 评分时可另加 `--mri-only`，该参数只控制是否拟合联合 Cox 模型。

六路特征拼接并投影为患者 MRI 表征，分出 OS 预测头和训练期对齐头。总目标为 Breslow 处理并列事件的 Cox 负部分对数似然加权叠加余弦距离的幂次项。默认对齐权重为 0.10，指数为 3，均为开发初始值。每个训练轮次先获得完整训练集的风险分数和损失梯度，再按相同顺序逐批回传。MRI 网络的 dropout 和批统计更新在两遍中都关闭。训练时不要加入两遍不一致的随机增强。

五变量 SCOPE-Clinical 对标准化 MRI 评分、最大径、多发性、ln(AFP) 和连续 ALBI 评分进行训练集标准化后拟合多变量 Cox 模型。研究报告中完整开发队列的线性预测式为 `0.053277 × 最大径(cm) + 0.642541 × 多发性(0/1) + 0.054159 × ln(AFP) + 0.603344 × ALBI + 1.066481 × 标准化MRI评分`。这些系数用于记录研究模型；重新训练时由输入开发队列重新估计，不写入固定常数。当前版本采用训练集内 MRI 预测值，存在乐观偏倚的可能。正式评估前应确定是否使用交叉拟合，并以独立队列评估泛化和校准。模型参数、评分分布和截点均不得用测试结局调整。

## 5. 术前预测和总生存评估

~~~bash
scope-os predict --manifest local/preoperative.csv --checkpoint outputs/paired/scope.pt --device cuda --out outputs/predictions.csv
scope-os evaluate --predictions outputs/predictions.csv --followup local/followup.csv --months 12 24 36 48 60 --min-controls 10 --out outputs/evaluation
~~~

预测清单见 [preoperative.example.csv](../data/preoperative.example.csv)，评估表见 [followup.example.csv](../data/followup.example.csv)。只提供 MRI 时，预测也应加 `--mri-only`。已有全队列清单时，预测和评估可分别通过 `--split test` 或 `--split external` 选取相同子集。换机后可用 `--mars-repo` 指定可信源码位置。请将 training.local.json 与 scope.pt 一并私密保存，以启用已见训练编号检查。散列编号仍属敏感资料。

- 两种输出均为相对风险的对数评分，数值越高对应模型估计风险越高。暂未估计基线生存函数，不能将评分换算成三年或五年绝对死亡概率。
- 两种模型分别以其训练评分中位数冻结截点。严格大于截点记为 high，其余记为 low。该默认规则需在实际分析前与方案核对。
- performance.csv 分模型、分中心列出人数、死亡数、Harrell C 和各时间点累积病例与动态对照的 IPCW AUC。删失分布在评估中心内用反向 Kaplan–Meier 估计。时间点无病例、有效对照少于 10 人或删失生存概率低于 0.05 时，默认报告 NA。
- km.csv 给出各组每个观察时刻的风险集人数、死亡数、删失数和 KM 生存估计，不含置信区间或显著性检验。

## 6. 正式运行前的复核

确认合法数据权限、中心划分、目标病灶选择、随访定义、体素方向、外部权重版本和训练设置。先用获授权的少量样本核查端到端接口及显存占用。演示数据和接口替身仅用于软件测试，不能替代真实数据上的训练与外部验证。私有清单、训练日志、权重及任何可回溯到患者的文件均不应提交到 Git。
