# Reproducibility pilot · 25 repositories

**4 green (16%) · 19 yellow (76%) · 2 red (8%)**

Reviewed 15 December 2026 using the [traffic-light rubric](REPRODUCIBILITY.md). We selected five projects from each of five README sections to test the criteria across different workflows. This sample cannot estimate the distribution across the catalogue.

Each rating covers the named experiment at the linked revision. The review used repository documentation, file listings and selected code and configs. It did not include a full paper audit, downloading every input or rerunning experiments. **No result is independently verified.**

## What the colours reveal

- **7 of 19 yellow ratings involve external scoring.** Two use the LoveDA challenge and five use the [DOTA evaluation service](https://captain-whu.github.io/DOTA/evaluation.html). This explains why every detector here is yellow. All five target the same benchmark. A local validation score would need its own assessment.
- **12 other yellow ratings reflect gaps in the instructions or materials.** For example, GLNet has a dependency conflict, while SNUNet-CD warns that its standalone evaluator differs from the paper.
- **Both red ratings have specific blockers.** DCSA-Net supplies the architecture without an experiment pipeline. The original Kenya crop mask needs partner data. Neither rating measures model quality.

Keep a short reason beside each yellow or red light. For example, “Yellow · external scoring” tells a reader something different from “Yellow · missing split”. Keep the task visible for green ratings too, especially when the release supports fine-tuning.

## Assessments

Project links open the reviewed revision. Select the experiment for supporting evidence. **Unclear** means no explicit code licence was identified in the root licence files or README. The licence column records code terms only. See [reuse notes](#reuse-notes) for exceptions.

### Classification

| Project | Rating | Experiment | Evidence and remaining work | Code licence |
| --- | --- | --- | --- | --- |
| [SSTN](https://github.com/zilongzhong/SSTN/tree/1b377d9c1157d37c17c03ca17aaa3b655378d547) | 🟢 Green | [KSC, 200 samples](https://github.com/zilongzhong/SSTN/blob/1b377d9c1157d37c17c03ca17aaa3b655378d547/train_KSC.py) | The release bundles KSC imagery, labels and weights. The seeded script trains, reloads its checkpoint and calculates overall accuracy. The README reports 97.66%. | Unclear |
| [ISPRS_S2FL](https://github.com/danfenghong/ISPRS_S2FL/tree/7046f139f8d3204f51593e5945183fbd0d2a41eb) | 🟡 Yellow | [S2FL across three cities](https://github.com/danfenghong/ISPRS_S2FL/blob/7046f139f8d3204f51593e5945183fbd0d2a41eb/demo.m) | The MATLAB demo loads Houston contest masks and computes accuracy. Berlin and Augsburg need their own input mappings and settings. | [GPL-3.0](https://github.com/danfenghong/ISPRS_S2FL/blob/7046f139f8d3204f51593e5945183fbd0d2a41eb/README.md#L47) |
| [RSMamba](https://github.com/KyanChen/RSMamba/tree/3fa3056316f1412851e484384e9f206e0a11bf2b) | 🟢 Green | [Base on AID](https://github.com/KyanChen/RSMamba/blob/3fa3056316f1412851e484384e9f206e0a11bf2b/configs/rsmamba/rsmamba_aid_b.py) | The AID config uses supplied train and validation lists and defines the test loader. The guide links data and weights and gives installation, training and testing commands. | [Apache-2.0](https://github.com/KyanChen/RSMamba/blob/3fa3056316f1412851e484384e9f206e0a11bf2b/LICENSE) |
| [EmergencyNet](https://github.com/ckyrkou/EmergencyNet/tree/b9f65ab4d22df3b4098c6e941a70827fd4dc7038) | 🟡 Yellow | [ACFF on AIDER](https://github.com/ckyrkou/EmergencyNet/blob/b9f65ab4d22df3b4098c6e941a70827fd4dc7038/readme.md#L18-L25) | The generator handles splits, but the guide expects a class folder supplied by the reader. It describes a TF2 pipeline for models originally trained with TF1.8. | Unclear |
| [SAFF](https://github.com/zh-hike/SAFF/tree/7518a940c554968dd51b75be5b2f7f77562df90c) | 🟡 Yellow | [UC, 80% training](https://github.com/zh-hike/SAFF/blob/7518a940c554968dd51b75be5b2f7f77562df90c/Trainer.py#L60) | The example gives the ratio and reports 92.5% accuracy. The split call lacks a fixed random state and the guide does not identify the exact partition. | Unclear |

### Segmentation

| Project | Rating | Experiment | Evidence and remaining work | Code licence |
| --- | --- | --- | --- | --- |
| [LoveDA](https://github.com/Junjue-Wang/LoveDA/tree/ef294f40c1c29f24fbc010bc794ef148742af4dd) | 🟡 Yellow | [HRNet test score](https://github.com/Junjue-Wang/LoveDA/blob/ef294f40c1c29f24fbc010bc794ef148742af4dd/Semantic_Segmentation/README.md#L32-L52) | Training and local validation scripts are available. Test predictions go to the challenge. The root README announces a newer scoring site. | Unclear |
| [GLNet](https://github.com/VITA-Group/GLNet/tree/7b7bdee196e368a1f3a32c54b984915f8e397275) | 🟡 Yellow | [DeepGlobe cross-validation](https://github.com/VITA-Group/GLNet/blob/7b7bdee196e368a1f3a32c54b984915f8e397275/requirements.txt) | The release includes split lists and all three stages. It pins torch 0.4.1 while [torchvision 0.3.0](https://pypi.org/pypi/torchvision/0.3.0/json) requires torch ≥1.1.0. Resolve the environment first. | [MIT](https://github.com/VITA-Group/GLNet/blob/7b7bdee196e368a1f3a32c54b984915f8e397275/LICENSE) |
| [LoveNAS](https://github.com/Junjue-Wang/LoveNAS/tree/553ca12bf90dd41cd25a7c51e7b8f86bb4319651) | 🟡 Yellow | [MobileNetV2 on LoveDA](https://github.com/Junjue-Wang/LoveNAS/blob/553ca12bf90dd41cd25a7c51e7b8f86bb4319651/README.md#L41-L55) | The results table pairs search and training configs with checkpoints. Reproducing the reported 50.60% test mIoU requires challenge scoring. | Unclear |
| [DCSA-Net](https://github.com/Julia90/DCSA-Net/tree/9a1edeb2b40d816268db323b2c26b14c7a6c9fbd) | 🔴 Red | [Potsdam and Vaihingen](https://github.com/Julia90/DCSA-Net/blob/9a1edeb2b40d816268db323b2c26b14c7a6c9fbd/DCSA-Net.py) | The release contains the network and component definitions and reports both scores. Reproducing them requires building the data, training and evaluation pipeline. | Unclear |
| [kenya-crop-mask](https://github.com/nasaharvest/kenya-crop-mask/tree/b51c21e73c296b70ffa79ebd57162d23553e99a1) | 🔴 Red | [Original 2020 crop mask](https://github.com/nasaharvest/kenya-crop-mask/blob/b51c21e73c296b70ffa79ebd57162d23553e99a1/README.md#L20-L22) | The original experiment requires partner data by request. The open Plant Village example on the main branch uses different inputs. | Unclear |

### Object detection

| Project | Rating | Experiment | Evidence and remaining work | Code licence |
| --- | --- | --- | --- | --- |
| [S²A-Net](https://github.com/csuhan/s2anet/tree/e463c2bb17e161a6909e3d83410b49697dce770a) | 🟡 Yellow | [DOTA v1.0 test mAP](https://github.com/csuhan/s2anet/blob/e463c2bb17e161a6909e3d83410b49697dce770a/README.md#L46-L47) | Test scoring uses DOTA. The authors also report a difference from the paper and warn that original checkpoints are incompatible with the revised code. | Unclear |
| [ReDet](https://github.com/csuhan/ReDet/tree/f4a8e7dadec990f8a92437024416f0fb07a868db) | 🟡 Yellow | [DOTA test mAP](https://github.com/csuhan/ReDet/blob/f4a8e7dadec990f8a92437024416f0fb07a868db/GETTING_STARTED.md#L130-L152) | The guide covers result conversion and submission. The evaluator is external even with the released backbone and detector configs. | [Apache-2.0](https://github.com/csuhan/ReDet/blob/f4a8e7dadec990f8a92437024416f0fb07a868db/LICENSE) |
| [DAFNe](https://github.com/steven-lang/DAFNe/tree/b13912041a263904cf26ca5f3468c6bc64ce800c) | 🟡 Yellow | [DOTA v1.0 multi-scale test](https://github.com/steven-lang/DAFNe/blob/b13912041a263904cf26ca5f3468c6bc64ce800c/configs/pre-trained/dota-1.0_r101_ms.yaml) | The release provides Docker setup, patch preparation and the ResNet-101 config. The official test score still depends on DOTA evaluation. | [MIT](https://github.com/steven-lang/DAFNe/blob/b13912041a263904cf26ca5f3468c6bc64ce800c/LICENSE) |
| [Oriented RepPoints](https://github.com/LiWentomng/OrientedRepPoints/tree/53bebb3b7eea00e349a5e49dcdbb4fd4d09622f0) | 🟡 Yellow | [DOTA test mAP](https://github.com/LiWentomng/OrientedRepPoints/blob/53bebb3b7eea00e349a5e49dcdbb4fd4d09622f0/docs/getting_started.md#L20-L30) | The guide describes merging detections and submitting them to DOTA. Local validation of orientation error is a different target. | Unclear |
| [GGHL](https://github.com/Shank2358/GGHL/tree/a82e8a2f8761ed52543acb484daeab7b1a984853) | 🟡 Yellow | [DOTA test score](https://github.com/Shank2358/GGHL/blob/a82e8a2f8761ed52543acb484daeab7b1a984853/README.md#L109-L160) | The release includes label conversion and train/test commands. Generating detections does not provide the official test labels for local scoring. | [GPL-3.0](https://github.com/Shank2358/GGHL/blob/a82e8a2f8761ed52543acb484daeab7b1a984853/LICENSE) |

### Change detection

| Project | Rating | Experiment | Evidence and remaining work | Code licence |
| --- | --- | --- | --- | --- |
| [STANet](https://github.com/justchenhao/STANet/tree/6152d72f55df00a43d341580970be7a58c6b0cd5) | 🟡 Yellow | [PAM on LEVIR-CD](https://github.com/justchenhao/STANet/blob/6152d72f55df00a43d341580970be7a58c6b0cd5/README.md#L116-L135) | Patch size and splits are documented. The PAM training example leaves `--model` without a value and places `CDFA` after `PAM`. Resolve the argument order before running. | [BSD-2-Clause](https://github.com/justchenhao/STANet/blob/6152d72f55df00a43d341580970be7a58c6b0cd5/LICENSE) |
| [BIT_CD](https://github.com/justchenhao/BIT_CD/tree/adcd7aea6f234586ffffdd4e9959404f96271711) | 🟡 Yellow | [BIT on LEVIR-CD](https://github.com/justchenhao/BIT_CD/blob/adcd7aea6f234586ffffdd4e9959404f96271711/README.md#L86-L114) | The scripts specify 256-pixel inputs and expect filename lists. The guide links the original images but leaves the exact patch and list generation to the reader. | [Research only](https://github.com/justchenhao/BIT_CD/blob/adcd7aea6f234586ffffdd4e9959404f96271711/README.md#L118) |
| [ChangeFormer](https://github.com/wgcban/ChangeFormer/tree/afd1b7ed640aa265a2c730de958416ae7356a2f9) | 🟡 Yellow | [V6 on LEVIR-CD](https://github.com/wgcban/ChangeFormer/blob/afd1b7ed640aa265a2c730de958416ae7356a2f9/scripts/run_ChangeFormer_LEVIR.sh) | Processed data and scripts are linked. The script and README example name different initial weights, and the script selects the test split for validation. Confirm the published protocol. | Conflict |
| [FC-Siam](https://github.com/rcdaudt/fully_convolutional_change_detection/tree/4dd83231f25319a7ebb16cbfa9912541ceabac9a) | 🟡 Yellow | [OSCD change maps](https://github.com/rcdaudt/fully_convolutional_change_detection/blob/4dd83231f25319a7ebb16cbfa9912541ceabac9a/fully-convolutional-change-detection.ipynb) | The notebook contains an OSCD loader and training example. The release lacks a versioned environment and a run guide mapping each architecture to the paper’s results. | Unclear |
| [SNUNet-CD](https://github.com/likyoo/Siam-NestedUNet/tree/aed3f1833f3d9d3eccba8c894fd097f358b5329e) | 🟡 Yellow | [CDD metrics](https://github.com/likyoo/Siam-NestedUNet/blob/aed3f1833f3d9d3eccba8c894fd097f358b5329e/eval.py#L7-L10) | The authors warn that standalone evaluation differs from the paper. Use the batch-aware procedure in `train.py` and match the batch size before comparing scores. | [MIT](https://github.com/likyoo/Siam-NestedUNet/blob/aed3f1833f3d9d3eccba8c894fd097f358b5329e/LICENSE) |

### Foundational models

| Project | Rating | Experiment | Evidence and remaining work | Code licence |
| --- | --- | --- | --- | --- |
| [Prithvi-100M](https://github.com/NASA-IMPACT/hls-foundation-os/tree/3b6d401f3b4527059af0e44bd640225285e1933d) | 🟢 Green | [Sen1Floods11 fine-tuning](https://github.com/NASA-IMPACT/hls-foundation-os/blob/3b6d401f3b4527059af0e44bd640225285e1933d/configs/sen1floods11_config.py) | The guide links the backbone and data. The config specifies the regular splits and best-mIoU selection. The guide gives both training and test commands. | [Apache-2.0](https://github.com/NASA-IMPACT/hls-foundation-os/blob/3b6d401f3b4527059af0e44bd640225285e1933d/LICENSE) |
| [DOFA](https://github.com/zhu-xlab/DOFA/tree/0cfb7e1099f4d4c4022946ff7862c7cd7b8411b9) | 🟡 Yellow | [Five-modality pretraining](https://github.com/zhu-xlab/DOFA/blob/0cfb7e1099f4d4c4022946ff7862c7cd7b8411b9/pretraining/train_mae_all.sh) | The launcher specifies training settings but points to five local data directories. The exact sample inventory and preparation steps for rebuilding those inputs are unclear. | [MIT](https://github.com/zhu-xlab/DOFA/blob/0cfb7e1099f4d4c4022946ff7862c7cd7b8411b9/LICENSE) |
| [Galileo](https://github.com/nasaharvest/galileo/tree/0f0b5b95ac81acef4b74cf4686dc877202f4541b) | 🟡 Yellow | [PASTIS downstream evaluation](https://github.com/nasaharvest/galileo/blob/0f0b5b95ac81acef4b74cf4686dc877202f4541b/eval.py#L26-L48) | The evaluator supports several modes and defaults to a local PASTIS directory. The Docker example trains Nano but does not specify the full preparation and run settings for this comparison. | [MIT](https://github.com/nasaharvest/galileo/blob/0f0b5b95ac81acef4b74cf4686dc877202f4541b/LICENSE) |
| [AnySat](https://github.com/gastruc/AnySat/tree/5f6f475e1a22ce5e3a56a5b18f4ed6d24eca2a4a) | 🟡 Yellow | [GeoPlex pretraining](https://github.com/gastruc/AnySat/blob/5f6f475e1a22ce5e3a56a5b18f4ed6d24eca2a4a/configs/exp/GeoPlex_AnySat.yaml) | The paper configs and dataset descriptions are present. The guide does not walk through assembling all five inputs and spells the experiment `GeoPlex_AnySAT` instead of `GeoPlex_AnySat`. | [MIT](https://github.com/gastruc/AnySat/blob/5f6f475e1a22ce5e3a56a5b18f4ed6d24eca2a4a/LICENSE) |
| [TerraMind](https://github.com/IBM/terramind/tree/53d61da09213c2c3629931b6322f94cce617886a) | 🟢 Green | [Base on Sen1Floods11](https://github.com/IBM/terramind/blob/53d61da09213c2c3629931b6322f94cce617886a/configs/terramind_v1_base_sen1floods11.yaml) | The config sets seed 42, the v1.1 split files, pretrained backbone and training schedule. The guide covers data layout, TerraTorch setup, fitting and testing. | [Apache-2.0](https://github.com/IBM/terramind/blob/53d61da09213c2c3629931b6322f94cce617886a/LICENSE) |

## Reuse notes

- **ChangeFormer** has an [MIT licence file](https://github.com/wgcban/ChangeFormer/blob/afd1b7ed640aa265a2c730de958416ae7356a2f9/LICENSE) and a [research-only statement](https://github.com/wgcban/ChangeFormer/blob/afd1b7ed640aa265a2c730de958416ae7356a2f9/README.md#L224). Clarify the applicable terms with the authors before relying on either.
- **LoveDA and LoveNAS** use [LoveDA imagery and annotations](https://github.com/Junjue-Wang/LoveDA/blob/ef294f40c1c29f24fbc010bc794ef148742af4dd/README.md#L92-L96) restricted to academic use. This restriction concerns the data.
- **BIT_CD** states a non-commercial research restriction in its README. A public download alone does not establish reuse terms for a project's data or weights.

This pilot screened code licences and flagged visible restrictions. It did not audit every third-party dataset or checkpoint licence.
