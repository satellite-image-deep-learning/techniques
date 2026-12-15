<div align="center">
  <p>
    <a href="https://www.satellite-image-deep-learning.com/">
        <img src="images/logo.png" width="700">
    </a>
</p>

# 👉 [satellite-image-deep-learning.com](https://www.satellite-image-deep-learning.com/) 👈

</div>

## Introduction

Deep learning has revolutionized the analysis and interpretation of satellite and aerial imagery, addressing unique challenges such as vast image sizes and a wide array of object classes. This repository provides an exhaustive overview of deep learning techniques specifically tailored for satellite and aerial image processing. It covers a range of architectures, models, and algorithms suited for key tasks like classification, segmentation, and object detection.

**How to use this repository:** use `Command + F` (Mac) or `CTRL + F` (Windows) to search this page for e.g. 'SAM'

**[Reproducibility](REPRODUCIBILITY.md)** · 🟢 Complete instructions and open inputs · 🟡 Gaps or external scoring · 🔴 Essential code missing or data restricted

These provisional ratings cover individual experiments. An LLM reviewed selected documentation and code. We haven’t rerun the experiments. Yellow can mean a step still needs confirmation. Unmarked entries are unrated. See the [25-project pilot](REPRODUCIBILITY_PILOT.md) and [subsequent assessments](REPRODUCIBILITY.csv).

Adding a link? [Run the contributor LLM assessment](CONTRIBUTING.md) before requesting PR review.

## Techniques

- [Classification](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#classification)
- [Segmentation](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#segmentation)
- [Object detection](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#object-detection)
- [Regression](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#regression)
- [Cloud detection & removal](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#cloud-detection--removal)
- [Change detection](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#change-detection)
- [Time series](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#time-series)
- [Crop classification](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#crop-classification)
- [Crop yield & vegetation forecasting](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#crop-yield--vegetation-forecasting)
- [Generative networks](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#generative-networks)
- [Autoencoders, dimensionality reduction, image embeddings & similarity search](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#autoencoders-dimensionality-reduction-image-embeddings--similarity-search)
- [Few & zero shot learning](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#few--zero-shot-learning)
- [Self-supervised, unsupervised & contrastive learning](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#self-supervised-unsupervised--contrastive-learning)
- [SAR](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#sar)
- [Explainable Ai (XAI)](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#explainable-ai-xai)
- [Large vision & language models (LLMs & LVMs)](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#large-vision--language-models-llms--lvms)
- [AI agents](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#ai-agents)
- [Foundational models](https://github.com/satellite-image-deep-learning/techniques?tab=readme-ov-file#foundational-models)

#
## Classification

<p align="center">
  <img src="images/merced.png" width="600">
  <br>
  <b>The UC merced dataset is a well known classification dataset.</b>
</p>

Classification is a fundamental task in remote sensing data analysis, where the goal is to assign a semantic label to each image, such as 'urban', 'forest', 'agricultural land', etc. The process of assigning labels to an image is known as image-level classification. However, in some cases, a single image might contain multiple different land cover types, such as a forest with a river running through it, or a city with both residential and commercial areas. In these cases, image-level classification becomes more complex and involves assigning multiple labels to a single image. This can be accomplished using a combination of feature extraction and machine learning algorithms to accurately identify the different land cover types. It is important to note that image-level classification should not be confused with pixel-level classification, also known as semantic segmentation. While image-level classification assigns a single label to an entire image, semantic segmentation assigns a label to each individual pixel in an image, resulting in a highly detailed and accurate representation of the land cover types in an image. Read [A brief introduction to satellite image classification with neural networks](https://medium.com/@robmarkcole/a-brief-introduction-to-satellite-image-classification-with-neural-networks-3ce28be15683)

- 🟡 [EuroSat-Satellite-CNN-and-ResNet](https://github.com/Rumeysakeskin/EuroSat-Satellite-CNN-and-ResNet) -> Classifying custom image datasets by creating Convolutional Neural Networks and Residual Networks from scratch with PyTorch · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [Land-Cover-Classification-using-Sentinel-2-Dataset](https://github.com/raoofnaushad/Land-Cover-Classification-using-Sentinel-2-Dataset) -> [well written Medium article](https://raoofnaushad7.medium.com/applying-deep-learning-on-satellite-imagery-classification-5f2588b932c1) accompanying this repo but using the EuroSAT dataset · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [Slums mapping from pretrained CNN network](https://github.com/deepankverma/slums_detection) on VHR (Pleiades: 0.5m) and MR (Sentinel: 10m) imagery · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [Comparing urban environments using satellite imagery and convolutional neural networks](https://github.com/adrianalbert/urban-environments) -> includes interesting study of the image embedding features extracted for each image on the Urban Atlas dataset · *Identify which DeepSat pretraining run and city partitions produced the transfer comparison.*

- [RSI-CB](https://github.com/lehaifeng/RSI-CB) -> A Large Scale Remote Sensing Image Classification Benchmark via Crowdsource Data. See also 🟡 [Remote-sensing-image-classification](https://github.com/aashishrai3799/Remote-sensing-image-classification) *(Confirm the RSI-CB partition used for the reported classification accuracy)*

- 🟡 [WaterNet](https://github.com/treigerm/WaterNet) -> a CNN that identifies water in satellite images · *Recover the exact USGS scenes and labelled evaluation samples.*

- 🟡 [Road-Network-Classification](https://github.com/ualsg/Road-Network-Classification) -> Road network classification model using ResNet-34, road classes organic, gridiron, radial and no pattern · *Recover the original sampling and road-network class allocation used for validation.*

- 🟢 [SSTN](https://github.com/zilongzhong/SSTN) -> Spectral-Spatial Transformer Network for Hyperspectral Image Classification: A FAS Framework · *KSC classification with 200 training samples.*

- 🟡 [SatellitePollutionCNN](https://github.com/arnavbansal1/SatellitePollutionCNN) -> A novel algorithm to predict air pollution levels with state-of-the-art accuracy using deep learning and GoogleMaps satellite images · *Identify the observation stations and dates withheld from pollution estimation.*

- 🟡 [PropertyClassification](https://github.com/Sardhendu/PropertyClassification) -> Classifying the type of property given Real Estate, satellite and Street view Images · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [remote-sense-quickstart](https://github.com/CarryHJR/remote-sense-quickstart) -> classification on a number of datasets, including with attention visualization · *Confirm the PyTorch version and dependencies used for training.*

- 🔴 [IGARSS2020_BWMS](https://github.com/jiankang1991/IGARSS2020_BWMS) -> Band-Wise Multi-Scale CNN Architecture for Remote Sensing Image Scene Classification with a novel CNN architecture for the feature embedding of high-dimensional RS images · *The release supplies CNN modules without a training and evaluation pipeline.*

- 🟡 [image.classification.on.EuroSAT](https://github.com/canturan10/image.classification.on.EuroSAT) -> solution in pure pytorch · *Identify the actual split and saved model behind the quoted accuracy.*

- 🟡 [hurricane_damage](https://github.com/allankapoor/hurricane_damage) -> Post-hurricane structure damage assessment based on aerial imagery · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [ISPRS_S2FL](https://github.com/danfenghong/ISPRS_S2FL) -> Multimodal Remote Sensing Benchmark Datasets for Land Cover Classification with A Shared and Specific Feature Learning Model · *The demo covers Houston. Berlin and Augsburg need separate settings.*

- 🟡 [ensemble_LCLU](https://github.com/burakekim/ensemble_LCLU) -> Deep neural network ensembles for remote sensing land cover and land use classification · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [Urban-Analysis-Using-Satellite-Imagery](https://github.com/mominali12/Urban-Analysis-Using-Satellite-Imagery) -> classify urban area as planned or unplanned using a combination of segmentation and classification · *Match the supplied checkpoints to the planned and unplanned neighbourhood test images and scorer.*

- 🟡 [mining-discovery-with-deep-learning](https://github.com/remis/mining-discovery-with-deep-learning) -> Mining and Tailings Dam Detection in Satellite Imagery Using Deep Learning · *Match the downloaded Sentinel scenes to the dam locations assigned to each fold.*

- 🔴 [sentinel2-deep-learning](https://github.com/d-smit/sentinel2-deep-learning) -> Novel Training Methodologies for Land Classification of Sentinel-2 Imagery · *The authors identify partner IP restrictions on proprietary libraries that prevent exact reproduction.*

- 🟡 [Pay-More-Attention](https://github.com/williamzhao95/Pay-More-Attention) -> Remote Sensing Image Scene Classification Based on an Enhanced Attention Module · *Match the training settings and evaluation split to the selected comparison.*

- 🟢 [Remote Sensing Image Classification via Improved Cross-Entropy Loss and Transfer Learning Strategy Based on Deep Convolutional Neural Networks](https://github.com/AliBahri94/Remote-Sensing-Image-Classification-via-Improved-Cross-Entropy-Loss-and-Transfer-Learning-Strategy) · *AID 50/50 scene classification.*

- 🟡 [SKAL](https://github.com/hw2hwei/SKAL) -> Looking Closer at the Scene: Multiscale Representation Learning for Remote Sensing Image Scene Classification · *Confirm the labelled sample and held-out scene IDs used to calculate accuracy.*

- 🟡 [SAFF](https://github.com/zh-hike/SAFF) -> Self-Attention-Based Deep Feature Fusion for Remote Sensing Scene Classification · *The exact UC train/test split is unclear.*

- 🟡 [GLNET](https://github.com/wuchangsheng951/GLNET) -> Convolutional Neural Networks Based Remote Sensing Scene Classification under Clear and Cloudy Environments · *Reconstruct the sampling of training pixels and test pixels for the reported comparison.*

- 🟡 [Remote-sensing-image-classification](https://github.com/hiteshK03/Remote-sensing-image-classification) -> transfer learning using pytorch to classify remote sensing data into three classes: aircrafts, ships, none · *Confirm the held-out scene list used after training.*

- 🟡 [remote_sensing_pretrained_models](https://github.com/lsh1994/remote_sensing_pretrained_models) -> as an alternative to fine tuning on models pretrained on ImageNet, here some CNN are pretrained on the RSD46-WHU & AID datasets · *Resolve the training percentage, pretrained model version and test split for the desired result.*

- 🟡 [OBIC-GCN](https://github.com/CVEO/OBIC-GCN) -> Object-based Classification Framework of Remote Sensing Images with Graph Convolutional Networks · *Confirm the object partition used to generate the training arrays.*

- 🟡 [aitlas-arena](https://github.com/biasvariancelabs/aitlas-arena) -> An open-source benchmark framework for evaluating state-of-the-art deep learning approaches for image classification in Earth Observation (EO) · *The release supplies evaluation configs. Match them to a compatible AiTLAS implementation and trained checkpoint.*

- 🟡 [droughtwatch](https://github.com/wandb/droughtwatch) -> Satellite-based Prediction of Forage Conditions for Livestock in Northern Kenya · *Match the training duration and evaluation cohort to the published result.*

- 🟡 [JSTARS_2020_DPN-HRA](https://github.com/B-Xi/JSTARS_2020_DPN-HRA) -> Deep Prototypical Networks With Hybrid Residual Attention for Hyperspectral Image Classification · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [SIGNA](https://github.com/kyle-one/SIGNA) -> Semantic Interleaving Global Channel Attention for Multilabel Remote Sensing Image Classification · *Recover the class annotations and per-image split used for the reported model.*

- 🟡 [PBDL](https://github.com/Usman1021/PBDL) -> Patch-Based Discriminative Learning for Remote Sensing Scene Classification · *Confirm the labelled sample and held-out scene IDs used to calculate accuracy.*

- 🟡 [EmergencyNet](https://github.com/ckyrkou/EmergencyNet) -> identify fire and other emergencies from a drone · *The released training pipeline uses a different TensorFlow version from the paper.*

- 🟡 [satellite-deforestation](https://github.com/drewhibbard/satellite-deforestation) -> Using Satellite Imagery to Identify the Leading Indicators of Deforestation, applied to the Kaggle Challenge Understanding the Amazon from Space · *Distinguish the random development split from the official competition test score.*

- 🟡 [RSMLC](https://github.com/marjanstoimchev/RSMLC) -> Deep Network Architectures as Feature Extractors for Multi-Label Classification of Remote Sensing Images · *Confirm the multilabel split and decision thresholds for the AID comparison.*

- [FireRisk](https://github.com/CharmonyShen/FireRisk) -> A Remote Sensing Dataset for Fire Risk Assessment with Benchmarks Using Supervised and Self-supervised Learning

- 🟡 [flood_susceptibility_mapping](https://github.com/omarseleem92/flood_susceptibility_mapping) -> Towards urban flood susceptibility mapping using data-driven models in Berlin, Germany · *Confirm the Keras version and dependencies used for training.*

- [Building-detection-and-roof-type-recognition](https://github.com/loosgagnet/Building-detection-and-roof-type-recognition) -> A CNN-Based Approach for Automatic Building Detection and Recognition of Roof Types Using a Single Aerial Image

- 🟡 [SNN4Space](https://github.com/AndrzejKucik/SNN4Space) -> project which investigates the feasibility of deploying spiking neural networks (SNN) in land cover and land use classification tasks · *The authors warn of convergence failures, so the reported run selection matters.*

- 🟡 [vessel-classification](https://github.com/GlobalFishingWatch/vessel-classification) -> classify vessels and identify fishing behavior based on AIS data · *Recover the vessel observation snapshot and class mapping for evaluation.*

- 🟢 [RSMamba](https://github.com/KyanChen/RSMamba) -> Remote Sensing Image Classification with State Space Model · *Base model on AID.*

- 🟡 [BirdSAT](https://github.com/mvrl/BirdSAT) -> Cross-View Contrastive Masked Autoencoders for Bird Species Classification and Mapping · *Match the pretraining checkpoint to the downstream evaluation sample and protocol.*

- 🟡 [EGNNA_WND](https://github.com/stevinc/EGNNA_WND) -> Estimating the presence of the West Nile Disease employing Graph Neural network · *Recover the labelled sample and similarity settings for the evaluation.*

- 🟡 [cyfi](https://github.com/drivendataorg/cyfi) -> Estimate cyanobacteria density based on Sentinel-2 satellite imagery · *Recover the exact observations matched to each satellite acquisition.*

- 🟡 [3DGAN-ViT](https://github.com/aj1365/3DGAN-ViT) -> A deep learning framework based on generative adversarial networks and vision transformer for complex wetland classification · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [automatic_solar_pv_detection](https://github.com/KennSmithDS/automatic_solar_pv_detection) -> Automatic Solar PV Panel Image Classification with Deep Neural Network Transfer Learning · *Preserve the original image selection and class balance for a meaningful comparison.*

- 🟡 [U-netR](https://github.com/JonathanVSV/U-netR) -> Land Use Land Cover Classification with U-Net: Advantages of Combining Sentinel-1 and Sentinel-2 Imagery [paper](https://doi.org/10.3390/rs13183600) · *Match the checkpoint and reference annotations to the reported score.*

- 🟡 [nshaud/DeepNetsForEO](https://github.com/nshaud/DeepNetsForEO) -> Deep networks for Earth Observation with PyTorch implementations of state-of-the-art architectures for remote sensing image classification · *Identify the Potsdam elevation tiles and test masks for local scoring.*

- 🟡 [sentinel-landslide-cls](https://github.com/IoannisNasios/sentinel-landslide-cls) -> Classification for Landslide Detection, using Sentinel-1 and Sentinel-2 data. · *Confirm which landslide events were held out during evaluation.*

- 🟡 [Infra-Bench CLS](https://github.com/justing0909/infra-bench-cls) -> code for paper: Infra-Bench CLS: A Global, Open-Source Benchmark for Critical Infrastructure Classification with Earth Observation Foundation Models · *Per-condition weights were discarded, requiring a fresh fit in each model-specific environment.*

- 🟡 [Detecting old-growth forests](https://github.com/ratsakatika/detecting-old-growth-forests) -> code for paper: Geospatial embeddings detect old-growth forests but buffered spatial validation narrows their advantage over Sentinel features · *The reference labels also depend on management-plan coverage and the original sampling geography.*

- [Hyperspectral-Image-Models](https://github.com/Tanishq251/Hyperspectral-Image-Models) -> code for paper: A PyTorch Library for Hyperspectral Image Models: Technical Report

- 🟡 [AIS–Sentinel-2 Vessel Type Classification](https://github.com/ahmetcagriustun/ais-sentinel2-shiptype-classification) -> end-to-end pipeline for matching AIS records to cloud-free four-band Sentinel-2 patches and training ResNet vessel-type classifiers · *Freeze the query results and partition membership for comparison.*

- 🟡 [Aquaculture Pond Detection under Temporal Domain Shift](https://github.com/jpsicilia/geoai-aquaculture-pond-detection) -> reproducible FAO/ITU challenge solution using domain-invariant temporal satellite features to classify 10 m aquaculture ponds · *Identify the aquaculture reference sites and temporal holdout.*

#
## Segmentation

<p align="center">
  <img src="images/segmentation.png" width="500">
  <br>
  <b>(left) a satellite image and (right) the semantic classes in the image.</b>
</p>

Image segmentation is a crucial step in image analysis and computer vision, with the goal of dividing an image into semantically meaningful segments or regions. The process of image segmentation assigns a class label to each pixel in an image, effectively transforming an image from a 2D grid of pixels into a 2D grid of pixels with assigned class labels. One common application of image segmentation is road or building segmentation, where the goal is to identify and separate roads and buildings from other features within an image. To accomplish this task, single class models are often trained to differentiate between roads and background, or buildings and background. These models are designed to recognize specific features, such as color, texture, and shape, that are characteristic of roads or buildings, and use this information to assign class labels to the pixels in an image. Another common application of image segmentation is land use or crop type classification, where the goal is to identify and map different land cover types within an image. In this case, multi-class models are typically used to recognize and differentiate between multiple classes within an image, such as forests, urban areas, and agricultural land. These models are capable of recognizing complex relationships between different land cover types, allowing for a more comprehensive understanding of the image content. Read [A brief introduction to satellite image segmentation with neural networks](https://medium.com/@robmarkcole/a-brief-introduction-to-satellite-image-segmentation-with-neural-networks-33ea732d5bce). **Note** that many articles which refer to 'hyperspectral land classification' are often actually describing semantic segmentation.

### Segmentation - Land use & land cover

- 🔴 [Automatic Detection of Landfill Using Deep Learning](https://github.com/AnupamaRajkumar/LandfillDetection_SemanticSegmentation) · *The author supplies the Dropbox data link individually by email.*

- 🔴 [CDL-Segmentation](https://github.com/asimniazi63/CDL-Segmentation) -> Deep Learning Based Land Cover and Crop Type Classification: A Comparative Study. Compares UNet, SegNet & DeepLabv3+ · *The guide defers code publication and the release contains benchmark graphics without the training implementation.*

- 🟡 [LoveDA](https://github.com/Junjue-Wang/LoveDA) -> A Remote Sensing Land-Cover Dataset for Domain Adaptive Semantic Segmentation · *The challenge server scores HRNet test predictions.*

- 🟡 [DeepGlobe Land Cover Classification Challenge solution](https://github.com/GeneralLi95/deepglobe_land_cover_classification_with_deeplabv3plus) · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [CNN_Enhanced_GCN](https://github.com/qichaoliu/CNN_Enhanced_GCN) -> CNN-Enhanced Graph Convolutional Network With Pixel- and Superpixel-Level Feature Fusion for Hyperspectral Image Classification · *Recover the labelled pixel sample and graph construction settings.*

- 🟡 [LULCMapping-WV3images-CORINE-DLMethods](https://github.com/esertel/LULCMapping-WV3images-CORINE-DLMethods) -> Land Use and Land Cover Mapping Using Deep Learning Based Segmentation Approaches and VHR Worldview-3 Images · *The dataset link is a placeholder. Confirm the matching imagery release and compatible PyTorch version.*

- 🟡 [MCANet](https://github.com/yisun98/SOLC) -> A joint semantic segmentation framework of optical and SAR images for land use classification. Uses [WHU-OPT-SAR-dataset](https://github.com/AmberHen/WHU-OPT-SAR-dataset) · *Identify the specific model run and checkpoint for each reported OA and mIoU pair.*

- 🟡 [land-cover](https://github.com/lucashu1/land-cover) -> Model Generalization in Deep Learning Applications for Land Cover Mapping · *Confirm the cross-region holdout used to measure land-cover generalisation.*

- 🟡 [generalizablersc](https://github.com/dgominski/generalizablersc) -> Cross-dataset Learning for Generalizable Land Use Scene Classification · *Confirm the source and target partitions for the cross-dataset comparison.*

- 🟡 [SSLTransformerRS](https://github.com/HSG-AIML/SSLTransformerRS) -> Self-supervised Vision Transformers for Land-cover Segmentation and · *Pair the specific pretraining checkpoint with the correct linear or fine-tuning protocol.*
  Classification

- 🟡 [LULCMapping-WV3images-CORINE-DLMethods](https://github.com/burakekim/LULCMapping-WV3images-CORINE-DLMethods) -> Land Use and Land Cover Mapping Using Deep Learning Based Segmentation Approaches and VHR Worldview-3 Images · *The guide names PyTorch 1.14.0. Confirm the actual runtime used for the Aksu F1 result.*

- 🔴 [DCSA-Net](https://github.com/Julia90/DCSA-Net) -> Dynamic Convolution Self-Attention Network for Land-Cover Classification in VHR Remote-Sensing Images · *The release lacks training and evaluation pipelines.*

- 🟢 [CHeGCN-CNN_enhanced_Heterogeneous_Graph](https://github.com/Liuzhizhiooo/CHeGCN-CNN_enhanced_Heterogeneous_Graph) -> CNN-Enhanced Heterogeneous Graph Convolutional Network: Inferring Land Use from Land Cover with a Case Study of Park Segmentation · *HeGCN urban segmentation.*

- 🟡 [TCSVT_2022_DGSSC](https://github.com/B-Xi/TCSVT_2022_DGSSC) -> DGSSC: A Deep Generative Spectral-Spatial Classifier for Imbalanced Hyperspectral Imagery · *Recover the labelled pixel indices for the hyperspectral comparison.*

- 🟡 [DeepForest-Wetland-Paper](https://github.com/aj1365/DeepForest-Wetland-Paper) -> Deep Forest classifier for wetland mapping using the combination of Sentinel-1 and Sentinel-2 data, GIScience & Remote Sensing · *Confirm the wetland test samples and class distribution used for accuracy.*

- 🟡 [Wetland_UNet](https://github.com/conservation-innovation-center/Wetland_UNet) -> UNet models that can delineate wetlands using remote sensing data input including bands from Sentinel-2 LiDAR and geomorphons. By the Conservation Innovation Center of Chesapeake Conservancy and Defenders of Wildlife · *Recreate the source-to-record conversion and preserve the 21/4/1 grouping.*

- 🟡 [DPA](https://github.com/x-ytong/DPA) -> DPA is an unsupervised domain adaptation (UDA) method applied to different satellite images for large-scale land cover mapping. · *Resolve which adaptation settings and model selection correspond to each target score.*

- [dynamicworld](https://github.com/google/dynamicworld) -> Dynamic World, global 10 m land use land cover mapping from Google. 🟡 [dynamic_world_pytorch](https://github.com/calebrob6/dynamic_world_pytorch) *(Recreate the three Earth Engine exports for the original evaluation region)* is a pytorch implementation.

- 🟢 [spada](https://github.com/links-ads/spada) -> Land Cover Segmentation with Sparse Annotations from Sentinel-2 Imagery · *SPADA FuelMap segmentation.*

- 🟡 [M3SPADA](https://github.com/ecapliez/M3SPADA) ->  Multi-Sensor Temporal Unsupervised Domain Adaptation for Land Cover Mapping with spatial pseudo labelling and adversarial learning · *Confirm the source and target time series used for full-target evaluation.*

- 🟡 [GLNet](https://github.com/VITA-Group/GLNet) -> Collaborative Global-Local Networks for Memory-Efﬁcient Segmentation of Ultra-High Resolution Images · *The pinned PyTorch and torchvision versions conflict.*

- 🟡 [LoveNAS](https://github.com/Junjue-Wang/LoveNAS) -> LoveNAS: Towards Multi-Scene Land-Cover Mapping via Hierarchical Searching Adaptive Network · *The LoveDA challenge server scores test predictions.*

- 🟡 [FLAIR-2 challenge](https://github.com/IGNF/FLAIR-2) -> Semantic segmentation and domain adaptation challenge proposed by the French National Institute of Geographical and Forest Information (IGN) · *The official test ranking depends on the challenge platform.*

- 🟡 [flair-2 8th place solution](https://github.com/association-rosia/flair-2) · *The official FLAIR-2 challenge score requires external evaluation.*

- 🟢 [igarss-spada](https://github.com/links-ads/spada) -> Dataset and code for the paper Land Cover Segmentation with Sparse Annotations from Sentinel-2 Imagery [IGARSS 2023](https://arxiv.org/abs/2306.16252) · *SPADA FuelMap segmentation.*

- 🟡 [cnn-land-cover-eco](https://github.com/DGalexander/cnn-land-cover-eco) -> Multi-stage semantic segmentation of land cover in the Peak District using high-resolution RGB aerial imagery · *Match the 5,025-patch selection to its evaluation geography.*

- [LALE](https://github.com/caglarmert/LALE) -> a lightweight hybrid ConvMixer-transformer architecture for efficient land-cover segmentation in remote sensing imagery

### Segmentation - Vegetation, deforestation, crops & field boundaries

Note that deforestation detection may be treated as a segmentation task or a change detection task

- 🟡 [Auditing GeoFM Evaluation](https://github.com/thesantoshpant/auditing-geofm-evaluation) -> reproducible audit of label proxies, supervised baselines, and frozen versus fine-tuned Prithvi and TerraMind decoders for single-date Sentinel-2 field-extent segmentation across six countries. Paper: Auditing GeoFM Evaluation for Field-Extent Segmentation: Label Proxies, Baselines, and When Frozen Features Match Fine-tuning · *Recreate the omitted chip rasters and features before rerunning the controlled comparison.*

- 🟡 [field-boundary-zero-shot](https://github.com/PratyushTripathy/field-boundary-zero-shot) -> zero-shot Segment Anything inference, post-processing, and evaluation for delineating sub-0.1 ha smallholder fields from 0.8 m pansharpened SkySat imagery in Bihar. Paper: Zero-shot inference strategies for smallholder (<0.1 ha) agriculture field delineation with the Segment Anything foundation model · *Confirm the tile merging and reference boundaries used for the reported field scores.*

- [DetecTree](https://github.com/martibosch/detectree) -> Tree detection from aerial imagery in Python, a LightGBM classifier of tree/non-tree pixels from aerial imagery

- 🔴 [kenya-crop-mask](https://github.com/nasaharvest/kenya-crop-mask) -> Annual and in-season crop mapping in Kenya - LSTM classifier to classify pixels as containing crop or not, and a multi-spectral forecaster that provides a 12 month time series given a partial input. Dataset downloaded from GEE and pytorch lightning used for training · *The original study requires partner data by request.*

- 🔴 [Tree species classification from from airborne LiDAR and hyperspectral data using 3D convolutional neural networks](https://github.com/jaeeolma/tree-detection-evo) · *The authors state that the study data are not publicly available.*

- 🟡 [Find sports fields using Mask R-CNN and overlay on open-street-map](https://github.com/jremillard/images-to-osm) · *Specify which sports field polygons were held out of training.*

- 🟡 [An LSTM to generate a crop mask for Togo](https://github.com/nasaharvest/togo-crop-mask) · *Match the hand-labelled and crowdsourced data vintages to the regional holdout.*

- 🟡 [DeepSatModels](https://github.com/michaeltrs/DeepSatModels) -> Context-self contrastive pretraining for crop type semantic segmentation · *Identify the exact context pretraining run and downstream fold for the reported result.*

- 🟡 [DeepTreeAttention](https://github.com/weecology/DeepTreeAttention) -> Implementation of Hang et al. 2020 "Hyperspectral Image Classification with Attention Aided CNNs" for tree species prediction · *Identify the original processed plot and tree assignments for comparison.*

- 🔴 [Crop-Classification](https://github.com/bhavesh907/Crop-Classification) -> crop classification using multi temporal satellite images · *The imagery requires acceptance to the Planet research programme.*

- 🟡 [crop-mask](https://github.com/nasaharvest/crop-mask) -> End-to-end workflow for generating high resolution cropland maps, uses GEE & LSTM model · *Identify the dataset revision behind the temporary loading workaround.*

- 🟡 [DeepCropMapping](https://github.com/Lab-IDEAS/DeepCropMapping) -> A multi-temporal deep learning approach with improved spatial generalizability for dynamic corn and soybean mapping, uses LSTM · *Rebuild missing arrays from Landsat ARD and cropland layers.*

- 🟡 [ResUnet-a](https://github.com/Akhilesh64/ResUnet-a) -> a deep learning framework for semantic segmentation of remotely sensed data · *Verify the ResUNet-a data source and evaluation tiles for the quoted result.*

- 🟢 [DSD_paper_2020](https://github.com/JacobJeppesen/DSD_paper_2020) -> Crop Type Classification based on Machine Learning with Multitemporal Sentinel-1 Data · *DSD Sentinel-1 random forest on released processed data.*

- 🟡 [MR-DNN](https://github.com/yasir2afaq/Multi-resolution-deep-neural-network) -> extract rice field from Landsat 8 satellite imagery · *Match the archived grid search and prediction settings to the held-out field sites.*

- 🟡 [deep_learning_forest_monitoring](https://github.com/waldeland/deep_learning_forest_monitoring) -> Forest mapping and monitoring of the African continent using Sentinel-2 data and deep learning · *Match the prediction scenes and model weights to the held-out forest reference observations.*

- 🟡 [global-cropland-mapping](https://github.com/Charly-tian/global-cropland-mapping) -> global multi-temporal cropland mapping · *Recover the Earth Engine export dates and held-out crop labels used for pixel IoU.*

- [Landuse_DL](https://github.com/yghlc/Landuse_DL) -> delineate landforms due to the thawing of ice-rich permafrost

- 🟢 [canopy](https://github.com/jonathanventura/canopy) -> A Convolutional Neural Network Classifier Identifies Tree Species in Mixed-Conifer Forest from Hyperspectral Imagery · *NEON hyperspectral canopy classifier.*

- 🟡 [forest_change_detection](https://github.com/QuantuMobileSoftware/forest_change_detection) -> forest change segmentation with time-dependent models, including Siamese, UNet-LSTM, UNet-diff, UNet3D models · *Match the time-dependent model to its own test split and scorer.*

- [cultionet](https://github.com/jgrss/cultionet) -> segmentation of cultivated land, built on PyTorch Geometric and PyTorch Lightning

- 🟡 [sentinel-tree-cover](https://github.com/wri/sentinel-tree-cover) -> A global method to identify trees outside of closed-canopy forests with medium-resolution satellite imagery · *The precise held-out plots and scoring run behind the global estimate remain unclear.*

- 🟡 [crop-type-detection-ICLR-2020](https://github.com/RadiantMLHub/crop-type-detection-ICLR-2020) -> Winning Solutions from Crop Type Detection Competition at CV4A workshop, ICLR 2020 · *Final scoring depends on held-out challenge labels.*

- 🟢 [S4A-Models](https://github.com/Orion-AI-Lab/S4A-Models) -> Various experiments on the Sen4AgriNet dataset · *Sen4AgriNet OAD crop experiment.*

- 🟡 [attention-mechanism-unet](https://github.com/davej23/attention-mechanism-unet) -> An attention-based U-Net for detecting deforestation within satellite sensor imagery · *Match the checkpoint and reference annotations to the reported score.*

- 🟡 [SummerCrop_Deeplearning](https://github.com/AgriRS/SummerCrop_Deeplearning) -> A Transferable Learning Classification Model and Carbon Sequestration Estimation of Crops in Farmland Ecosystem · *Recover the held-out fields and crop seasons used for evaluation.*

- [DeepForest](https://deepforest.readthedocs.io/en/latest/index.html) is a python package for training and predicting individual tree crowns from airborne RGB imagery

- 🟡 [Official repository for the "Identifying trees on satellite images" challenge from Omdena](https://github.com/cienciaydatos/ai-challenge-trees) · *Identify the challenge evaluation sample and submission corresponding to the reported model.*

- 🟡 [PTDM](https://github.com/hr8yhtzb/PTDM) -> Pomelo Tree Detection Method Based on Attention Mechanism and Cross-Layer Feature Fusion · *Recover the VOC-style image list and matching test annotations used for detector scoring.*

- 🟡 [urban-tree-detection](https://github.com/jonathanventura/urban-tree-detection) -> Individual Tree Detection in Large-Scale Urban Environments using High-Resolution Multispectral Imagery. With 🟡 [dataset](https://github.com/jonathanventura/urban-tree-detection-data) *(Distinguish the all-region and Southern California splits when selecting the fine-tuned checkpoint for RMSE.)* · *Match the tree annotations and selected hyperparameters to the held-out area.*

- 🟡 [BioMassters_baseline](https://github.com/fnands/BioMassters_baseline) -> a basic pytorch lightning baseline using a UNet for getting started with the [BioMassters challenge](https://www.drivendata.org/competitions/99/biomass-estimation/) (biomass estimation) · *Reproducing the competition test result requires external labels or scoring.*

- 🟡 [Biomassters winners](https://github.com/drivendataorg/the-biomassters) -> top 3 solutions · *The official competition test score requires external evaluation.*

- 🟡 [kbrodt biomassters solution](https://github.com/kbrodt/biomassters) -> 1st place solution · *The single-split training recipe does not by itself yield the externally scored leaderboard result.*

- 🟡 [biomass-estimation](https://github.com/azavea/biomass-estimation) -> from Azavea, applied to Sentinel 1 & 2 · *Specify the biomass reference plots and regional holdout.*

- 🟡 [3DUNetGSFormer](https://github.com/aj1365/3DUNetGSFormer) -> A deep learning pipeline for complex wetland mapping using generative adversarial networks and Swin transformer · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [SEANet_torch](https://github.com/long123524/SEANet_torch) -> Using a semantic edge-aware multi-task neural network to delineate agricultural parcels from remote sensing images · *Confirm that the HBGNet release matches the SEANet parcel split.*

- 🟡 [arborizer](https://github.com/RaffiBienz/arborizer) -> Tree crowns segmentation and classification · *Match the downloaded parameters to the crown reference polygons and held-out sites used for validation.*

- 🟡 [ReUse](https://github.com/priamus-lab/ReUse) -> REgressive Unet for Carbon Storage and Above-Ground Biomass Estimation · *Match the source observations to the regression holdout.*

- 🟡 [unet-sentinel](https://github.com/eliasqueirogavieira/unet-sentinel) -> UNet to handle Sentinel-1 SAR images to identify deforestation · *The guide lists 137 test samples but does not identify a public source for the ministry imagery.*

- 🟡 [MaskedSST](https://github.com/HSG-AIML/MaskedSST) -> Masked Vision Transformers for Hyperspectral Image Classification · *Establish the Houston fine-tuning sample selection and checkpoint corresponding to the comparison.*

- 🟡 [UNet-defmapping](https://github.com/bragagnololu/UNet-defmapping) -> master's thesis using UNet to map deforestation using Sentinel-2 Level 2A images, applied to Amazon and Atlantic Rainforest dataset · *Match the checkpoint and reference annotations to the reported score.*

- 🟡 [cvpr-multiearth-deforestation-segmentation](https://github.com/h2oai/cvpr-multiearth-deforestation-segmentation) -> multimodal Unet entry to the CVPR Multiearth 2023 deforestation challenge · *Recovering the official score requires the challenge evaluation service.*

- 🟡 [TransUNetplus2](https://github.com/aj1365/TransUNetplus2) -> TransU-Net++: Rethinking attention gated TransU-Net for deforestation mapping. Uses the Amazon and Atlantic forest dataset · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [A high-resolution canopy height model of the Earth](https://github.com/langnico/global-canopy-height-model#a-high-resolution-canopy-height-model-of-the-earth) -> A high-resolution canopy height model of the Earth · *Independent high-resolution validation also needs the matching airborne reference rasters.*

- 🟡 [Radiant Earth Spot the Crop Challenge](https://github.com/radiantearth/spot-the-crop-challenge) -> Winning models from the Radiant Earth Spot the Crop Challenge, uses a time-series of Sentinel-2 multispectral data to classify crops in the Western Cape of South Africa. 🟡 [Another solution](https://github.com/DariusTheGeek/Radiant-Earth-Spot-the-Crop-XL-Challenge) *(The official multimodal ensemble score requires external challenge evaluation.)* · *Recreate the ensemble submission and external score to compare the ranking.*

- 🟡 [transfer-field-delineation](https://github.com/kerner-lab/transfer-field-delineation) -> Multi-Region Transfer Learning for Segmentation of Crop Field Boundaries in Satellite Images with Limited Labels · *Recreate the Earth Engine imagery for label-only regions using the original dates.*

- 🟡 [crop-field-segmentation-ukan](https://github.com/DarthReca/crop-field-segmentation-ukan) -> KANs and Sentinel for Effective and Explainable Crop Field Segmentation · *Confirm the field partition and cloud scenario.*

- 🟡 [mowing-detection](https://github.com/lucas-batier/mowing-detection) -> Automatic detection of mowing and grazing from Sentinel images · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [PTAViT3D and PTAViT3DCA](https://github.com/feevos/tfcl) -> Tackling fluffy clouds: field boundaries detection using time series of S2 and/or S1 imagery · *Match the temporal samples, field split and saved model to a particular experiment.*

- [ai4boundaries](https://github.com/waldnerf/ai4boundaries) -> a Python package that facilitates download of the AI4boundaries data set

- 🟡 [Nasa_harvest_field_boundary_competition](https://github.com/radiantearth/Nasa_harvest_field_boundary_competition) -> Nasa Harvest Rwanda Field Boundary Detection Challenge Tutorial · *The official score requires the competition evaluation labels or platform.*

- 🟡 [UTB_codes](https://github.com/zhu-xlab/UTB_codes) -> The Urban Tree Canopy Cover in Brazil [article](https://nkszjx.github.io/projects/UTB.html) · *The labelled subset and discriminator checkpoint behind the reported canopy map remain unclear.*

- 🟡 [nasa_harvest_boundary_detection_challenge](https://github.com/geoaigroup/nasa_harvest_boundary_detection_challenge) -> the 4th place solution for NASA Harvest Field Boundary Detection Challenge on Zindi. · *The fourth-place score depends on challenge evaluation and the original environment.*

- 🟡 [rainforest-segmentation](https://github.com/jcblsn/rainforest-segmentation) -> Identifying and tracking deforestation in the Amazon Rainforest using state-of-the-art deep learning models and multispectral satellite imagery. · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [Delineate Anything: Resolution-Agnostic Field Boundary Delineation on Satellite Imagery](https://github.com/Lavreniuk/Delineate-Anything) · *Match the deployed model and input resolution to the annotated test fields behind the mAP table.*

- 🟡 [Semantic_segmentation_for_LCLUC](https://github.com/waterdmd/Semantic_segmentation_for_LCLUC) -> Semantic Segmentation for Simultaneous Crop and Land Cover Land Use Classification Using Multi-Temporal Landsat Imagery · *Recover the source scene partition used to score the land-cover predictions with F1.*

- 🟡 [boundary-sam](https://github.com/awadbahaa/boundary-sam) -> parcel boundary delineation using SAM, image embeddings and detail enhancement filters · *Recover the parcel reference set and prompting procedure used for IoU.*

- 🟢 [TOFMapper](https://github.com/Moerizzy/TOFMapper) -> a semantic segmentation tool for mapping and classifying Trees outside Forest in high resolution aerial images · *TOFMapper tree segmentation.*

- 🟡 [Mask-PSTIN](https://github.com/BruceKai/Mask-PSTIN) -> Improving crop type mapping by integrating LSTM with temporal random masking and pixel-set spatial information · *Confirm the crop label source and held-out dates used for validation accuracy.*

- 🟡 [paddy_identification](https://github.com/kayathri4/paddy_identification) -> Paddy Field Instance Segmentation using Multi-Temporal SAR Time Series · *The experimental inference path needs a fixed test geography and scoring protocol.*

- 🟡 [CropSight](https://github.com/rssiuiuc/CropSight) -> towards a large-scale operational framework for object-based crop type ground truth retrieval using street view and PlanetScope satellite imagery · *The national dataset release is pending. Reconstruct the original panorama selection to compare coverage.*

- 🟡 [ftw-prue](https://github.com/fieldsoftheworld/ftw-prue) -> PRUE: A Practical Recipe for Field Boundary Segmentation at Scale. · *The single-country launchers need to be matched to the full set of country partitions and cross-country aggregation.*

- 🔴 [agribound](https://github.com/montimaj/agribound) -> An AI-powered field boundary delineation toolkit combining satellite foundation models, embeddings, and global training data for accurate agricultural parcel/field boundary mapping. · *Only selected accounts can access the required Airbus imagery.*

- 🔴 [s2-forest-browning-monitoring](https://github.com/SamanthaBiegel/s2-forest-browning-monitoring) -> Monitoring forest browning using Sentinel-2 imagery. · *The required Swiss tree species raster is available by request.*

- [LacunaLabels](https://github.com/agroimpacts/lacunalabels) -> A region-wide, multi-year set of crop field boundary labels for Africa.

- 🟡 [Pseudo-fields](https://github.com/philipperufin/pseudo-fields/) -> Generating pseudo labels for satellite-based crop field delineatio. · *Match the pseudo-label sampling and DECODE model to the labelled field comparison.*

- 🔴 [JEDI](https://github.com/Kishor-Bhaumik/JEDI) -> code for paper: JEDI: JEPA-to-Edge Distillation for Efficient Cropland Segmentation from Satellite Imagery · *The authors explicitly exclude the checkpoint-inference and benchmarking utilities used for the reported figures and tables.*

- 🟡 [NAIP Farmland ResSAM](https://github.com/MohammadrezaNarimaniUCDavis/NAIP_Farmland_ResSAM) -> code for paper: Farmland Extent and Visible Boundary Mapping from 1 m NAIP Imagery Using Residual U-Net and Text-Prompted SAM 3 Refinement · *Confirm the tile-level scoring procedure for the selected Dice examples.*

- 🟢 [Fields of the Planet](https://github.com/taylor-geospatial/fields-of-the-planet) -> code and dataset for paper: Fields of the Planet: Field Boundary Mapping Beyond 10m · *Fields of the Planet PRUE+.*

- 🟡 [Cropland PAtteRNS](https://github.com/JoeMetc/CroplandPAtteRNS) -> code for paper: Cropland PAtteRNS: Parallel Dimensional Attention Networks and Attention to Dataset Disparity for Crop Segmentation in Satellite Imagery Time Series Data · *Resolve those before using the all-in-one runner on this variant.*

- 🟢 [1mCHM forest conservation](https://github.com/mldv/1mCHM-forest-conservation) -> U-Net workflow for predicting pixel-level boreal-forest conservation value from metre-resolution canopy-height models. Paper: Meter-resolution canopy height data alone can be used for predicting the conservation value of Boreal forests · *Canopy-height resolution comparison.*

- 🟡 [PGMpk-dl](https://github.com/friendszc/Plastic-Greenhouse-Mapping-Coupling-Prior-Knowledge-and-Deep-Learning-PGMpkdl) -> prior-knowledge pseudo-labelling and deep-learning pipeline for large-scale plastic-greenhouse extraction from Sentinel-1/2 imagery. Paper: A novel approach: Coupling prior knowledge and deep learning methods for large-scale plastic greenhouse extraction using Sentinel-1/2 data · *Confirm the greenhouse reference labels held out from pseudo-labelling.*

- 🟡 [CSA Field Boundary Segmentation](https://github.com/thuanhavan/CSA_Field_Boundary_Segmentation) -> scalable field-boundary extraction workflow combining seasonal Sentinel-2 imagery, Segment Anything, GIS post-processing and accuracy assessment across the Canadian Prairies · *Match the reference annotations and evaluation split to the chosen model.*

- 🟡 [desert-boundary](https://github.com/FaranIdo/desert-boundary) -> extracts desert-vegetation boundaries by projecting AlphaEarth embeddings onto an NDVI-supervised vegetation axis. Code for paper: Desert-Vegetation Boundary Detection via Projection of Self-Supervised Satellite Embeddings · *Identify the geographic reference line and sampling dates used by the metric script.*

- 🟡 [RFLUC-aef](https://github.com/TmtStss/rfluc-aef) -> country-level forest land-use mapping with Random Forest models, AlphaEarth embeddings and expert reference annotations. Code for paper: Leveraging satellite embeddings and national expert annotations for country-level forest land use mapping · *Recover the dated AlphaEarth features and reference labels used for validation.*

- [UT Austin GIScience Colloquium](https://github.com/isaaccorley/ut-austin-giscience-2026) -> Isaac Corley's October 2026 research talk on Fields of the World, global field-boundary mapping, spatial generalization and MIND, with slides and live demos.

- 🟡 [zero-shot-parcel-seg](https://github.com/joaocalist0/zero-shot-parcel-seg) -> combines vegetation enhancement and Segment Anything for zero-shot agricultural parcel instance delineation across Sentinel-2, PlanetScope and super-resolved imagery. Code for paper: Zero-Shot Parcel Instance Delineation in Fragmented Agricultural Landscapes: Cross-Source Evaluation and Structure-Aware Validation · *Identify the parcel subset and backbone used in the zero-shot comparison.*

### Segmentation - Water, coastlines, rivers & floods

- 🟡 [sat-water](https://github.com/busayojee/sat-water) -> Semantic segmentation of water bodies in satellite imagery, producing pixel-wise water masks from remote sensing images using a U-Net–style deep learning pipeline (data preparation, training, inference, and evaluation). · *Confirm the held-out water masks and the threshold used after inference.*

- [Houston_flooding](https://github.com/Lichtphyz/Houston_flooding) -> labeling each pixel as either flooded or not using data from Hurricane Harvey. Dataset consisted of pre and post flood images, and a ground truth floodwater mask was created using unsupervised clustering (with DBScan) of image pixels with human cluster verification/adjustment

- 🟡 [ml4floods](https://github.com/spaceml-org/ml4floods) -> An ecosystem of data, models and code pipelines to tackle flooding with ML · *Identify the WorldFloods release and evaluation masks used for the comparison.*

- 🟡 [floodmaps](https://github.com/davdma/floodmaps) -> an end-to-end pipeline and segmentation models for flood-water detection using Sentinel-1 SAR and Sentinel-2 multispectral imagery · *Verify which flood events were reserved for threshold selection and testing.*

- 🟡 [1st place solution for STAC Overflow: Map Floodwater from Radar Imagery hosted by Microsoft AI for Earth](https://github.com/sweetlhare/STAC-Overflow) -> combines Unet with Catboostclassifier, taking their maxima, not the average · *Match the winning submission and survey weights to the official competition score.*

- [hydra-floods](https://github.com/Servir-Mekong/hydra-floods) -> an open source Python application for downloading, processing, and delivering surface water maps derived from remote sensing data

- [CoastSat](https://github.com/kvos/CoastSat) -> tool for mapping coastlines which has an extension [CoastSeg](https://github.com/dbuscombe-usgs/CoastSeg) using segmentation models

- 🟡 [deepwatermap](https://github.com/isikdogan/deepwatermap) -> a deep model that segments water on multispectral images · *Establish the reference labels and evaluation cohort for a quantitative comparison.*

- [rivamap](https://github.com/isikdogan/rivamap) -> an automated river analysis and mapping engine

- 🟡 [deep-water](https://github.com/maxbeber/deep-water) -> track changes in water level · *Recover the 182 Sentinel-2 test images used for the ensemble comparison.*

- 🟡 [WatNet](https://github.com/xinluo2018/WatNet) -> A deep ConvNet for surface water mapping based on Sentinel-2 image, uses the [Earth Surface Water Dataset](https://zenodo.org/record/5205674#.YoMjyZPMK3I) · *Confirm the water masks and evaluation procedure following inference.*

- 🟡 [A-U-Net-for-Flood-Extent-Mapping](https://github.com/jorgemspereira/A-U-Net-for-Flood-Extent-Mapping) · *Confirm the held-out image sample and threshold for the U-Net masks.*

- 🟡 [floatingobjects](https://github.com/ESA-PhiLab/floatingobjects) -> TOWARDS DETECTING FLOATING OBJECTS ON A GLOBAL SCALE WITHLEARNED SPATIAL FEATURES USING SENTINEL 2. Uses U-Net & pytorch · *Identify the floating-object image release expected by the predictor.*

- 🟡 [SpaceNet8](https://github.com/SpaceNetChallenge/SpaceNet8) -> baseline Unet solution to detect flooded roads and buildings · *The official competition test score requires external evaluation.*

- 🟡 [dlsim](https://github.com/nyokoya/dlsim) -> Breaking the Limits of Remote Sensing by Simulation and Deep Learning for Flood and Debris Flow Mapping · *Confirm the NK2017 evaluation subset and aggregation method.*

- 🟡 [Water-HRNet](https://github.com/faye0078/Water-Extraction) -> HRNet trained on Sentinel 2 · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [semantic segmentation model to identify newly developed or flooded land](https://github.com/Azure/pixel_level_land_classification) using NAIP imagery provided by the Chesapeake Conservancy, training on MS Azure · *Confirm the hosted training script versions and evaluation tiles.*

- 🟡 [BandNet](https://github.com/IamShubhamGupto/BandNet) -> Analysis and application of multispectral data for water segmentation using machine learning. Uses Sentinel-2 data · *Match the pretrained model and input bands to the held-out water labels.*

- 🟢 [mmflood](https://github.com/edornd/mmflood) -> MMFlood: A Multimodal Dataset for Flood Delineation From Satellite Imagery (Sentinel 1 SAR) · *MMFlood binary segmentation.*

- 🟡 [Urban_flooding](https://github.com/omarseleem92/Urban_flooding) -> Towards transferable data-driven models to predict urban pluvial flood water depth in Berlin, Germany · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [MECNet](https://github.com/zhilyzhang/MECNet) -> Rich CNN features for water-body segmentation from very high resolution aerial and satellite imagery · *Identify the held-out labels and metric computation after prediction.*

- 🟡 [SWRNET](https://github.com/trongan93/swrnet) -> A Deep Learning Approach for Small Surface Water Area Recognition Onboard Satellite · *Match the evaluation split and reference labels to the selected model weights.*

- 🟡 [elwha-segmentation](https://github.com/StefanTodoran/elwha-segmentation) -> fine-tuning Meta's Segment Anything (SAM) for bird's eye view river pixel segmentation · *Identify the held-out imagery and mask scoring procedure for the fine-tuned SAM checkpoint.*

- 🟡 [RiverSnap](https://github.com/ArminMoghimi/RiverSnap) -> code for paper: A Comparative Performance Analysis of Popular Deep Learning Models and Segment Anything Model (SAM) for River Water Segmentation in Close-Range Remote Sensing Imagery · *Match the citizen-science image sample and evaluation labels to the fine-tuned model.*

- 🟡 [SAR-water-segmentation](https://github.com/myeungun/SAR-water-segmentation) -> Deep Learning based Water Segmentation Using KOMPSAT-5 SAR Images · *Match the water reference masks and test scenes to the reported model.*

- 🟡 [TerraMind-Flood](https://github.com/R1-AK/terramind-flood) -> DEM-Enhanced Flood Detection with Physics-Aware Learning, applied to Sen1Flood11 · *Identify the exact countries and checkpoint used for the reported flood result.*

- 🟢 [Prithvi-CAFE](https://github.com/Sk-2103/Prithvi-CAFE) -> Transformer-based global reasoning (Prithvi-EO-2.0) with CNN-based local spatial sensitivity, enabling high-resolution, reliable flood inundation mapping across multi-channel/sensor inputs, applied to Sen1Flood11 · *Prithvi-CAFE Bolivia evaluation.*

- 🟡 [SMAGNet](https://github.com/ASUcicilab/SMAGNet) -> A Spatially Masked Adaptive Gated Network for Multimodal Post-Flood Water Extent Mapping using SAR and Incomplete Multispectral Data. Uses c2smsfloods dataset · *Match the checkpoint and reference annotations to the reported score.*

- 🟡 [IBM BlueSky Challenge - ZeroFlood](https://github.com/oroikono/IBM-BlueSky-Challenge-ZeroFlood) · *Identify the final flood scoring procedure and challenge partition.*

- 🟡 [OmniWaterMask-training](https://github.com/DPIRD-DMA/OmniWaterMask-training) -> Training code for the deep learning model used in [OmniWaterMask](https://github.com/DPIRD-DMA/OmniWaterMask) - a Python library for detecting water bodies in satellite and aerial imagery. · *Match the FLAIR mosaic split to the reference masks used to evaluate the released model.*

- 🟡 [utae-water-segmentation](https://github.com/khlaifiabilel/utae-water-segmentation) -> UTAE-PAPS model for water/land segmentation using Sentinel-1 and Sentinel-2 data with IBM Granite flood detection dataset · *The dataset test checks structure but does not establish the reported segmentation metric.*

- 🟢 [Flood-Mapping](https://github.com/taylor-millin-reade/Flood-Mapping) -> self-contained Sentinel-1, Sentinel-2, and dual-encoder fusion pipelines for training and comparing flood-segmentation models on STURM-Fusion-24. · *Sturm Sentinel-1 flood mapping.*

- 🔴 [MSSFNet](https://github.com/Harsh-M1/MSSFNet) -> spatial-spectral and multiscale-attention network with the CHN-YE7-FRA dataset for extracting offshore floating-raft aquaculture from Sentinel-2 imagery · *The release contains the encoder and network modules but no training or scoring driver.*

- 🟡 [Prithvi Coastal Habitat Mapping](https://github.com/ClarkCGA/prithvi-coastal-habitat-mapping) -> Prithvi fine-tuning and evaluation under limited-data and domain-shift scenarios for coastal-habitat segmentation. Paper: Assessing the Robustness of Prithvi Geospatial Foundation Model for Coastal Habitat Mapping under Data Availability and Domain Shift Scenarios · *Trace the held-out sites and selection of the checkpoint for each data-availability scenario.*

- [Prairies Wetland Prediction](https://github.com/thuanhavan/Prairies-Wetland-Prediction) -> workflow for predicting wetland soils across Canadian Prairie croplands from Ducks Unlimited survey labels and Sentinel-1/2, terrain, soil and climate predictors

- 🟡 [SAMWater](https://github.com/zkang-CN/SAMWater) -> surface-water mapping using SAM3 text prompts, prompt-based boundary refinement and Water-IoU LoRA adaptation without ground-truth masks. Code for paper: SAMWater: a prompt-guided multimodal framework for transferable water mapping with the segment anything model · *Match the water reference masks and test scenes to the reported model.*

### Segmentation - Fire, smoke & burn areas

- 🟡 [Iberian burned-area mapping benchmark](https://github.com/hzsrbi/iberian-burned-area-mapping-benchmark) -> Compares Sentinel-1/2 inputs and Random Forest, U-Net, Siamese and Prithvi methods on held-out fire events in Spain and Portugal. · *The notebook workflow expects a specific source fire polygon file that readers must assemble separately.*

- 🟡 [SatelliteVu-AWS-Disaster-Response-Hackathon](https://github.com/SatelliteVu/SatelliteVu-AWS-Disaster-Response-Hackathon) -> fire spread prediction using classical ML & deep learning · *Match the fire labels and patch sampling to the quoted baseline.*

- 🟡 [A Practical Method for High-Resolution Burned Area Monitoring Using Sentinel-2 and VIIRS](https://github.com/mnpinto/FireHR) · *Reconstruct the authenticated imagery export and reference fire regions for the study.*

- 🟡 [IndustrialSmokePlumeDetection](https://github.com/HSG-AIML/IndustrialSmokePlumeDetection) -> using Sentinel-2 & a modified ResNet-50 · *The guide specifies grouping by location but does not identify the assignment of each location to a fold.*

- 🟡 [burned-area-detection](https://github.com/dymaxionlabs/burned-area-detection) -> uses Sentinel-2 · *Preserve the scene ordering and patch assignments for the same holdout.*

- 🟡 [rescue](https://github.com/dbdmg/rescue) -> Attention to fires: multi-channel deep-learning models for wildfire severity prediction · *Reconstruct the request-only archive from the listed locations and dates.*

- 🟡 [smoke_segmentation](https://github.com/jeffwen/smoke_segmentation) -> Segmenting smoke plumes and predicting density from GOES imagery · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [wildfire-detection](https://github.com/amanbasu/wildfire-detection) -> Using Vision Transformers for enhanced wildfire detection in satellite images · *Match the checkpoint and exact test image list to the model comparison.*

- 🟡 [Burned_Area_Detection](https://github.com/prhuppertz/Burned_Area_Detection) -> Detecting Burned Areas with Sentinel-2 data · *Preserve the split artefact and imagery release used for the reported comparison.*

- 🟡 [burned-area-baseline](https://github.com/lccol/burned-area-baseline) -> baseline unet model accompanying the Satellite Burned Area Dataset (Sentinel 1 & 2) · *Identify the threshold and reference masks for the burned-area baseline.*

- 🟡 [burned-area-seg](https://github.com/links-ads/burned-area-seg) -> Burned area segmentation from Sentinel-2 using multi-task learning · *Confirm the launch configuration and reference masks used for the burned-area comparison.*

- 🟡 [chabud2023](https://github.com/developmentseed/chabud2023) -> Change detection for Burned area Delineation (ChaBuD) ECML/PKDD 2023 challenge · *The final challenge result needs the competition scoring procedure.*

- 🟡 [Post Wildfire Burnt-up Detection using Siamese-UNet](https://github.com/kavyagupta/chabud) -> on Chadbud dataset · *Verify which fire events and dates were held out for scoring.*

- 🟡 [vit-burned-detection](https://github.com/DarthReca/vit-burned-detection) -> Vision transformers in burned area delineation · *Confirm which training components are complete in the partial release.*

- 🟡 [ai4good25-wildfire](https://github.com/VSainteuf/ai4good25-wildfire) -> AI4GOOD Class Fall 2025 : Wildfire spread prediction project · *Match the course baseline’s training configuration and fire split to the reference run.*

- 🟡 [wildfire-lora-gfm](https://github.com/alishibli97/wildfire-lora-gfm) -> adapting large Earth-Observation foundation models · *Identify the original fire imagery and labels for split 1.*
(Prithvi-v2, TerraMind, DINOv3) using LoRA, to detect wildfire burned areas from bi-temporal (pre-fire / post-fire) Sentinel-2 imagery.

- 🟢 [TMB-S3](https://github.com/links-ads/tmb-s3) -> code for paper: Temporal Modelling for Burn Scars on Sentinel-3 · *Table I burned-area F1.*

- 🟡 [FireScope](https://github.com/insait-institute/FireScope) -> wildfire-risk raster prediction using a chain-of-thought oracle, with training, evaluation, and ablation code. Paper: FireScope: Wildfire Risk Raster Prediction with a Chain-of-Thought Oracle · *Confirm the fire event partition and model selection used for evaluation.*

### Segmentation - Landslides

- 🟡 [landslide-sar-unet](https://github.com/iprapas/landslide-sar-unet) -> Deep Learning for Rapid Landslide Detection using Synthetic Aperture Radar (SAR) Datacubes · *Confirm which landslide events were held out during evaluation.*

- 🟡 [landslide-mapping-with-cnn](https://github.com/nprksh/landslide-mapping-with-cnn) -> A new strategy to map landslides with a generalized convolutional neural network · *Recover the held-out events and mask scoring procedure behind the notebook predictions.*

- 🟡 [Landslide-mapping-on-SAR-data-by-Attention-U-Net](https://github.com/lorenzonava96/Landslide-mapping-on-SAR-data-by-Attention-U-Net) -> Rapid Mapping of landslide on SAR data by Attention U-net · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [SAR-landslide-detection-pretraining](https://github.com/VMBoehm/SAR-landslide-detection-pretraining) -> SAR-based landslide classification pretraining leads to better segmentation · *Match the landslide preprocessing run to the held-out event list.*

- 🟡 [Landslide mapping from Sentinel-2 imagery through change detection](https://github.com/links-ads/igarss-landslide-delineation) · *Freeze the selected acquisition dates and landslide partition for comparison.*

- 🟡 [landslide4sense-solution](https://github.com/iamtekson/landslide4sense-solution) -> solution of Tek Kshetri · *Confirm the test-label access and scoring route for the challenge result.*

- 🟡 [DiGATe-UNet-LandSlide-Segmentation](https://github.com/mishaown/DiGATe-UNet-LandSlide-Segmentation) -> Lightweight Dual-Stream Framework for Landslide Segmentation · *Match the paired source images and split to the desired landslide test result.*

- 🟡 [Erosion-detection](https://github.com/Andrii-Radyhin/Erosion-detection) -> using Sentinel-2 to detect erosion · *The test script shows predictions but the quantitative comparison protocol remains unclear.*

### Segmentation - Glaciers

- 🟡 [HED-UNet](https://github.com/khdlr/HED-UNet) -> a model for simultaneous semantic segmentation and edge detection, examples provided are glacier fronts and building footprints using the Inria Aerial Image Labeling dataset · *Confirm which tiles and boundary masks were held out during training.*

- 🟡 [glacier_mapping](https://github.com/krisrs1128/glacier_mapping) -> Mapping glaciers in the Hindu Kush Himalaya, Landsat 7 images, Shapefile labels of the glaciers, Unet with dropout · *Match the glacier masks and held-out regions to the test configuration.*

- 🟡 [GlacierSemanticSegmentation](https://github.com/n9Mtq4/GlacierSemanticSegmentation) · *Confirm which glacier scenes supplied the training and validation patches in the notebook.*

- 🟡 [Antarctic-fracture-detection](https://github.com/chingyaolai/Antarctic-fracture-detection) -> uses UNet with the MODIS Mosaic of Antarctica to detect surface fractures · *Match chip boundaries and validation assignments to the figure.*

- 🟡 [sentinel_lakeice](https://github.com/prs-eth/sentinel_lakeice) -> Lake Ice Detection from Sentinel-1 SAR with Deep Learning · *Rebuild the exact Earth Engine lake scenes used for the comparison.*

- 🟡 [MCD-Net](https://github.com/Lyra-alpha/MCD-Net) -> a lightweight deep learning framework for optical-only moraine segmentation · *Confirm the VOC-style image lists and averaging convention for precision.*

- 🟡 [landslides_segmentation](https://github.com/Eb3ls/landslides_segmentation) -> super-resolution and segmentation of multispectral Sentinel-2 satellite imagery, applied to landslide monitoring in Italian municipalities. · *Training is documented but the authors report that the original configs and checkpoints are unavailable.*

- 🟢 [GlacierCastAI](https://github.com/Arun-K-Ram/GlacierCastAI) -> forecasts glacier boundary retreat from Landsat time series, ERA5 climate data and Copernicus DEM terrain features using a multimodal ConvLSTM model · *GlacierCastAI experiment 005.*

### Segmentation - methane

- 🟡 [Methane-detection-from-hyperspectral-imagery](https://github.com/satish1901/Methane-detection-from-hyperspectral-imagery) -> Deep Remote Sensing Methods for Methane Detection in Overhead Hyperspectral Imagery · *Identify the plume masks and acquisition dates used for testing.*

- 🟡 [methane-emission-project](https://github.com/stlbnmaria/methane-emission-project) -> Classification CNNs was combined in an ensemble approach with traditional methods on tabular data · *The official submission score depends on competition evaluation.*

- 🟡 [CH4Net](https://github.com/annavaughan/CH4Net) -> A fast, simple model for detection of methane plumes using sentinel-2 · *Confirm the PyTorch version and dependencies used for training.*

- 🟢 [STARCOP: Semantic Segmentation of Methane Plumes with Hyperspectral Machine Learning models](https://github.com/spaceml-org/STARCOP) · *STARCOP standard methane segmentation.*

- 🟡 [Project-Eucalyptus](https://github.com/Orbio-Earth/Project-Eucalyptus) -> pipelines for satellite-based methane detection. Includes trained segmentation models, a synthetic plume generator, and benchmarking tools for Sentinel-2, Landsat 8/9, and EMIT. · *Match the simulated plume sampling and class balance to the held-out sensor scenes.*

- 🟡 [plume-hunter: Towards Methane Detection On Board Satellites ](https://github.com/spaceml-org/plume-hunter) · *Match the orthorectification choice, normalisation and held-out plume masks to the chosen evaluation.*

- 🟡 [SB-SHOT](https://github.com/ayushprd/gfm-methane-domain-shift) -> spatially aware test-time adaptation for geographic domain shift in satellite methane-plume segmentation, with seven comparison methods. · *Reconstruct the L2A temporal split from the separately maintained source instructions.*

### Segmentation - Other environmental

- 🟡 [Detection of Open Landfills](https://github.com/dymaxionlabs/basurales) -> uses Sentinel-2 to detect large changes in the Normalized Burn Ratio (NBR) · *Recover the validation samples used for model selection before comparing the prediction notebook.*

- 🟡 [sea_ice_remote_sensing](https://github.com/sum1lim/sea_ice_remote_sensing) -> Sea Ice Concentration classification · *Confirm the held-out ice observations and evaluation dates.*

- 🟡 [EddyNet](https://github.com/redouanelg/EddyNet) -> A Deep Neural Network For Pixel-Wise Classification of Oceanic Eddies · *Confirm the Keras version and dependencies used for training.*

- 🟡 [schisto-vegetation](https://github.com/deleo-lab/schisto-vegetation) -> Deep Learning Segmentation of Satellite Imagery Identifies Aquatic Vegetation Associated with Snail Intermediate Hosts of Schistosomiasis in Senegal, Africa · *Match the vegetation layers and sampling period to the study locations.*

- 🟡 [Earthformer](https://github.com/amazon-science/earth-forecasting-transformer) -> Exploring space-time transformers for earth system forecasting · *Resolve the validation split and checkpoint for the chosen forecast horizon.*

- 🟡 [weather4cast-2022](https://github.com/iarai/weather4cast-2022) -> Unet-3D baseline model for Weather4cast Rain Movie Prediction competition · *Competition access and an external test procedure are required to compare the official F1 score.*

- 🟡 [WeatherFusionNet](https://github.com/Datalab-FIT-CTU/weather4cast-2022) -> Predicting Precipitation from Satellite Data. weather4cast-2022 1st place solution · *The official competition test score requires external evaluation.*

- 🔴 [marinedebrisdetector](https://github.com/MarcCoru/marinedebrisdetector) -> Large-scale Detection of Marine Debris in Coastal Areas with Sentinel-2 · *The maintainer moved the hosted data behind an email request.*

- 🟡 [kaggle-identify-contrails-4th](https://github.com/selimsef/kaggle-identify-contrails-4th) -> 4th place Solution, Google Research - Identify Contrails to Reduce Global Warming · *The competition ranking depends on a private test set.*

- 🟡 [MineSegSAT](https://github.com/macdonaldezra/MineSegSAT) -> An automated system to evaluate mining disturbed area extents from Sentinel-2 imagery · *Connect the example training YAML to the held-out mine sites and scoring step.*

- 🟡 [asos](https://gitlab.jsc.fz-juelich.de/kiste/asos) -> Recognizing protected and anthropogenic patterns in landscapes using interpretable machine learning and satellite imagery · *Confirm the exact partition and metric for the selected experiment.*

- 🟡 [SinkSAM](https://github.com/osherr1996/SinkSAM) -> Knowledge-Driven Self-Supervised Sinkhole Segmentation Using Topographic Priors and Segment Anything Model · *Recover the annotation files referenced by the local paths and the prompts used to calculate IoU.*

- 🟡 [SENSE](https://github.com/kailaisun/GenAI4Urban-Energy/) -> Satellite-based ENergy Synthesis for Sustainable Environment · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [Automatic Mine Segmentation](https://github.com/SimonJasansky/mine-segmentation) -> compares visual foundation models including Clay and SAMGeo with custom-trained models for semantic segmentation of mining areas in Sentinel-2 imagery · *Match the mine labels and geographic partition to the trained model.*

### Segmentation - Roads & sidewalks
Extracting roads is challenging due to the occlusions caused by other objects and the complex traffic environment

- 🟢 [ChesapeakeRSC](https://github.com/isaaccorley/ChesapeakeRSC) -> segmentation to extract roads from the background but are additionally evaluated by how they perform on the "Tree Canopy Over Road" class · *ChesapeakeRSC road segmentation.*

- 🟡 [ML_EPFL_Project_2](https://github.com/LucasBrazCappelo/ML_EPFL_Project_2) -> U-Net in Pytorch to perform semantic segmentation of roads on satellite images · *Confirm the scoring route for the 50 road test images.*

- 🟡 [Winning Solutions from SpaceNet Road Detection and Routing Challenge](https://github.com/SpaceNetChallenge/RoadDetector) · *Confirm the submission and scoring procedure used for the competition result.*


- [awesome-deep-map](https://github.com/antran89/awesome-deep-map) -> A curated list of resources dedicated to deep learning / computer vision algorithms for mapping. The mapping problems include road network inference, building footprint extraction, etc.

- 🟡 [RoadTracer: Automatic Extraction of Road Networks from Aerial Images](https://github.com/mitroadmaps/roadtracer) -> uses an iterative search process guided by a CNN-based decision function to derive the road network graph directly from the output of the CNN · *Confirm the model checkpoint and graph extraction settings used to generate the Chicago prediction.*

- 🟡 [road_detection_mtl](https://github.com/ntelo007/road_detection_mtl) -> Road Detection using a multi-task Learning technique to improve the performance of the road detection task by incorporating prior knowledge constraints, uses the SpaceNet Roads Dataset · *Confirm which road and auxiliary labels belong to each partition.*

- 🟡 [road_connectivity](https://github.com/anilbatra2185/road_connectivity) -> Improved Road Connectivity by Joint Learning of Orientation and Segmentation (CVPR2019) · *Reconstruct the compatible software stack for graph scoring.*

- 🟡 [SPIN_RoadMapper](https://github.com/wgcban/SPIN_RoadMapper) -> Extracting Roads from Aerial Images via Spatial and Interaction Space Graph Reasoning for Autonomous Driving · *Confirm how predicted road masks are compared with the reference network.*

- 🟡 [road_extraction_remote_sensing](https://github.com/jiankang1991/road_extraction_remote_sensing) *(Confirm the PyTorch version and dependencies used for training)* -> pytorch implementation, CVPR2018 DeepGlobe Road Extraction Challenge submission. See also 🟡 [DeepGlobe-Road-Extraction-Challenge](https://github.com/zlckanata/DeepGlobe-Road-Extraction-Challenge) *(The conversion from predictions to the benchmark road score remains unclear)*

- 🟡 [RoadDetections dataset by Microsoft](https://github.com/microsoft/RoadDetections) · *The global mileage result requires the original coverage and postprocessing snapshot.*

- 🟢 [CoANet](https://github.com/mj129/CoANet) -> Connectivity Attention Network for Road Extraction From Satellite Imagery. The CoA module incorporates graphical information to ensure the connectivity of roads are better preserved · *CoANet DeepGlobe roads.*

- [Satellite Imagery Road Segmentation](https://medium.com/@nithishmailme/satellite-imagery-road-segmentation-ad2964dc3812) -> intro article on Medium using the kaggle [Massachusetts Roads Dataset](https://www.kaggle.com/datasets/balraj98/massachusetts-roads-dataset)

- [Label-Pixels](https://github.com/venkanna37/Label-Pixels) -> for semantic segmentation of roads and other features

- 🟡 [Satellite-image-road-extraction](https://github.com/amanhari-projects/Satellite-image-road-extraction) -> Road Extraction by Deep Residual U-Net · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [road_building_extraction](https://github.com/jeffwen/road_building_extraction) -> Pytorch implementation of U-Net architecture for road and building extraction · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [RCFSNet](https://github.com/CVer-Yang/RCFSNet) -> Road Extraction From Satellite Imagery by Road Context and Full-Stage Feature · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [SGCN](https://github.com/tist0bsc/SGCN) -> Split Depth-Wise Separable Graph-Convolution Network for Road Extraction in Complex Environments From High-Resolution Remote-Sensing Images · *Match the held-out road masks and preprocessing to the selected trained model.*

- 🟡 [ASPN](https://github.com/pshams55/ASPN) -> Road Segmentation for Remote Sensing Images using Adversarial Spatial Pyramid Networks · *Confirm the source and target partitions used for road adaptation.*

- 🟡 [cresi](https://github.com/avanetten/cresi) -> Road network extraction from satellite imagery, with speed and travel time estimates · *Match the generated folds and road graph conversion to the scoring run.*

- 🟡 [D-LinkNet](https://github.com/NekoApocalypse/road-extraction-d-linknet) -> LinkNet with Pretrained Encoder and Dilated Convolution for High Resolution Satellite Imagery Road Extraction · *Confirm the exact masks and local scoring or competition submission behind the reported score.*

- 🟡 [Sat2Graph](https://github.com/songtaohe/Sat2Graph) -> Road Graph Extraction through Graph-Tensor Encoding · *Distinguish the 20-city model variant and the graph evaluation settings.*

- 🟡 [RoadTracer-M](https://github.com/astro-ck/RoadTracer-M) -> Road Network Extraction from Satellite Images Using CNN Based Segmentation and Tracing · *Confirm the held-out road graphs and scoring protocol.*

- 🟡 [ScRoadExtractor](https://github.com/weiyao1996/ScRoadExtractor) -> Scribble-based Weakly Supervised Deep Learning for Road Surface Extraction from Remote Sensing Images · *Confirm the exact scribble annotations and split before reproducing training.*

- 🟡 [RoadDA](https://github.com/LANMNG/RoadDA) -> Stagewise Unsupervised Domain Adaptation with Adversarial Self-Training for Road Segmentation of Remote Sensing Images · *Identify the target road tiles retained for the adaptation evaluation.*

- 🟡 [DeepSegmentor](https://github.com/yhlleo/DeepSegmentor) -> A Pytorch implementation of DeepCrack and RoadNet projects · *The CRF refinement stage is marked as forthcoming. The base segmentation run has a different scope.*

- 🟡 [Cascaded Residual Attention Enhanced Road Extraction from Remote Sensing Images](https://github.com/liaochengcsu/Cascade_Residual_Attention_Enhanced_for_Refinement_Road_Extraction) · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [NL-LinkNet](https://github.com/SIAnalytics/nia-road-baseline) -> Toward Lighter but More Accurate Road Extraction with Non-Local Operations · *Recreate the generated road-validation image list.*

- 🟡 [IRSR-net](https://github.com/yangzhen1252/IRSR-net) -> Lightweight Remote Sensing Road Detection Network · *Match the road network and detection scripts to the training configuration and labelled test tiles.*

- [hironex](https://github.com/johannesuhl/hironex) -> A python tool for automatic, fully unsupervised extraction of historical road networks from historical maps

- 🟡 [Road_detection_model](https://github.com/JonasImazon/Road_detection_model) -> Mapping Roads in the Brazilian Amazon with Artificial Intelligence and Sentinel-2 · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [DTnet](https://github.com/huzican695/DTnet) -> Road detection via a dual-task network based on cross-layer graph fusion modules · *The main script scores every five epochs. Identify the image, road and edge label sets behind its local paths.*

- 🟡 [Automatic-Road-Extraction-from-Historical-Maps-using-Deep-Learning-Techniques](https://github.com/UrbanOccupationsOETR/Automatic-Road-Extraction-from-Historical-Maps-using-Deep-Learning-Techniques) -> Automatic Road Extraction from Historical Maps using Deep Learning Techniques · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [Istanbul_Dataset](https://github.com/TolgaBkm/Istanbul_Dataset) -> segmentation on the Istanbul, Inria and Massachusetts datasets · *Match the inference checkpoint to the labelled evaluation partition and scoring command.*

- 🟡 [D-LinkNet](https://github.com/ShenweiXie/D-LinkNet) -> 1st place solution in DeepGlobe Road Extraction Challenge · *The first-place result requires the original challenge evaluation.*

- 🟡 [PaRK-Detect](https://github.com/ShenweiXie/PaRK-Detect) -> PaRK-Detect: Towards Efficient Multi-Task Satellite Imagery Road Extraction via Patch-Wise Keypoints Detection · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [tile2net](https://github.com/VIDA-NYU/tile2net) -> Mapping the walk: A scalable computer vision approach for generating sidewalk network datasets from aerial imagery · *Match the segmentation weights to the held-out streets and network evaluation procedure.*

- 🟢 [sam_road](https://github.com/htcr/sam_road) -> Segment Anything Model (SAM) for large-scale, vectorized road network extraction from aerial imagery. · *SAM-Road CityScale.*

- 🟡 [LRDNet](https://github.com/dyl96/LRDNet) -> A Lightweight Road Detection Algorithm Based on Multiscale Convolutional Attention Network and Coupled Decoder Head · *Confirm how predicted road masks are compared with the reference network.*

- 🟡 [Fine–Grained Extraction of Road Networks via Joint Learning of Connectivity and Segmentation](https://github.com/YXu556/RoadExtraction) -> uses SpaceNet 3 dataset · *Confirm how predicted road masks are compared with the reference network.*

- 🟢 [Satellite-Image-Road-Segmentation](https://github.com/aavek/Satellite-Image-Road-Segmentation) -> Graph Reasoned Multi-Scale Road Segmentation in Remote Sensing Imagery · *ConvNeXt UPerNet DGCN on DeepGlobe roads.*

- 🟡 [PathFinder](https://github.com/Oraegbuayomide10/PathFinder) -> A Foundation Model for Road Mapping in Support of United Nations Humanitarian Affairs · *Confirm the exact evaluation image list and matching model version for the plotted result.*

### Segmentation - Buildings & rooftops

- 🟡 [Road and Building Semantic Segmentation in Satellite Imagery](https://github.com/Paulymorphous/Road-Segmentation) uses U-Net on the Massachusetts Roads Dataset & keras · *Retain the exclusion list and test indices to compare the trained model.*

- [find unauthorized constructions using aerial photography](https://medium.com/towards-artificial-intelligence/find-unauthorized-constructions-using-aerial-photography-and-deep-learning-with-code-part-2-b56ca80c8c99) -> [Dataset creation](https://pub.towardsai.net/find-unauthorized-constructions-using-aerial-photography-and-deep-learning-with-code-part-1-6d3ca7ff6fa0)

- 🟡 [SRBuildSeg](https://github.com/xian1234/SRBuildSeg) -> Making low-resolution satellite images reborn: a deep learning approach for super-resolution building extraction · *Match the reconstructed images to the held-out building masks.*


- 🟡 [automated-building-detection](https://github.com/rodekruis/automated-building-detection) -> Input: very-high-resolution (<= 0.5 m/pixel) RGB satellite images. Output: buildings in vector format (geojson), to be used in digital map products. Built on top of robosat and robosat.pink. · *Identify the exact footprint subset and mask threshold for the reported IoU.*

- 🟡 [JointNet-A-Common-Neural-Network-for-Road-and-Building-Extraction](https://github.com/ThomasWangWeiHong/JointNet-A-Common-Neural-Network-for-Road-and-Building-Extraction) · *Map the local dataset directories to the published training and scoring splits.*

- [Mapping Africa’s Buildings with Satellite Imagery: Google AI blog post](https://ai.googleblog.com/2021/07/mapping-africas-buildings-with.html). See the [open-buildings](https://sites.research.google/open-buildings/) dataset

- 🟡 [nz_convnet](https://github.com/weiji14/nz_convnet) -> A U-net based ConvNet for New Zealand imagery to classify building outlines · *Reassemble the original LINZ sheet selection and train/test geography for the notebook.*

- 🟡 [polycnn](https://github.com/Lydorn/polycnn) -> End-to-End Learning of Polygons for Remote Sensing Image Classification · *Confirm the polygon annotations and evaluation split behind the final model.*

- 🟡 [spacenet_building_detection](https://github.com/motokimura/spacenet_building_detection) solution by [motokimura](https://github.com/motokimura) using Unet · *Match the SpaceNet processing run to its held-out building labels.*

- 🟡 [Semantic-segmentation repo by fuweifu-vtoo](https://github.com/fuweifu-vtoo/Semantic-segmentation) -> uses pytorch and the [Massachusetts Buildings & Roads Datasets](https://www.cs.toronto.edu/~vmnih/data/) · *The author describes using a substitute image collection. Confirm the held-out tiles for each architecture.*

- [Extracting buildings and roads from AWS Open Data using Amazon SageMaker](https://aws.amazon.com/blogs/machine-learning/extracting-buildings-and-roads-from-aws-open-data-using-amazon-sagemaker/) -> With [repo](https://github.com/aws-samples/aws-open-data-satellite-lidar-tutorial)

- [TF-SegNet](https://github.com/mathildor/TF-SegNet) -> AirNet is a segmentation network based on SegNet, but with some modifications

- 🟡 [rgb-footprint-extract](https://github.com/aatifjiwani/rgb-footprint-extract) -> a Semantic Segmentation Network for Urban-Scale Building Footprint Extraction Using RGB Satellite Imagery, DeepLavV3+ module with a Dilated ResNet C42 backbone · *Confirm the footprint tiles and checkpoint used for validation.*

- 🟡 [SpaceNetExploration](https://github.com/yangsiyu007/SpaceNetExploration) -> A sample project demonstrating how to extract building footprints from satellite images using a semantic segmentation model. Data from the SpaceNet Challenge · *Reconstruct the exact scene split and proposal generation settings for the comparison.*

- [Rooftop-Instance-Segmentation](https://github.com/MasterSkepticista/Rooftop-Instance-Segmentation) -> VGG-16, Instance Segmentation, uses the Airs dataset

- 🟡 [solar-farms-mapping](https://github.com/microsoft/solar-farms-mapping) -> An Artificial Intelligence Dataset for Solar Energy Locations in India · *Recover the reference solar-farm polygons and held-out regions.*

- 🟢 [poultry-cafos](https://github.com/microsoft/poultry-cafos) -> This repo contains code for detecting poultry barns from high-resolution aerial imagery and an accompanying dataset of predicted barns over the United States · *Poultry barn segmentation sweep.*

- 🟡 [ssai-cnn](https://github.com/mitmul/ssai-cnn) -> This is an implementation of Volodymyr Mnih's dissertation methods on his Massachusetts road & building dataset · *Confirm the labelled sample and held-out scene IDs used to calculate accuracy.*

- 🟡 [Remote-sensing-building-extraction-to-3D-model-using-Paddle-and-Grasshopper](https://github.com/Youssef-Harby/Remote-sensing-building-extraction-to-3D-model-using-Paddle-and-Grasshopper) · *The exact subsequent assignment behind the 910-image evaluation needs reconstruction.*

- 🟡 [segmentation-enhanced-resunet](https://github.com/tranleanh/segmentation-enhanced-resunet) -> Urban building extraction in Daejeon region using Modified Residual U-Net (Modified ResUnet) and applying post-processing · *Locate the full labelled Daejeon imagery and split used beyond the sample crops.*

- 🟡 [Mask RCNN for Spacenet Off Nadir Building Detection](https://github.com/ashnair1/Mask-RCNN-for-Off-Nadir-Building-Detection) · *The COCO area ranges and detection caps need adjustment.*

- 🟡 [GRSL_BFE_MA](https://github.com/jiankang1991/GRSL_BFE_MA) -> Deep Learning-based Building Footprint Extraction with Missing Annotations using a novel loss function · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [FER-CNN](https://github.com/runnergirl13/FER-CNN) -> Detection, Classification and Boundary Regularization of Buildings in Satellite Imagery Using Faster Edge Region Convolutional Neural Networks · *Identify the evaluation image list and feature extraction checkpoint.*

- 🟡 [Vector-Map-Generation-from-Aerial-Imagery-using-Deep-Learning-GeoSpatial-UNET](https://github.com/ManishSahu53/Vector-Map-Generation-from-Aerial-Imagery-using-Deep-Learning-GeoSpatial-UNET) -> applied to geo-referenced images which are very large size > 10k x 10k pixels · *Establish which scenes formed the 15% validation set and which vector scoring settings were used.*

- 🟡 [building-footprint-segmentation](https://github.com/fuzailpalnak/building-footprint-segmentation) -> pip installable library to train building footprint segmentation on satellite and aerial imagery, applied to Massachusetts Buildings Dataset and Inria Aerial Image Labeling Dataset · *Specify which original images contribute to each partition so neighbouring patches do not change the comparison.*

- [FCNN-example](https://github.com/emredog/FCNN-example) -> overfit to a given single image to detect houses

- [SAT2LOD2](https://github.com/gdaosu/lod2buildingmodel) -> an open-source, python-based GUI-enabled software that takes the satellite images as inputs and returns LoD2 building models as outputs

- 🟡 [SatFootprint](https://github.com/PriyanK7n/SatFootprint) -> building segmentation on the Spacenet 7 dataset · *The model and public test imagery are linked. Confirm the label source and scoring route for the test comparison.*

- 🟢 [Building-Detection](https://github.com/EL-BID/Building-Detection) -> Raster Vision experiment to train a model to detect buildings from satellite imagery in three cities in Latin America · *Raster Vision building detection F1.*

- 🟡 [Multi-building-tracker](https://github.com/sebasmos/Multi-building-tracker) -> Multi-target building tracker for satellite images using deep learning · *Confirm the complete tracking sequence manifest and temporal scoring procedure.*

- 🟡 [Boundary Enhancement Semantic Segmentation for Building Extraction](https://github.com/hin1115/BEmodule-Satellite-Building-Segmentation) · *Confirm how the original tiles were assigned and scored for the area-6 example.*

- 🟡 [Spacenet-Building-Detection](https://github.com/IdanC1s2/Spacenet-Building-Detection) · *Recover the held-out tiles and the mask threshold used for scoring.*

- 🟡 [LGPNet-BCD](https://github.com/TongfeiLiu/LGPNet-BCD) -> Building Change Detection for VHR Remote Sensing Images via Local-Global Pyramid Network and Cross-Task Transfer Learning Strategy · *Derive the exact paired-image lists and mask conventions for the chosen benchmark.*

- 🟡 [MTL_homoscedastic_SRB](https://github.com/burakekim/MTL_homoscedastic_SRB) -> A Multi-Task Deep Learning Framework for Building Footprint Segmentation · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [FDANet](https://github.com/daifeng2016/FDANet) -> Full-Level Domain Adaptation for Building Extraction in Very-High-Resolution Optical Remote-Sensing Images · *Match the random split and paired images to the reported F1.*

- 🟡 [CBRNet](https://github.com/HaonanGuo/CBRNet) -> A Coarse-to-fine Boundary Refinement Network for Building Extraction from Remote Sensing Imagery · *Reconstruct the runtime and trace the image partition used for the IoU calculation.*

- 🟡 [ASLNet](https://github.com/ggsDing/ASLNet) -> Adversarial Shape Learning for Building Extraction in VHR Remote Sensing Images · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [BRRNet](https://github.com/wangyi111/Building-Extraction) -> A Fully Convolutional Neural Network for Automatic Building Extraction From High-Resolution Remote Sensing Images · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [Multi-Scale-Filtering-Building-Index](https://github.com/ThomasWangWeiHong/Multi-Scale-Filtering-Building-Index) -> A Multi - Scale Filtering Building Index for Building Extraction in Very High - Resolution Satellite Imagery · *Identify the benchmark scenes and threshold for comparing the index to building masks.*

- 🟡 [Models for Remote Sensing](https://github.com/bohaohuang/mrs) -> long list of unets etc applied to building detection · *Select the dataset-specific evaluator and label mapping for the comparison.*

- [boundary_loss_for_remote_sensing](https://github.com/yiskw713/boundary_loss_for_remote_sensing) -> Boundary Loss for Remote Sensing Imagery Semantic Segmentation

- [Open Cities AI Challenge](https://www.drivendata.org/competitions/60/building-segmentation-disaster-resilience/) -> Segmenting Buildings for Disaster Resilience. Winning solutions 🟡 [on Github](https://github.com/drivendataorg/open-cities-ai-challenge/) *(The official competition test score requires external evaluation)*

- 🟡 [MAPNet](https://github.com/lehaifeng/MAPNet) -> Multi Attending Path Neural Network for Building Footprint Extraction from Remote Sensed Imagery · *Match the WHU imagery split to the model loaded by the test script.*

- 🟡 [dual-hrnet](https://github.com/SIAnalytics/dual-hrnet) -> localizing buildings and classifying their damage level · *Match the building localisation and damage metrics to the same event split.*

- 🟡 [ESFNet](https://github.com/mrluin/ESFNet-Pytorch) -> Efficient Network for Building Extraction from High-Resolution Aerial Images · *Identify the exact test root and label convention used for pixel scoring.*

- 🟡 [CVCMFFNet](https://github.com/Jiankun-chen/CVCMFFNet-master) -> Complex-Valued Convolutional and Multifeature Fusion Network for Building Semantic Segmentation of InSAR Images · *Recover the exact paired modalities and test indices used by the evaluator.*

- 🟡 [STEB-UNet](https://github.com/BrightGuo048/STEB-UNet) -> A Swin Transformer-Based Encoding Booster Integrated in U-Shaped Network for Building Extraction · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [dfc2020_baseline](https://github.com/lukasliebel/dfc2020_baseline) -> Baseline solution for the IEEE GRSS Data Fusion Contest 2020. Predict land cover labels from Sentinel-1 and Sentinel-2 imagery · *The release defers validation and test truth to the organisers, so confirm the matching label release.*

- 🟡 [Fusing multiple segmentation models based on different datasets into a single edge-deployable model](https://github.com/markusmeingast/Satellite-Classifier) -> roof, car & road segmentation · *Verify the model combination and reference masks used for scoring.*

- 🟡 [ground-truth-gan-segmentation](https://github.com/zakariamejdoul/ground-truth-gan-segmentation) -> use Pix2Pix to segment the footprint of a building. The dataset used is AIRS · *Recover the exact image assignments for the reported 875 training, 95 test and 94 validation examples.*

- 🟡 [UNICEF-Giga_Sudan](https://github.com/Kamal-Eldin/UNICEF-Giga_Sudan) -> Detecting school lots from satellite imagery in Southern Sudan using a UNET segmentation model · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [building_footprint_extraction](https://github.com/shubhamgoel27/building_footprint_extraction) -> The project retrieves satellite imagery from Google and performs building footprint extraction using a U-Net. · *Preserve the actual tile origins and test geography used by the evaluation framework.*

- 🟡 [projectRegularization](https://github.com/zorzi-s/projectRegularization) -> Regularization of building boundaries in satellite images using adversarial and regularized losses · *Confirm the regularisation settings used in the reported comparison.*

- 🟡 [PolyWorldPretrainedNetwork](https://github.com/zorzi-s/PolyWorldPretrainedNetwork) -> Polygonal Building Extraction with Graph Neural Networks in Satellite Images · *Match the supplied polygon predictions to the benchmark annotations and evaluator.*

- [dl_image_segmentation](https://github.com/harry-gibson/dl_image_segmentation) -> Uncertainty-Aware Interpretable Deep Learning for Slum Mapping and Monitoring. Uses SHAP

- [UBC-dataset](https://github.com/AICyberTeam/UBC-dataset) -> a dataset for building detection and classification from very high-resolution satellite imagery with the focus on object-level interpretation of individual buildings

- 🟡 [UNetFormer](https://github.com/WangLibo1995/GeoSeg) -> A UNet-like transformer for efficient semantic segmentation of remote sensing urban scene imagery · *Match the paper revision, split and repeat protocol for the reported mIoU.*

- 🟡 [BES-Net](https://github.com/FlyC235/BESNet) -> Boundary Enhancing Semantic Context Network for High-Resolution Image Semantic Segmentation. Applied to Vaihingen and Potsdam datasets · *Reconstruct the Vaihingen image lists referenced by local paths.*

- 🟢 [CVNet](https://github.com/xzq-njust/CVNet) -> Contour Vibration Network for Building Extraction · *CVNet building contours.*

- 🟡 [CFENet](https://github.com/djzgroup/CFENet) -> A Context Feature Enhancement Network for Building Extraction from High-Resolution Remote Sensing Imagery · *The WHU scene partition and tile-selection protocol need confirmation.*

- 🟢 [HiSup](https://github.com/SarahwXU/HiSup) -> Accurate Polygonal Mapping of Buildings in Satellite Imagery · *HiSup AIcrowd validation.*

- 🟢 [BuildingExtraction](https://github.com/KyanChen/BuildingExtraction) -> Building Extraction from Remote Sensing Images with Sparse Token Transformers · *STT WHU building extraction.*

- 🟡 [CrossGeoNet](https://github.com/lqycrystal/coseg_building) -> A Framework for Building Footprint Generation of Label-Scarce Geographical Regions · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [AFM_building](https://github.com/lqycrystal/AFM_building) -> Building Footprint Generation Through Convolutional Neural Networks With Attraction Field Representation · *Match the pretrained weights to the held-out images and reference footprints used for scoring.*

- 🟡 [RAMP (Replicable AI for MicroPlanning)](https://github.com/devglobalpartners/ramp-code) -> building detection in low and middle income countries · *The exact geographic test areas for the released baseline’s building F1 remain unclear.*

- 🟡 [Building-instance-segmentation](https://github.com/yuanqinglie/Building-instance-segmentation-combining-anchor-free-detectors-and-multi-modal-feature-fusion) -> Multi-Modal Feature Fusion Network with Adaptive Center Point Detector for Building Instance Extraction · *Recover the training and evaluation image lists expected by the local dataset paths.*

- 🟡 [CGSANet](https://github.com/MrChen18/CGSANet) -> A Contour-Guided and Local Structure-Aware Encoder–Decoder Network for Accurate Building Extraction From Very High-Resolution Remote Sensing Imagery · *Match the checkpoint and reference annotations to the reported score.*

- 🟡 [building-footprints-update](https://github.com/wangzehui20/building-footprints-update) -> Learning Color Distributions from Bitemporal Remote Sensing Images to Update Existing Building Footprints · *Match the bitemporal images and initial polygons to the reference updates used for IoU.*

- 🟡 [RAMP](https://rampml.global/) -> model and buildings dataset to support a wide variety of humanitarian use cases · *The exact geographic test areas for the released baseline’s building F1 remain unclear.*

- 🟡 [Thesis_Semantic_Image_Segmentation_on_Satellite_Imagery_using_UNets](https://github.com/rinkwitz/Thesis_Semantic_Image_Segmentation_on_Satellite_Imagery_using_UNets) -> This master thesis aims to perform semantic segmentation of buildings on satellite images from the SpaceNet challenge 1 dataset using the U-Net architecture · *Identify the exact validation tiles used to select the segmentation model.*

- 🟡 [HD-Net](https://github.com/danfenghong/ISPRS_HD-Net) -> High-resolution decoupled network for building footprint extraction via deeply supervised body and boundary decomposition · *Establish which validation checkpoint and dense-CRF setting produced the comparison.*

- 🟡 [RoofSense](https://github.com/DimitrisMantas/RoofSense/tree/master) -> A novel deep learning solution for the automatic roofing material classification of the Dutch building stock using aerial imagery and laser scanning data fusion · *Match the roof image split file and model configuration to the reported result.*

- 🔴 [IBS-AQSNet](https://github.com/zhilyzhang/IBS-AQSNet) -> Enhanced Automated Quality Assessment Network for Interactive Building Segmentation in High-Resolution Remote Sensing Imagery · *The release contains the EVLab-BGZ loader and demo video but lacks the quality assessment network implementation.*

- 🟡 [DeepMAO](https://github.com/Sumanth181099/DeepMAO) -> Deep Multi-scale Aware Overcomplete Network for Building Segmentation in Satellite Imagery · *The official test score depends on external challenge scoring.*

- 🟡 [CMGFNet-Building_Extraction](https://github.com/hamidreza2015/CMGFNet-Building_Extraction) -> Deep Learning Code for Building Extraction from very high resolution (VHR) remote sensing images · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [Global Collinearity-aware Polygonizer for Polygonal Building Mapping in Remote Sensing](https://github.com/zhu-xlab/GCP) · *Match the full evaluation annotation file and iteration to the published comparison.*

- 🟡 [Building Segmentation on LR-HR-SR Satellite Imagery](https://github.com/ESAOpenSR/Segmentation-Models-Benchmark) -> perform building delineation on different types of satellite imagery: Low-Resolution (LR), High-Resolution (HR), and Super-Resolution (SR). The goal is to compare the performance of segmentation models across these varying resolutions. · *Match the three resolution configs to identical held-out building footprints before comparing scores.*

- 🟡 [UrbanGraphSAGE](https://github.com/OMUZ9924/UrbanGraphSAGE) -> Graph Neural Network (GraphSAGE) for urban building footprint extraction from Sentinel-2 satellite imagery · *Recover the input graph and node partition for the prediction run.*

- 🟡 [terratorch-building-segmentation](https://github.com/OMUZ9924/terratorch-building-segmentation) -> Fine-tuning Geospatial Foundation Models (Prithvi, TerraMind) for building footprint segmentation from Sentinel-2 using TerraTorch — Algiers case study · *Confirm the building dataset snapshot used by the evaluation driver.*

- 🔴 [MRPolyBuild](https://github.com/zhu-xlab/MRPolyBuild) -> code for paper: Rethinking Resolution: Large-Scale Polygonal Building Detection Using Medium-Resolution (3-5m) Satellite Data · *The original commercial imagery cannot be redistributed.*

- 🟡 [UniBuild](https://github.com/zhu-xlab/UniBuild) -> code for paper: UniBuild: Unified Building Mapping From Multi-Source Optical Remote Sensing Imagery With Detail Decoding and Geometry Regularization · *Match the released model variant to the correct building evaluation regions.*

### Segmentation - Solar panels

- 🟡 [Deep-Learning-for-Solar-Panel-Recognition](https://github.com/saizk/Deep-Learning-for-Solar-Panel-Recognition) -> using both object detection with Yolov5 and Unet segmentation · *Confirm the Google Maps imagery and geographic test set used with the panel data.*

- 🔴 [DeepSolar](https://github.com/wangzhecheng/DeepSolar) *(The authors explicitly cannot release the original training or test data because of source restrictions)* -> A Machine Learning Framework to Efficiently Construct a Solar Deployment Database in the United States. [Dataset on kaggle](https://www.kaggle.com/datasets/tunguz/deep-solar-dataset), actually used a CNN for classification and segmentation is obtained by applying a threshold to the activation map. Original code is tf1 but 🟡 [tf2/kers](https://github.com/aidan-fitz/deepsolar-v2) *(The SPI archives and classification notebook are linked. Confirm which training epoch supplies the test classification result.)* and a 🟡 [pytorch implementation](https://github.com/wangzhecheng/deepsolar_pytorch) *(Confirm access to the original DeepSolar labels used for comparison)* are available. Also checkout [Visualizations and in-depth analysis .. of the factors that can explain the adoption of solar energy in ..  Virginia]
  
- 🟡 [hyperion_solar_net](https://github.com/fvergaracontesse/hyperion_solar_net) -> trained classificaton & segmentation models on RGB imagery from Google Maps · *Match the image partitions and selected classifier checkpoint to the reported F1.*

- 🟡 [3D-PV-Locator](https://github.com/kdmayer/3D-PV-Locator) -> Large-scale detection of rooftop-mounted photovoltaic systems in 3D · *Match the external preprocessing run and source building geometry to the scored installations.*

- 🟡 [PV_Pipeline](https://github.com/kdmayer/PV_Pipeline) -> DeepSolar for Germany · *Identify the original imagery snapshot and held-out rooftop labels for the German model.*

- 🟡 [solar-panels-detection](https://github.com/dbaofd/solar-panels-detection) -> using SegNet, Fast SCNN & ResNet · *Match the checkpoint and reference annotations to the reported score.*

- 🟡 [predict_pv_yield](https://github.com/openclimatefix/predict_pv_yield) -> Using optical flow & machine learning to predict PV yield · *Confirm the sites and forecast windows used for solar yield evaluation.*

- 🟡 [Large-scale-solar-plant-monitoring](https://github.com/osmarluiz/Large-scale-solar-plant-monitoring) -> Remote Sensing for Monitoring of Photovoltaic Power Plants in Brazil Using Deep Semantic Segmentation · *Confirm which plants and dates were held out of the photovoltaic classification notebook.*

- [Panel-Segmentation](https://github.com/NREL/Panel-Segmentation) -> Determine the presence of a solar array in the satellite image (boolean True/False), using a VGG16 classification model

- 🟡 [Roofpedia](https://github.com/ualsg/Roofpedia) -> an open registry of green roofs and solar roofs across the globe identified by Roofpedia through deep learning · *Confirm which roof labels and test regions correspond to the published score.*

- [Predicting the Solar Potential of Rooftops using Image Segmentation and Structured Data](https://medium.com/nam-r/predicting-the-solar-potential-of-rooftops-using-image-segmentation-and-structured-data-61198c39d57c) Medium article, using 20cm imagery & Unet

- 🔴 [solar-pv-global-inventory](https://github.com/Lkruitwagen/solar-pv-global-inventory) · *Training requires licensed Airbus SPOT 6/7 imagery and access to the Descartes Labs infrastructure.*

- 🟡 [remote-sensing-solar-pv](https://github.com/Lkruitwagen/remote-sensing-solar-pv) -> A repository for sharing progress on the automated detection of solar PV arrays in sentinel-2 remote sensing imagery · *Match the sampled installation labels and validation areas across the four architectures.*

- 🟡 [solar-panel-segmentation)](https://github.com/gabrieltseng/solar-panel-segmentation) -> Finding solar panels using USGS satellite imagery · *Match classifier training examples and the segmentation test cohort to the stated result.*

- 🟡 [solar_plant_detection](https://github.com/Amirmoradi94/solar_plant_detection) -> boundary extraction of Photovoltaic (PV) plants using Mask RCNN and Amir dataset · *Recover the test sample identities and training seed before comparing that number.*

- 🟡 [SolarDetection](https://github.com/A-Stangeland/SolarDetection) -> unet on satellite image from the USA and France · *Preserve the actual sampled tiles to compare the saved model on the same test set.*

- 🟡 [adopptrs](https://github.com/francois-rozet/adopptrs) -> Automatic Detection Of Photovoltaic Panels Through Remote Sensing using unet & pytorch · *Distinguish the legacy networks from the current training path and match the panel annotations and spatial split to the chosen version.*

- 🟡 [solar-panel-locator](https://github.com/TorrBorr/solar-panel-locator) -> the number of solar panel pixels was only ~0.2% of the total pixels in the dataset, so solar panel data was upsampled to account for the class imbalance · *Recover the training and test tile assignments used to score the panel masks.*

- [projects-solar-panel-detection](https://github.com/top-on/projects-solar-panel-detection) -> List of project to detect solar panels from aerial/satellite images

- 🟡 [Satellite_ComputerVision](https://github.com/mjevans26/Satellite_ComputerVision) -> UNET to detect solar arrays from Sentinel-2 data, using Google Earth Engine and Tensorflow. Also covers parking lot detection · *Preserve the original scene collection and partition before comparing the model on held-out imagery.*

- 🟡 [photovoltaic-detection](https://github.com/riccardocadei/photovoltaic-detection) -> Detecting available rooftop area from satellite images to install photovoltaic panels · *Confirm the precise rooftop assignment and settings used for final evaluation.*

- 🟡 [Solar_UNet](https://github.com/mjevans26/Solar_UNet) -> U-Net models delineating solar arrays in Sentinel-2 imagery · *Match solar masks and held-out image tiles to the selected U-Net.*

- 🟡 [SolarDetection-solafune](https://github.com/bit-guber/SolarDetection-solafune) -> Solar Panel Detection Using Sentinel-2 for the Solafune Competition · *The official Solafune leaderboard result needs external scoring.*

- 🟢 [A Comparative Evaluation of Deep Learning Techniques for Photovoltaic Panel Detection from Aerial Images](https://github.com/links-ads/access-solar-panels) · *ACCESS solar-panel segmentation.*

- 🟡 [UCSD_MLBootcamp_Capstone](https://github.com/FederCO23/UCSD_MLBootcamp_Capstone) -> Automatic Detection of Photovoltaic Power Stations Using Satellite Imagery and Deep Learning (Sentinel 2) · *Match the Brazil Data Cube export and held-out sites across the segmentation architectures.*

- 🟡 [Direct Rooftop Solar Prediction (DRSP)](https://github.com/joshualee124/direct_rooftop_solar_prediction) -> predicts usable-rooftop masks and solar-energy heatmaps from RGB satellite imagery and regional sunlight values without explicit roof geometry. Code for paper: An Empirical Study on Learning Rooftop Solar Potential from Satellite Imagery Directly Without Explicit Geometry · *Pin the building set and retrieval date to obtain the original labels.*

### Segmentation - Ships & vessels

- 🟡 [Universal-segmentation-baseline-Kaggle-Airbus-Ship-Detection](https://github.com/OniroAI/Universal-segmentation-baseline-Kaggle-Airbus-Ship-Detection) -> Kaggle Airbus Ship Detection Challenge - bronze medal solution · *The competition result depends on ensemble composition and external test scoring.*

- 🟡 [Airbus-Ship-Segmentation](https://github.com/TheXirex/Airbus-Ship-Segmentation) -> unet · *The competition result additionally requires instance conversion and scoring on held-out labels.*

- 🟡 [contrastive_SSL_ship_detection](https://github.com/alina2204/contrastive_SSL_ship_detection) -> Contrastive self supervised learning for ship detection in Sentinel 2 images · *Match the patch validation fraction and selected pretext checkpoint to the downstream run.*

- 🟡 [airbus-ship-detection](https://github.com/odessitua/airbus-ship-detection) -> using DeepLabV3+ · *Recreate instance scoring and the challenge submission for the competition result.*

- 🟡 [Unet with web-application applied to Airbus ships](https://github.com/glibesyck/ImageSegmentation) · *Identify the exact test image directory and model variant behind the reported scores.*

### Segmentation - Other manmade

- 🟡 [Aarsh2001/ML_Challenge_NRSC](https://github.com/Aarsh2001/ML_Challenge_NRSC) -> Electrical Substation detection · *Reconstruct the challenge image list behind the reported IoU.*

- 🟡 [electrical_substation_detection](https://github.com/thisishardik/electrical_substation_detection) · *Identify the evaluation image list and detector settings used with the linked data.*

- 🟡 [MCAN-OilSpillDetection](https://github.com/liyongqingupc/MCAN-OilSpillDetection) -> Oil Spill Detection with A Multiscale Conditional Adversarial Network under Small Data Training · *Match the spill masks and held-out SAR scenes to the reported comparison.*

- 🟡 [mining-detector](https://github.com/earthrise-media/mining-detector) -> detection of artisanal gold mines in Sentinel-2 satellite imagery for [Amazon Mining Watch](https://amazonminingwatch.org/). Also covers clandestine airstrips · *Freeze the quarter and label revisions used for the comparison.*

- 🟡 [EG-UNet](https://github.com/tist0bsc/EG-UNet) Deep Feature Enhancement Method for Land Cover With Irregular and Sparse Spatial Distribution Features: A Case Study on Open-Pit Mining · *Recover the original sample lists and model file matching the target table.*

- 🟡 [plastics](https://github.com/earthrise-media/plastics) -> Detecting and Monitoring Plastic Waste Aggregations in Sentinel-2 Imagery · *Reconstruct the exact imagery export and site validation set behind the map comparison.*

- 🟢 [MADOS](https://github.com/gkakogeorgiou/mados) -> Detecting Marine Pollutants and Sea Surface Features with Deep Learning in Sentinel-2 Imagery on the MADOS dataset · *MariNeXt MADOS macro-F1.*

- 🟢 [SADMA](https://github.com/sheikhazhanmohammed/SADMA) -> Residual Attention UNet on MARIDA: Marine Debris Archive is a marine debris-oriented dataset on Sentinel-2 satellite images · *SADMA MARIDA evaluation.*

- 🟡 [MAP-Mapper](https://github.com/CoDIS-Lab/MAP-Mapper) -> Marine Plastic Mapper is a tool for assessing marine macro-plastic density to identify plastic hotspots, underpinned by the MARIDA dataset. · *Recreate the Copernicus query and validation polygons used to assess the plastic detections.*

- 🟡 [substation-seg](https://github.com/Lindsay-Lab/substation-seg) -> segmenting substations in Sentinel 2 satellite imagery · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [SAMSelect](https://github.com/geoJoost/SAMSelect) -> An Automated Spectral Index Search for Marine Debris using Segment-Anything (SAM) · *Identify the prompt sample and image scaling used for SAM scoring.*

- 🟢 [MambaMPD](https://github.com/Multimodal-Intelligence-Lab-MIL/MambaMPD) -> code for paper: MambaMPD: A Mamba-Driven Segmentation Framework for Marine Pollution Detection from Remote Sensing Imagery · *MambaMPD on MADOS.*

### Panoptic segmentation

- [Things and stuff or how remote sensing could benefit from panoptic segmentation](https://softwaremill.com/things-and-stuff-or-how-remote-sensing-could-benefit-from-panoptic-segmentation/)

- 🟢 [utae-paps](https://github.com/VSainteuf/utae-paps) -> PyTorch implementation of U-TAE and PaPs for satellite image time series panoptic segmentation · *U-TAE plus PAPS on PASTIS.*

- 🟡 [pastis-benchmark](https://github.com/VSainteuf/pastis-benchmark) · *Confirm which loader revision and five-fold runs produced the reported score after the bug fix.*

- [Panoptic-Generator](https://github.com/abilius-app/Panoptic-Generator) -> This module converts GIS data into panoptic segmentation tiles

- 🟡 [BSB-Aerial-Dataset](https://github.com/osmarluiz/BSB-Aerial-Dataset) -> an example on how to use Detectron2's Panoptic-FPN in the BSB Aerial Dataset · *Establish the benchmark partition and panoptic metric settings for the selected baseline.*

### Segmentation - Miscellaneous

- 🟡 [SegEarth-R2](https://github.com/earth-insights/SegEarth-R2) -> code and models for comprehensive language-guided segmentation of remote-sensing imagery. Paper: SegEarth-R2: Towards Comprehensive Language-guided Segmentation for Remote Sensing Images · *Match the exact DeepSpeed settings and starting model to the reported variant.*

- [seg-eval](https://github.com/itracasa/seg-eval) -> SegEval is a Python library that provides tools for evaluating semantic segmentation models. Generate evaluation regions and to analyze segmentation results within them.

- [awesome-satellite-images-segmentation](https://github.com/mrgloom/awesome-semantic-segmentation#satellite-images-segmentation)

- [Satellite Image Segmentation: a Workflow with U-Net](https://medium.com/vooban-ai/satellite-image-segmentation-a-workflow-with-u-net-7ff992b2a56e) is a decent intro article

- [mmsegmentation](https://github.com/open-mmlab/mmsegmentation) -> Semantic Segmentation Toolbox with support for many remote sensing datasets including LoveDA, Potsdam, Vaihingen & iSAID

- [segmentation_gym](https://github.com/Doodleverse/segmentation_gym) -> A neural gym for training deep learning models to carry out geoscientific image segmentation

- [Using a U-Net for image segmentation, blending predicted patches smoothly is a must to please the human eye](https://github.com/Vooban/Smoothly-Blend-Image-Patches) -> python code to blend predicted patches smoothly. See 🟡 [Satellite-Image-Segmentation-with-Smooth-Blending](https://github.com/MaitrySinha21/Satellite-Image-Segmentation-with-Smooth-Blending) *(Confirm which original scenes contributed patches to each partition before comparing F1.)*

- 🟡 [DCA](https://github.com/Luffy03/DCA) -> Deep Covariance Alignment for Domain Adaptive Remote Sensing Image Segmentation · *The documented test score requires submission to an external evaluation service.*

- 🟡 [SCAttNet](https://github.com/lehaifeng/SCAttNet) -> Semantic Segmentation Network with Spatial and Channel Attention Mechanism · *Match the segmentation test tiles and class mapping to the reported metric.*


- 🟡 [Efficient-Transformer](https://github.com/zyxu1996/Efficient-Transformer) -> Efficient Transformer for Remote Sensing Image Segmentation · *Confirm the tile lists and evaluation mask convention used for the published score.*

- 🟡 [weakly_supervised](https://github.com/LobellLab/weakly_supervised) -> Weakly Supervised Deep Learning for Segmentation of Remote Sensing Imagery · *Reconstruct the masking protocol and independent evaluation labels.*

- 🟡 [HRCNet-High-Resolution-Context-Extraction-Network](https://github.com/zyxu1996/HRCNet-High-Resolution-Context-Extraction-Network) -> High-Resolution Context Extraction Network for Semantic Segmentation of Remote Sensing Images · *Match the HRCNet test checkpoint to the held-out segmentation masks.*

- 🟡 [Semantic segmentation of SAR images using a self supervised technique](https://github.com/cattale93/pytorch_self_supervised_learning) · *Match the self-supervised checkpoint to the downstream split.*

- 🟡 [satellite-segmentation-pytorch](https://github.com/obravo7/satellite-segmentation-pytorch) -> explores a wide variety of image augmentations to increase training dataset size · *Recover the imagery subset and held-out examples used for segmentation.*

- 🟢 [Spectralformer](https://github.com/danfenghong/IEEE_TGRS_SpectralFormer) -> Rethinking hyperspectral image classification with transformers · *SpectralFormer patch-wise Indian Pines accuracy.*

- 🟡 [Unsupervised Segmentation of Hyperspectral Remote Sensing Images with Superpixels](https://github.com/mpBarbato/Unsupervised-Segmentation-of-Hyperspectral-Remote-Sensing-Images-with-Superpixels) · *Identify the sampling and trial aggregation used for the adjusted Rand index.*

- 🟡 [Semantic-Segmentation-with-Sparse-Labels](https://github.com/Hua-YS/Semantic-Segmentation-with-Sparse-Labels) · *Recover the held-out tiles and the mask threshold used for scoring.*

- 🟡 [SNDF](https://github.com/mi18/SNDF) -> Superpixel-enhanced deep neural forest for remote sensing image semantic segmentation · *Confirm a compatible runtime for the compiled evaluation and neural forest modules.*

- 🔴 [dynamic-rs-segmentation](https://github.com/keillernogueira/dynamic-rs-segmentation) -> Dynamic Multi-Context Segmentation of Remote Sensing Images based on Convolutional Networks · *The coffee scenes are explicitly unreleased.*

- [segmentation_models.pytorch](https://github.com/qubvel/segmentation_models.pytorch) -> Segmentation models with pretrained backbones, has been used in multiple winning solutions to remote sensing competitions

- 🟡 [SSRN](https://github.com/zilongzhong/SSRN) -> Spectral-Spatial Residual Network for Hyperspectral Image Classification: A 3-D Deep Learning Framework · *Identify the labelled pixels used to score the hyperspectral classifier.*

- 🟡 [SO-DNN](https://github.com/PanXinZebra/SO-DNN) -> Simplified object-based deep neural network for very high resolution remote sensing image classification · *Identify the object samples and train-test partition used by the supplied feature selection scripts.*

- 🟡 [SANet](https://github.com/mrluin/SANet-PyTorch) -> Scale-Aware Network for Semantic Segmentation of High-Resolution Aerial Images · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [aerial-segmentation](https://github.com/alpemek/aerial-segmentation) -> Learning Aerial Image Segmentation from Online Maps · *The mapping from downloaded images to held-out tiles needs confirmation.*

- [Detectron2 FPN + PointRend Model for amazing Satellite Image Segmentation](https://affine.medium.com/detectron2-fpn-pointrend-model-for-amazing-satellite-image-segmentation-183456063e15) -> 15% increase in accuracy when compared to the U-Net model

- 🟡 [HybridSN](https://github.com/purbayankar/HybridSN-pytorch) -> Exploring 3D-2D CNN Feature Hierarchy for Hyperspectral Image Classification · *The training instructions call A2S2KResNet.py but this release contains HybridSN.py. Confirm the intended command.*

- 🟡 [TNNLS_2022_X-GPN](https://github.com/B-Xi/TNNLS_2022_X-GPN) -> Semisupervised Cross-scale Graph Prototypical Network for Hyperspectral Image Classification · *Recover the labelled pixel indices for the hyperspectral comparison.*

- 🟡 [singleSceneSemSegTgrs2022](https://github.com/sudipansaha/singleSceneSemSegTgrs2022) -> Unsupervised Single-Scene Semantic Segmentation for Earth Observation · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [A-Fast-and-Compact-3-D-CNN-for-HSIC](https://github.com/mahmad00/A-Fast-and-Compact-3-D-CNN-for-HSIC) -> A Fast and Compact 3-D CNN for Hyperspectral Image Classification · *Match the stratified pixel allocation and library versions to the experiment before comparing OA.*

- 🟡 [HSNRS](https://github.com/Walkerlikesfish/HSNRS) ->  Hourglass-ShapeNetwork Based Semantic Segmentation for High Resolution Aerial Imagery · *Recover the original tile assignments generated by the splitting script for overall accuracy.*

- 🟡 [GiGCN](https://github.com/ShuGuoJ/GiGCN) -> Graph-in-Graph Convolutional Network for Hyperspectral Image Classification · *Confirm the sampled indices or repeated-run procedure behind the OA table.*

- 🟡 [SSAN](https://github.com/EtPan/SSAN) -> Spectral-Spatial Attention Networks for Hyperspectral Image Classification · *Identify the exact Pavia Center pixels used for evaluation.*

- 🟡 [drone-images-semantic-segmentation](https://github.com/ayushdabra/drone-images-semantic-segmentation) -> Multiclass Semantic Segmentation of Aerial Drone Images Using Deep Learning · *Identify the image assignments for the notebook’s 320-image training set and validation split.*

- 🟡 [Satellite-Image-Segmentation-with-Smooth-Blending](https://github.com/MaitrySinha21/Satellite-Image-Segmentation-with-Smooth-Blending) -> uses [Smoothly-Blend-Image-Patches](https://github.com/Vooban/Smoothly-Blend-Image-Patches) · *Confirm which original scenes contributed patches to each partition before comparing F1.*

- 🟡 [BayesianUNet](https://github.com/tha-santacruz/BayesianUNet) -> Pytorch Bayesian UNet model for segmentation and uncertainty prediction, applied to the Potsdam Dataset · *Match the tile list and posterior sampling settings to the reported uncertainty result.*

- 🟡 [RAANet](https://github.com/Lrr0213/RAANet) -> A Residual ASPP with Attention Framework for Semantic Segmentation of High-Resolution Remote Sensing Images · *Match the RaaNet weights and evaluation masks to the mIoU result.*

- 🟡 [wheelRuts_semanticSegmentation](https://github.com/SmartForest-no/wheelRuts_semanticSegmentation) -> Mapping wheel-ruts from timber harvesting operations using deep learning techniques in drone imagery · *Confirm which wheel-rut masks and checkpoint were used for testing.*

- 🟡 [LWN-for-UAVRSI](https://github.com/syliudf/LWN-for-UAVRSI) -> Light-Weight Semantic Segmentation Network for UAV Remote Sensing Images, applied to Vaihingen, UAVid and UDD6 datasets · *Match the chosen class configuration and partition to the reported mean F1 and IoU.*

- [hypernet](https://github.com/ESA-PhiLab/hypernet) -> library which implements hyperspectral image (HSI) segmentation

- 🟡 [ST-UNet](https://github.com/XinnHe/ST-UNet) -> Swin Transformer Embedding UNet for Remote Sensing Image Semantic Segmentation · *Match the segmentation test tiles and class mapping to the reported metric.*

- 🟢 [EDFT](https://github.com/h1063135843/EDFT) -> Efficient Depth Fusion Transformer for Aerial Image Semantic Segmentation · *EDFT ISPRS RGB-D segmentation.*

- 🟡 [WiCoNet](https://github.com/ggsDing/WiCoNet) -> Looking Outside the Window: Wide-Context Transformer for the Semantic Segmentation of High-Resolution Remote Sensing Images · *Confirm the PyTorch version and dependencies used for training.*

- 🟢 [CRGNet](https://github.com/YonghaoXu/CRGNet) -> Consistency-Regularized Region-Growing Network for Semantic Segmentation of Urban Scenes with Point-Level Annotations · *CRGNet Zurich Summer mean F1.*

- 🟡 [SA-UNet](https://github.com/Yancccccc/SA-UNet) -> Improved U-Net Remote Sensing Classification Algorithm Fusing Attention and Multiscale Features · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [MANet](https://github.com/lironui/Multi-Attention-Network) -> Multi-Attention-Network for Semantic Segmentation of Fine Resolution Remote Sensing Images · *Confirm the GeoSeg revision and image partition used to train and score this MANet.*

- 🟡 [BANet](https://github.com/lironui/BANet) -> Transformer Meets Convolution: A Bilateral Awareness Network for Semantic Segmentation of Very Fine Resolution Urban Scene Images · *Confirm which GeoSeg configuration and checkpoint produced the UAVid validation result.*

- 🟡 [MACU-Net](https://github.com/lironui/MACU-Net) -> MACU-Net for Semantic Segmentation of Fine-Resolution Remotely Sensed Images · *Match the GeoSeg revision and augmentation settings to MACU-Net.*

- 🟡 [DNAS](https://github.com/faye0078/DNAS) -> Decoupling Neural Architecture Search for High-Resolution Remote Sensing Image Semantic Segmentation · *Match the GID-5 patch split and architecture encoding to the retrained model.*

- 🟡 [A2-FPN](https://github.com/lironui/A2-FPN) -> A2-FPN for Semantic Segmentation of Fine-Resolution Remotely Sensed Images · *Match the network to the GeoSeg revision and UAVid training settings used for the result.*

- 🟡 [MAResU-Net](https://github.com/lironui/MAResU-Net) -> Multi-stage Attention ResU-Net for Semantic Segmentation of Fine-Resolution Remote Sensing Images · *Match the supplied architecture to the GeoSeg or MACU-Net training recipe used for evaluation.*

- 🟡 [RSEN](https://github.com/YonghaoXu/RSEN) -> Robust Self-Ensembling Network for Hyperspectral Image Classification · *Recover the labelled and unlabelled partitions used for the ensemble comparison.*

- 🔴 [MSNet](https://github.com/taochx/MSNet) -> multispectral semantic segmentation network for remote sensing images · *The release supplies the network definition but lacks the training and evaluation pipeline.*

- 🟡 [Swin-Transformer-Semantic-Segmentation](https://github.com/koechslin/Swin-Transformer-Semantic-Segmentation) -> Satellite Image Semantic Segmentation · *Reconstruct the exact vegetation labels, tiles and split lists corresponding to the chosen configuration.*

- 🟡 [UDA_for_RS](https://github.com/Levantespot/UDA_for_RS) -> Unsupervised Domain Adaptation for Remote Sensing Semantic Segmentation with Transformer · *Confirm which source and target annotation lists were used for the adaptation comparison.*

- 🟡 [A-3D-CNN-AM-DSC-model-for-hyperspectral-image-classification](https://github.com/hahatongxue/A-3D-CNN-AM-DSC-model-for-hyperspectral-image-classification) -> Attention Mechanism and Depthwise Separable Convolution Aided 3DCNN for Hyperspectral Remote Sensing Image Classification · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [contrastive-distillation](https://github.com/edornd/contrastive-distillation) ->  A Contrastive Distillation Approach for Incremental Semantic Segmentation in Aerial Images · *Check the exact class-increment sequence and partition associated with the reported F1.*

- 🟡 [SegForestNet](https://github.com/gritzner/SegForestNet) -> SegForestNet: Spatial-Partitioning-Based Aerial Image Segmentation · *Some benchmark datasets require separate access.*

- 🟡 [MFVNet](https://github.com/weichenrs/MFVNet) -> MFVNet: Deep Adaptive Fusion Network with Multiple Field-of-Views for Remote Sensing Image Semantic Segmentation · *Match the input resolutions and evaluation mode to one reported table row.*

- 🔴 [Wildebeest-UNet](https://github.com/zijing-w/Wildebeest-UNet) -> detecting wildebeest and zebras in Serengeti-Mara ecosystem from very-high-resolution satellite imagery · *The authors explain that they cannot share those satellite image samples under the acquisition conditions.*

- [segment-anything-eo](https://github.com/aliaksandr960/segment-anything-eo) -> Earth observation tools for Meta AI Segment Anything (SAM - Segment Anything Model)

- 🟢 [HR-Image-classification_SDF2N](https://github.com/SicongLiuRS/HR-Image-classification_SDF2N) -> A Shallow-to-Deep Feature Fusion Network for VHR Remote Sensing Image Classification · *SDF2N Pavia University demo accuracy.*

- 🟡 [sink-seg](https://github.com/mvrl/sink-seg) -> Automatic Segmentation of Sinkholes Using a Convolutional Neural Network · *Identify the holdout used to choose the operating threshold separately from final testing.*

- [Tiling and Stitching Segmentation Output for Remote Sensing: Basic Challenges and Recommendations](https://arxiv.org/abs/1805.12219)

- 🟡 [EMRT](https://github.com/peach-xiao/EMRT) -> Enhancing Multiscale Representations With Transformer for Remote Sensing Image Semantic Segmentation · *The official LoveDA test score depends on challenge evaluation.*

- 🟡 [UDA_for_RS](https://github.com/Levantespot/UDA_for_RS) -> Unsupervised Domain Adaptation for Remote Sensing Semantic Segmentation with Transformer · *Confirm which source and target annotation lists were used for the adaptation comparison.*

- 🔴 [CMTFNet](https://github.com/DrWuHonglin/CMTFNet) -> CMTFNet: CNN and Multiscale Transformer Fusion Network for Remote Sensing Image Semantic Segmentation · *The release defines CMTFNet and its backbone but omits the training and evaluation pipeline.*

- 🟡 [CM-UNet](https://github.com/XiaoBuL/CM-UNet) -> Hybrid CNN-Mamba UNet for Remote Sensing Image Semantic Segmentation · *Separate local validation from the official test score and confirm the corresponding labels and checkpoint.*

- [Using Stable Diffusion to Improve Image Segmentation Models](https://medium.com/edge-analytics/using-stable-diffusion-to-improve-image-segmentation-models-1e99c25acbf) -> Augmenting Data with Stable Diffusion

- 🟡 [SSRS](https://github.com/sstary/SSRS) -> Semantic Segmentation for Remote Sensing, multiple networks implemented · *Match the specific tile layout and class mapping to the desired benchmark.*

- 🟡 [BIOSCANN](https://github.com/BiodiversityLab/bioscann) -> BIOdiversity Segmentation and Classification with Artificial Neural Networks · *Establish the training-label snapshot and evaluation geography for the reported model.*

- 🟡 [ResUNet-a](https://github.com/feevos/resuneta) -> a deep learning framework for semantic segmentation of remotely sensed data · *Identify the training configuration and checkpoint corresponding to the ISPRS inference example.*

- 🟡 [SSG2](https://github.com/feevos/ssg2) -> A New Modelling Paradigm for Semantic Segmentation · *Match the segmentation test tiles and class mapping to the reported metric.*

- 🟡 [DBFNet](https://github.com/Luffy03/DBFNet) -> Deep Bilateral Filtering Network for Point-Supervised Semantic Segmentation in Remote Sensing Images · *Match the segmentation test tiles and class mapping to the reported metric.*

- 🟡 [PGNet](https://github.com/Fhujinwu/PGNet) -> PGNet: Positioning Guidance Network for Semantic Segmentation of Very-High-Resolution Remote Sensing Images [paper](https://www.mdpi.com/2072-4292/14/17/4219) · *Match the PGNet modules to the upstream FactSeg training config and scoring pipeline.*

- 🟡 [ASD](https://github.com/Jingtao-Li-CVer/ASD) -> Anomaly Segmentation for High-Resolution Remote Sensing Images Based on Pixel Descriptors. · *Match the selected config and test scoring procedure to the anomaly result.*

- 🟡 [u-nets-implementation](https://github.com/Aadit3003/u-nets-implementation) -> Semantic-Segmentation-with-U-Nets · *The notebook trains a U-Net, but the dependency versions for the reported accuracy are unclear.*

- 🟡 [SDM](https://github.com/caoql98/SDM) -> Scale-aware Detailed Matching for Few-Shot Aerial Image Semantic Segmentation · *Map all fold checkpoints to the aggregate mIoU calculation.*

- 🟡 [Transferability-Remote-Sensing](https://github.com/GDAOSU/Transferability-Remote-Sensing) -> On the Transferability of Learning Models for Semantic Segmentation for Remote Sensing Data · *Match the pretraining checkpoint to the downstream evaluation sample and protocol.*

- 🔴 [data-centric-satellite-segmentation](https://github.com/microsoft/data-centric-satellite-segmentation) -> Contains implementations of data-centric approaches for improving semantic segmentation on satellite imagery, from Microsoft · *The reference dataset must be requested directly from its provider.*

- 🟡 [HSLabeling](https://github.com/linjiaxing99/HSLabeling) -> Towards Efficient Labeling for Large-scale Remote Sensing Image Segmentation with Hybrid Sparse Labeling · *Confirm the PyTorch version and dependencies used for training.*

- 🟢 [RemoteSAM](https://github.com/1e12Leon/RemoteSAM) -> Towards Segment Anything for Earth Observation (SAM) · *RemoteSAM-270K segmentation.*

- 🔴 [HieraRS](https://github.com/AI-Tianlong/HieraRS) -> A Hierarchical Segmentation Paradigm for Remote Sensing Enabling Multi-Granularity Interpretation and Cross-Domain Transfer · *Dataset material is listed but the training implementation and weights are deferred in the release notes.*

- 🟢 [MultiFranceFences](https://github.com/r-wenger/MultiFranceFences) -> Large-scale fence detection using deep learning and multimodal aerial imagery · *MultiFranceFences geographic evaluation.*

#
## Instance segmentation

In instance segmentation, each individual 'instance' of a segmented area is given a unique label. For detection of very small objects this may be a good approach, but it can struggle separating individual objects that are closely spaced.

- [Mask_RCNN](https://github.com/matterport/Mask_RCNN) generates bounding boxes and segmentation masks for each instance of an object in the image. It is very commonly used for instance segmentation & object detection

- 🟡 [Building-Detection-MaskRCNN](https://github.com/Mstfakts/Building-Detection-MaskRCNN) -> Building detection from the SpaceNet dataset by using Mask RCNN · *Establish the final crop, batch and proposal limits used for AP.*

- 🟡 [Mask_RCNN-for-Caravans](https://github.com/OrdnanceSurvey/Mask_RCNN-for-Caravans) -> detect caravan footprints from OS imagery · *Rebuild the caravan-specific Ordnance Survey tile selection and footprint masks for local evaluation.*

- 🟡 [parking_bays_detectron2](https://github.com/spiyer99/parking_bays_detectron2) -> Detecting parking bays with satellite imagery. Used Detectron2 and synthetic data with Unreal, superior performance to using Mask RCNN · *Recover the complete labelled test scenes and detector checkpoint.*

- 🟡 [Circle_Finder](https://github.com/zinsmatt/Circle_Finder) -> Circular Shapes Detection in Satellite Imagery, 2nd place solution to the Circle Finder Challenge · *The competition ranking depends on a private test set.*

- 🟡 [Lawn_maskRCNN](https://github.com/matthewnaples/Lawn_maskRCNN) -> Detecting lawns from satellite images of properties in the Cedar Rapids area using Mask-R-CNN · *Identify the training polygons and independent lawns used for mask evaluation.*

- 🟡 [CropMask_RCNN](https://github.com/ecohydro/CropMask_RCNN) -> Segmenting center pivot agriculture to monitor crop water use in drylands with Mask R-CNN and Landsat satellite imagery · *Match the irrigation labels and test fields to one of the documented model configurations.*

- 🟡 [Mask RCNN for Spacenet Off Nadir Building Detection](https://github.com/ashnair1/Mask-RCNN-for-Off-Nadir-Building-Detection) · *The COCO area ranges and detection caps need adjustment.*

- 🟡 [CATNet](https://github.com/yeliudev/CATNet) -> Learning to Aggregate Multi-Scale Context for Instance Segmentation in Remote Sensing Images · *Match the input preparation and checkpoint to the selected test result.*

- 🟡 [Object-Detection-on-Satellite-Images-using-Mask-R-CNN](https://github.com/ThayN15/Object-Detection-on-Satellite-Images-using-Mask-R-CNN) -> detect ships · *Match the model inspection examples to the trained weights and held-out annotations.*

- 🟡 [FactSeg](https://github.com/Junjue-Wang/FactSeg) -> Foreground Activation Driven Small Object Semantic Segmentation in Large-Scale Remote Sensing Imagery (TGRS), also see 🟡 [FarSeg](https://github.com/Z-Zheng/FarSeg) *(Confirm how the original iSAID labels were converted into the semantic masks expected by the evaluation script.)* and 🟡 [FreeNet](https://github.com/Z-Zheng/FreeNet) *(Identify the SimpleCV revision compatible with the published training configuration.)*, implementations of research paper · *Match the segmentation test tiles and class mapping to the reported metric.*

- [aqua_python](https://github.com/tclavelle/aqua_python) -> detecting aquaculture farms using Mask R-CNN

- 🟡 [RSPrompter](https://github.com/KyanChen/RSPrompter) -> Learning to Prompt for Remote Sensing Instance Segmentation based on Visual Foundation Model · *Pair the paper checkpoint with its annotation conversion and matching framework config.*

- 🟡 [VMD-Mask-RCNN-pipeline](https://github.com/Fen100/VMD-Mask-RCNN-pipeline) -> Detecting and segmenting sand mining river vessels on the Vietnam Mekong Delta, using PlanetScope imagery and Mask R-CNN · *Match the checkpoint and reference annotations to the reported score.*

- 🟡 [BRIGHT cvprw26](https://github.com/ChenHongruixuan/BRIGHT/tree/master/cvprw26) -> Mask R-CNN baseline for multimodal building damage instance segmentation on BRIGHT · *The linked workshop directory documents server-side holdout scoring. Local validation is a separate target.*

- 🟢 [PolyTopoBench](https://github.com/seai-lab/PolyTopoBench) -> code and dataset for paper: PolyTopoBench: A Benchmark for Complex Vector Polygon Generation from Remote Sensing Imagery · *PolyTopoBench HiSup baseline.*

#
## Object detection

<p align="center">
  <img src="images/object-detection.png" width="600">
  <br>
  <b>Image showing the suitability of rotated bounding boxes in remote sensing.</b>
</p>

Object detection in remote sensing involves locating and surrounding objects of interest with bounding boxes. Due to the large size of remote sensing images and the fact that objects may only comprise a few pixels, object detection can be challenging in this context. The imbalance between the area of the objects to be detected and the background, combined with the potential for objects to be easily confused with random features in the background, further complicates the task. Object detection generally performs better on larger objects, but becomes increasingly difficult as the objects become smaller and more densely packed. The accuracy of object detection models can also degrade rapidly as image resolution decreases, which is why it is common to use high resolution imagery, such as 30cm RGB, for object detection in remote sensing. A unique characteristic of aerial images is that objects can be oriented in any direction. To effectively extract measurements of the length and width of an object, it can be crucial to use rotated bounding boxes that align with the orientation of the object. This approach enables more accurate and meaningful analysis of the objects within the image. [Image source](https://www.mdpi.com/2072-4292/13/21/4291)

### Object tracking in videos

- 🟢 [TCTrack](https://github.com/vision4robotics/TCTrack) -> Temporal Contexts for Aerial Tracking · *TCTrack OTB100 evaluation.*

- 🟡 [CFME](https://github.com/SY-Xuan/CFME) -> Object Tracking in Satellite Videos by Improved Correlation Filters With Motion Estimations · *Identify the benchmark sequences and scoring procedure for the tracking demo.*

- [TGraM](https://github.com/HeQibin/TGraM) -> Multi-Object Tracking in Satellite Videos with Graph-Based Multi-Task Modeling

- [satellite_video_mod_groundtruth](https://github.com/zhangjunpeng9354/satellite_video_mod_groundtruth) -> groundtruth on satellite video for evaluating moving object detection algorithm

- 🟡 [Moving-object-detection-DSFNet](https://github.com/ChaoXiao12/Moving-object-detection-DSFNet) -> DSFNet: Dynamic and Static Fusion Network for Moving Object Detection in Satellite Videos · *Confirm which frames and checkpoint were used for the final detection and tracking comparison.*

- 🟡 [HiFT](https://github.com/vision4robotics/HiFT) -> Hierarchical Feature Transformer for Aerial Tracking · *Resolve the HiFT configuration and checkpoint correspondence.*

- 🟡 [geo-trax](https://github.com/rfonod/geo-trax) -> extracts georeferenced vehicle trajectories from high-altitude bird's-eye-view drone video · *Identify the video sequence split and tracking evaluation settings.*

### Object detection with rotated bounding boxes

Orinted bounding boxes (OBB) are polygons representing rotated rectangles. For datasets checkout DOTA & HRSC2016. Start with Yolov8

- [mmrotate](https://github.com/open-mmlab/mmrotate) -> Rotated Object Detection Benchmark, with pretrained models and function for inferencing on very large images

- [OrientedDet](https://github.com/DL4EO/oriented-det) -> a lightweight PyTorch framework for rotated object detection in aerial and satellite imagery, with oriented models, geometry operations and DOTA support

- [OBBDetection](https://github.com/jbwang1997/OBBDetection) -> an oriented object detection library, which is based on MMdetection

- 🟡 [rotate-yolov3](https://github.com/ming71/rotate-yolov3) *(The guide flags difficulty matching the reported HRSC mAP. Verify the detector settings)* -> Rotation object detection implemented with yolov3. Also see 🟡 [yolov3-polygon](https://github.com/ming71/yolov3-polygon) *(Match the detector configuration and box convention to the selected benchmark)*

- 🟡 [DRBox](https://github.com/liulei01/DRBox) -> for detection tasks where the objects are orientated arbitrarily, e.g. vehicles, ships and airplanes · *Confirm the test annotations and scoring thresholds for the detector.*

- 🟡 [s2anet](https://github.com/csuhan/s2anet) -> Align Deep Features for Oriented Object Detection · *DOTA scores the test set externally. Original checkpoints require older code.*

- 🟡 [CFC-Net](https://github.com/ming71/CFC-Net) -> A Critical Feature Capturing Network for Arbitrary-Oriented Object Detection in Remote Sensing Images · *Match the detector configuration and box convention to the selected benchmark.*

- 🟡 [ReDet](https://github.com/csuhan/ReDet) -> A Rotation-equivariant Detector for Aerial Object Detection · *The DOTA server scores test predictions.*

- 🟡 [BBAVectors-Oriented-Object-Detection](https://github.com/yijingru/BBAVectors-Oriented-Object-Detection) -> Oriented Object Detection in Aerial Images with Box Boundary-Aware Vectors · *The guide fixes training and merging but explicitly sends the merged output to DOTA for the final mAP.*

- 🟡 [CSL_RetinaNet_Tensorflow](https://github.com/Thinklab-SJTU/CSL_RetinaNet_Tensorflow) -> Arbitrary-Oriented Object Detection with Circular Smooth Label · *The official oriented test score requires DOTA submission.*

- 🟡 [r3det-on-mmdetection](https://github.com/SJTU-Thinklab-Det/r3det-on-mmdetection) -> R3Det: Refined Single-Stage Detector with Feature Refinement for Rotating Object · *The official test score is produced by the external evaluator.*

- 🟡 [R-DFPN_FPN_Tensorflow](https://github.com/yangxue0827/R-DFPN_FPN_Tensorflow) -> Rotation Dense Feature Pyramid Networks (Tensorflow) · *The test partition and path from predictions to the reported AP need clarification.*

- 🟡 [R2CNN_Faster-RCNN_Tensorflow](https://github.com/DetectionTeamUCAS/R2CNN_Faster-RCNN_Tensorflow) -> Rotational region detection based on Faster-RCNN · *The official oriented leaderboard relies on external scoring.*

- 🟡 [Rotated-RetinaNet](https://github.com/ming71/Rotated-RetinaNet) -> implemented in pytorch, it supports the following datasets: DOTA, HRSC2016, ICDAR2013, ICDAR2015, UCAS-AOD, NWPU VHR-10, VOC2007 · *Match the detector configuration and box convention to the selected benchmark.*

- 🟡 [OBBDet_Swin](https://github.com/ming71/OBBDet_Swin) -> The sixth place winning solution in 2021 Gaofen Challenge · *Match the multiscale prediction merge and submission to the official competition result.*

- 🟡 [CG-Net](https://github.com/WeiZongqi/CG-Net) -> Learning Calibrated-Guidance for Object Detection in Aerial Images · *Final DOTA test scoring remains external.*

- 🟡 [OrientedRepPoints_DOTA](https://github.com/hukaixuan19970627/OrientedRepPoints_DOTA) -> Oriented RepPoints + Swin Transformer/ReResNet · *The detector needs dataset-specific image lists and external DOTA test scoring beyond the backbone setup.*

- 🟡 [yolov5_obb](https://github.com/hukaixuan19970627/yolov5_obb) -> yolov5 + Oriented Object Detection · *The guide explicitly directs polygon submissions to the DOTA service for the test mAP.*

- [How to Train YOLOv5 OBB](https://blog.roboflow.com/yolov5-for-oriented-object-detection/) -> YOLOv5 OBB tutorial and [YOLOv5 OBB noteboook](https://colab.research.google.com/drive/16nRwsioEYqWFLBF5VpT_NvELeOeupURM#scrollTo=1NZxhXTMWvek)

- 🟡 [OHDet_Tensorflow](https://github.com/SJTU-Thinklab-Det/OHDet_Tensorflow) -> can be applied to rotation detection and object heading detection · *Reproducing the DOTA test result instead requires external scoring.*

- 🟡 [Seodore](https://github.com/nijkah/Seodore) -> framework maintaining recent updates of mmdetection · *The official test-set result still depends on DOTA scoring.*

- 🟢 [Rotation-RetinaNet-PyTorch](https://github.com/HsLOL/Rotation-RetinaNet-PyTorch) -> oriented detector Rotation-RetinaNet implementation on Optical and SAR ship dataset · *Rotation RetinaNet SSDD.*

- [AIDet](https://github.com/jwwangchn/aidet) -> an open source object detection in aerial image toolbox based on MMDetection

- 🟡 [rotation-yolov5](https://github.com/BossZard/rotation-yolov5) -> rotation detection based on yolov5 · *Confirm the oriented annotation conversion and test split before using the inherited COCO evaluator.*

- [SLRDet](https://github.com/LUCKMOONLIGHT/SLRDet) -> project based on mmdetection to reimplement RRPN and use the model Faster R-CNN OBB

- 🟡 [AxisLearning](https://github.com/RSIA-LIESMARS-WHU/AxisLearning) -> Axis Learning for Orientated Objects Detection in Aerial Images · *Match the angle convention and test image partition to the checkpoint used for AP.*

- 🟡 [Detection_and_Recognition_in_Remote_Sensing_Image](https://github.com/whywhs/Detection_and_Recognition_in_Remote_Sensing_Image) -> This work uses PaNet to realize Detection and Recognition in Remote Sensing Image by MXNet · *The official test comparison requires DOTA evaluation.*

- 🟡 [DrBox-v2-tensorflow](https://github.com/ZongxuPan/DrBox-v2-tensorflow) -> tensorflow implementation of DrBox-v2 which is an improved detector with rotatable boxes for target detection in remote sensing images · *Recover the exact custom training samples and box annotations.*

- 🟡 [Rotation-EfficientDet-D0](https://github.com/HsLOL/Rotation-EfficientDet-D0) -> A PyTorch Implementation Rotation Detector based EfficientDet Detector, applied to custom rotation vehicle datasets · *The example does not identify a matching quantitative test protocol for the custom data.*

- 🟡 [DODet](https://github.com/yanqingyao1994/DODet) -> Dual alignment for oriented object detection, uses DOTA dataset · *Official DOTA test mAP requires external scoring.*

- 🟢 [GF-CSL](https://github.com/WangJian981002/GF-CSL) -> Gaussian Focal Loss: Learning Distribution Polarized Angle Prediction for Rotated Object Detection in Aerial Images · *GF-CSL HRSC2016.*

- 🟢 [Polar-Encodings](https://github.com/flyingshan/Learning-Polar-Encodings-For-Arbitrary-Oriented-Ship-Detection-In-SAR-Images) -> Learning Polar Encodings for Arbitrary-Oriented Ship Detection in SAR Images · *SSDD polar-encoding detection.*

- 🟡 [R-CenterNet](https://github.com/ZeroE04/R-CenterNet) -> detector for rotated-object based on CenterNet · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [piou](https://github.com/clobotics/piou) -> Orientated Object Detection; IoU Loss, applied to DOTA dataset · *Identify the oriented dataset configuration and corresponding evaluation mode.*

- 🟡 [DAFNe](https://github.com/steven-lang/DAFNe) -> A One-Stage Anchor-Free Approach for Oriented Object Detection · *The DOTA server scores test predictions.*

- 🟡 [AProNet](https://github.com/geovsion/AProNet) -> Detecting objects with precise orientation from aerial images. Applied to datasets DOTA and HRSC2016 · *Match the checkpoint and reference annotations to the reported score.*

- 🟡 [UCAS-AOD-benchmark](https://github.com/ming71/UCAS-AOD-benchmark) -> A benchmark of UCAS-AOD dataset · *The split lists are supplied. Match the upstream detector configuration and evaluation settings to the benchmark row.*

- 🟡 [RotateObjectDetection](https://github.com/XinzeLee/RotateObjectDetection) *(The reported run needs a fixed comparison split and checkpoint selection rule)* -> based on Ultralytics/yolov5, with adjustments to enable rotate prediction boxes. Also see 🟡 [PolygonObjectDetection](https://github.com/XinzeLee/PolygonObjectDetection) *(Identify the exact annotation conversion, validation list and weights behind the aerial comparison)*

- [AD-Toolbox](https://github.com/liuyanyi/AD-Toolbox) -> Aerial Detection Toolbox based on MMDetection and MMRotate, with support for more datasets

- 🟡 [GGHL](https://github.com/Shank2358/GGHL) -> A General Gaussian Heatmap Label Assignment for Arbitrary-Oriented Object Detection · *The DOTA server scores test predictions.*

- 🟡 [NPMMR-Det](https://github.com/Shank2358/NPMMR-Det) -> A Novel Nonlocal-Aware Pyramid and Multiscale Multitask Refinement Detector for Object Detection in Remote Sensing Images · *Recover the training image list and box conversion.*

- 🟡 [AOPG](https://github.com/jbwang1997/AOPG) -> Anchor-Free Oriented Proposal Generator for Object Detection · *Map the oriented proposal configuration to local DIOR-R evaluation instead of the inherited COCO test instructions.*

- 🔴 [SE2-Det](https://github.com/Virusxxxxxxx/SE2-Det) -> Semantic-Edge-Supervised Single-Stage Detector for Oriented Object Detection in Remote Sensing Imagery · *The release contains figures but the implementation is still forthcoming.*

- 🟡 [OrientedRepPoints](https://github.com/LiWentomng/OrientedRepPoints) -> Oriented RepPoints for Aerial Object Detection · *The DOTA server scores test predictions.*

- 🟡 [TS-Conv](https://github.com/Shank2358/TS-Conv) -> Task-wise Sampling Convolutions for Arbitrary-Oriented Object Detection in Aerial Images · *Official DOTA test mAP requires external scoring.*

- 🟡 [FCOSR](https://github.com/lzh420202/FCOSR) -> A Simple Anchor-free Rotated Detector for Aerial Object Detection. This implement is modified from mmdetection. See also 🟡 [TensorRT_Inference](https://github.com/lzh420202/TensorRT_Inference) *(Identify the engine precision and target hardware behind the reported detection speed.)* · *Use the benchmark evaluation service.*

- 🟡 [OBB_Detection](https://github.com/HsLOL/OBB_Detection) -> Finalist's solution in the track of Oriented Object Detection in Remote Sensing Images, 2022 Guangdong-Hong Kong-Macao Greater Bay Area International Algorithm Competition · *Match the multiscale prediction merge and submission to the official competition result.*

- 🟡 [sam-mmrotate](https://github.com/Li-Qingyun/sam-mmrotate) -> SAM (Segment Anything Model) for generating rotated bounding boxes with MMRotate, which is a comparison method of H2RBox-v2 · *Specify the prompt source and rotated detector checkpoint used for scoring.*

- 🟡 [mmrotate-dcfl](https://github.com/Chasel-Tsui/mmrotate-dcfl) -> Dynamic Coarse-to-Fine Learning for Oriented Tiny Object Detection · *The official DOTA 2.0 test AP requires external scoring.*

- 🟡 [h2rbox-mmrotate](https://github.com/yangxue0827/h2rbox-mmrotate) -> Horizontal Box Annotation is All You Need for Oriented Object Detection · *Official test scoring requires submission to the benchmark service.*

- 🟡 [Spatial-Transform-Decoupling](https://github.com/yuhongtian17/Spatial-Transform-Decoupling) -> Spatial Transform Decoupling for Oriented Object Detection · *Recovering the official test mAP still depends on external scoring.*

- 🟡 [ARS-DETR](https://github.com/httle/ARS-DETR) -> Aspect Ratio Sensitive Oriented Object Detection with Transformer · *Distinguish the aspect-ratio metric and evaluation configuration from the inherited AP50 example before comparing values.*

- 🟡 [CFINet](https://github.com/shaunyuan22/CFINet) -> Small Object Detection via Coarse-to-fine Proposal Generation and Imitation Learning. Introduces [SODA-A dataset](https://shaunyuan22.github.io/SODA/) · *Confirm the benchmark subset, patch merging and evaluation split behind the reported box AP.*

- 🟡 [FRCNN_git](https://github.com/runa91/FRCNN_git) -> Faster R-CNN implementation for rotated boxes · *Recreate the original rotated boxes and test-index file.*

- [From a first detection to ONNX: eleven lessons](https://deeplearning.earth/posts/2026-11-30_oriented_det_tutorial/) -> Hands-on notebooks on oriented detection, from box geometry and evaluation to tiled inference and ONNX export.

### Object detection enhanced by super resolution

- [Super-Resolution and Object Detection](https://medium.com/the-downlinq/super-resolution-and-object-detection-a-love-story-part-4-8ad971eef81e) -> Super-resolution is a relatively inexpensive enhancement that can improve object detection performance

- 🟡 [EESRGAN](https://github.com/Jakaria08/EESRGAN) -> Small-Object Detection in Remote Sensing Images with End-to-End Edge-Enhanced GAN and Object Detector Network · *Verify the separate generator and discriminator files used by the GAN JSON before reproducing the detector comparison.*

- [Mid-Low Resolution Remote Sensing Ship Detection Using Super-Resolved Feature Representation](https://www.preprints.org/manuscript/202108.0337/v1)

- 🟡 [EESRGAN](https://github.com/divyam96/EESRGAN) -> Small-Object Detection in Remote Sensing Images with End-to-End Edge-Enhanced GAN and Object Detector Network. Applied to COWC & [OGST](https://data.mendeley.com/datasets/bkxj8z84m9/3) datasets · *Reconcile checkpoint paths before testing.*

- 🟡 [FBNet](https://github.com/wdzhao123/FBNet) -> Feature Balance for Fine-Grained Object Classification in Aerial Images · *Match the test list and model parameters to the checkpoint used for the reported detections.*

- 🟢 [SuperYOLO](https://github.com/icey-zhang/SuperYOLO) -> SuperYOLO: Super Resolution Assisted Object Detection in Multimodal Remote Sensing Imagery · *SuperYOLO VEDAI RGB plus IR.*

### Salient object detection

Detecting the most noticeable or important object in a scene

- 🟡 [ACCoNet](https://github.com/MathLee/ACCoNet) -> Adjacent Context Coordination Network for Salient Object Detection in Optical Remote Sensing Images · *Align the backbone flag, original split and ground-truth directory with the selected saliency maps.*

- 🟡 [MCCNet](https://github.com/MathLee/MCCNet) -> Multi-Content Complementation Network for Salient Object Detection in Optical Remote Sensing Images · *Resolve the annotation partition and settings for the corresponding measurement file.*

- 🟡 [CorrNet](https://github.com/MathLee/CorrNet) -> Lightweight Salient Object Detection in Optical Remote Sensing Images via Feature Correlation · *Recover the training image list and VGG initialisation used for the desired dataset.*

- [Reading list for deep learning based Salient Object Detection in Optical Remote Sensing Images](https://github.com/MathLee/ORSI-SOD_Summary)

- [ORSSD-dataset](https://github.com/rmcong/ORSSD-dataset) -> salient object detection dataset

- [EORSSD-dataset](https://github.com/rmcong/EORSSD-dataset) -> Extended Optical Remote Sensing Saliency Detection (EORSSD) Dataset

- [DAFNet_TIP20](https://github.com/rmcong/DAFNet_TIP20) -> Dense Attention Fluid Network for Salient Object Detection in Optical Remote Sensing Images

- 🟡 [EMFINet](https://github.com/Kunye-Shen/EMFINet) -> Edge-Aware Multiscale Feature Integration Network for Salient Object Detection in Optical Remote Sensing Images · *Match the test image keys and metric computation to the trained model.*

- 🟡 [ERPNet](https://github.com/zxforchid/ERPNet) -> Edge-guided Recurrent Positioning Network for Salient Object Detection in Optical Remote Sensing Images · *Match the released maps to the checkpoint and evaluation procedure behind the comparison table.*

- 🟡 [FSMINet](https://github.com/zxforchid/FSMINet) -> Fully Squeezed Multi-Scale Inference Network for Fast and Accurate Saliency Detection in Optical Remote Sensing Images · *Match the ground-truth sets and scoring implementation to the quantitative table.*

- 🟡 [AGNet](https://github.com/NuaaYH/AGNet) -> AGNet: Attention Guided Network for Salient Object Detection in Optical Remote Sensing Images · *Match the segmentation test tiles and class mapping to the reported metric.*

- 🟡 [MSCNet](https://github.com/NuaaYH/MSCNet) -> A lightweight multi-scale context network for salient object detection in optical remote sensing images · *Match the segmentation test tiles and class mapping to the reported metric.*

- 🔴 [GPnet](https://github.com/liuyu1002/GPnet) -> Global Perception Network for Salient Object Detection in Remote Sensing Images · *Weights and component modules are present but the training implementation is deferred.*

- 🟡 [SeaNet](https://github.com/MathLee/SeaNet) -> Lightweight Salient Object Detection in Optical Remote Sensing Images via Semantic Matching and Edge Alignment · *Match the saliency maps to the reference masks and threshold convention.*

- 🟡 [GeleNet](https://github.com/MathLee/GeleNet) -> Salient Object Detection in Optical Remote Sensing Images Driven by Transformer · *Match the original train and test memberships for the selected benchmark.*

### Object detection - Buildings, rooftops & solar panels

- 🟡 [satellite_image_tinhouse_detector](https://github.com/yasserius/satellite_image_tinhouse_detector) -> Detection of tin houses from satellite/aerial images using the Tensorflow Object Detection API · *Match the pretrained detector to the held-out annotations and scoring procedure.*

- [Building Extraction with YOLT2 and SpaceNet Data](https://medium.com/the-downlinq/building-extraction-with-yolt2-and-spacenet-data-a926f9ffac4f)

- 🟡 [XBD-hurricanes](https://github.com/dbuscombe-usgs/XBD-hurricanes) -> Models for building (and building damage) detection in high-resolution (<1m) satellite and aerial imagery using a modified RetinaNet model · *Confirm which hurricanes are held out of the xBD training set.*

- 🟡 [ssd-spacenet](https://github.com/aurotripathy/ssd-spacenet) -> Detect buildings in the Spacenet dataset using Single Shot MultiBox Detector (SSD) · *Match the SpaceNet SSD checkpoint to the scoring image list.*


- 🟡 [3DBuildingInfoMap](https://github.com/LllC-mmd/3DBuildingInfoMap) -> simultaneous extraction of building height and footprint from Sentinel imagery using ResNet · *The pretrained inference guide does not establish which training labels and partitions reproduce the model comparison.*

- 🟡 [DeepSolaris](https://github.com/thinkpractice/DeepSolaris) -> a EuroStat project to detect solar panels in aerial images, further material [here](https://github.com/FHNW-IVGI/workshop_geopython2019/tree/master/Ex.02_SolarPanels) · *Confirm the Keras version and dependencies used for training.*

- 🟡 [ML_ObjectDetection_CAFO](https://github.com/Qberto/ML_ObjectDetection_CAFO) -> Detect Concentrated Animal Feeding Operations (CAFO) in Satellite Imagery · *Identify the held-out farm sites and reference boxes used for scoring.*

- 🟡 [Multi-level-Building-Detection-Framework](https://github.com/luoxiaoliaolan/Multi-level-Building-Detection-Framework) -> Multilevel Building Detection Framework in Remote Sensing Images Based on Convolutional Neural Networks · *Recover the building annotation conversion and evaluation scales.*

- [Automatic Damage Annotation on Post-Hurricane Satellite Imagery](https://dds-lab.github.io/disaster-damage-detection/) -> detect damaged buildings using tensorflow object detection API. With repos 🟡 [here](https://github.com/DDS-Lab/disaster-image-processing) *(Match the geographic split used by the Harvey pipeline to the downstream detection score.)* and 🟡 [here](https://github.com/annieyan/PreprocessSatelliteImagery-ObjectDetection) *(The splitter specifies 80/20 proportions. Match the held-out buildings to the SSD and Faster R-CNN comparison.)*

- 🟡 [mappingchallenge](https://github.com/krishanr/mappingchallenge) -> YOLOv5 applied to the AICrowd Mapping Challenge dataset · *Confirm the submission and scoring procedure used for the competition result.*

### Object detection - Ships, boats, vessels & wake

- [SAR-VesselBench](https://huggingface.co/roth1414/SAR-VesselBench) -> 32 Sentinel-1 dark-vessel detector checkpoints comparing encoder pretraining and label budgets on xView3-SAR. Terms vary by checkpoint. 🟢 [Code and evaluation](https://github.com/jroth1414/SAR-VesselBench) *(SAR-VesselBench frozen TEST tables)*.

- [Airbus Ship Detection Challenge](https://www.kaggle.com/c/airbus-ship-detection) -> using oriented bounding boxes. Read [Detecting ships in satellite imagery: five years later…](https://medium.com/artificialis/detecting-ships-in-satellite-imagery-five-years-later-28df2e83f987)

- 🟡 [kaggle-ships-in-Google-Earth-yolov8](https://github.com/robmarkcole/kaggle-ships-in-satellite-imagery-with-YOLOv8) -> Applying YOLOv8 to Kaggle Ships in Google Earth dataset · *Confirm that YOLOv5 and YOLOv8 used the same held-out scenes and annotation conversion.*

- [How hard is it for an AI to detect ships on satellite images?](https://medium.com/earthcube-stories/how-hard-it-is-for-an-ai-to-detect-ships-on-satellite-images-7265e34aadf0)


- [SARfish](https://github.com/MJCruickshank/SARfish) -> Ship detection in Sentinel 1 Synthetic Aperture Radar (SAR) imagery

- 🟡 [Arbitrary-Oriented Ship Detection through Center-Head Point Extraction](https://github.com/JinleiMa/ASD) · *Identify the trainval image list and confidence threshold used for precision.*

- 🟡 [ship_detection](https://github.com/rugg2/ship_detection) -> using an interesting combination of CNN classifier, Class Activation Mapping (CAM) & UNET segmentation · *Establish the held-out sample list and whether the metric uses images or cropped patches.*

- [Building a complete Ship detection algorithm using YOLOv3 and Planet satellite images](https://medium.com/intel-software-innovators/ship-detection-in-satellite-images-from-scratch-849ccfcc3072) -> covers finding and annotating data (using LabelMe), preprocessing large images into chips, and training Yolov3. 🟡 [Repo](https://github.com/amanbasu/ship-detection) *(The image lists are linked. Confirm how chip detections are merged and scored against full scenes.)*

- 🟡 [Ship-detection-in-satellite-images](https://github.com/zmf0507/Ship-detection-in-satellite-images) -> experiments with  UNET, YOLO, Mask R-CNN, SSD, Faster R-CNN, RETINA-NET · *Confirm the Keras version and dependencies used for training.*

- 🟡 [Ship-Detection-from-Satellite-Images-using-YOLOV4](https://github.com/debasis-dotcom/Ship-Detection-from-Satellite-Images-using-YOLOV4) -> uses Kaggle Airbus Ship Detection dataset · *Recover the exact training image list and scoring thresholds used in the detection notebook.*


- 🟡 [shipsnet-detector](https://github.com/rhammell/shipsnet-detector) -> Detect container ships in Planet imagery using machine learning · *Check how correlated image patches were separated between training and testing.*

- [Mask R-CNN for Ship Detection & Segmentation](https://medium.com/@gabogarza/mask-r-cnn-for-ship-detection-segmentation-a1108b5a083) blog post with 🟡 [repo](https://github.com/gabrielgarza/Mask_RCNN) *(Map ship-specific masks and image IDs to the evaluation code)*

- 🟡 [contrastive_SSL_ship_detection](https://github.com/alina2204/contrastive_SSL_ship_detection) -> Contrastive self supervised learning for ship detection in Sentinel 2 images · *Match the patch validation fraction and selected pretext checkpoint to the downstream run.*

- [Boat detection with multi-region-growing method in satellite images](https://medium.com/@ipmach/boat-detection-with-multi-region-growing-method-in-satellite-images-3339a6c29a8c)

- 🟡 [small-boat-detector](https://github.com/swricci/small-boat-detector) -> Trained yolo v3 model weights and configuration file to detect small boats in satellite imagery · *Match the Darknet test list and weights to the annotated boat images used for scoring.*

- [Satellite-Imagery-Datasets-Containing-Ships](https://github.com/JasonManesis/Satellite-Imagery-Datasets-Containing-Ships) -> A list of optical and radar satellite datasets for ship detection, classification, semantic segmentation and instance segmentation tasks

- 🟡 [vessel-detection-sentinels](https://github.com/allenai/vessel-detection-sentinels) -> Sentinel-1 and Sentinel-2 Vessel Detection · *Identify the exact observation rows for the detector being compared.*

- 🟡 [Ship-Detection](https://github.com/gouravbarkle/Ship-Detection) -> CNN approach for ship detection in the ocean using a satellite image · *Recover a compatible environment and the held-out image assignment.*

- [vesselTracker](https://github.com/carlossantamarizq/vesselTracker) -> Project based on reduced model of Yolov5 architecture using Pytorch. Custom dataset based on SAR imagery provided by Sentinel-1 through Earth Engine API

- 🟢 [marine-debris-ml-model](https://github.com/danieltyukov/marine-debris-ml-model) -> Marine Debris Detection using tensorflow object detection API · *MARIDA spectral classifier held-out accuracy.*

- 🟡 [SDGH-Net](https://github.com/WangZhenqing-RS/SDGH-Net-Ship-Detection-in-Optical-Remote-Sensing-Images-Based-on-Gaussian-Heatmap-Regression) -> Ship Detection in Optical Remote Sensing Images Based on Gaussian Heatmap Regression · *Confirm the Keras version and dependencies used for training.*

- 🟡 [LR-TSDet](https://github.com/Lausen-Ng/LR-TSDet) -> LR-TSDet: Towards Tiny Ship Detection in Low-Resolution Remote Sensing Images · *Map the tiny-ship split and specific detector recipe to the reported AP.*

- [FGSCR-42](https://github.com/DYH666/FGSCR-42) -> A public Dataset for Fine-Grained Ship Classification in Remote sensing images

- 🟢 [WakeNet](https://github.com/Lilytopia/WakeNet) -> Rethinking Automatic Ship Wake Detection: State-of-the-Art CNN-based Wake Detection via Optical Images · *WakeNet SWIM mAP.*

- [LEVIR-Ship](https://github.com/WindVChen/LEVIR-Ship) -> a dataset for tiny ship detection under medium-resolution remote sensing images

- 🟡 [Push-and-Pull-Network](https://github.com/WindVChen/Push-and-Pull-Network) -> Contrastive Learning for Fine-grained Ship Classification in Remote Sensing Images · *Match the training settings and evaluation split to the selected comparison.*

- 🟢 [DRENet](https://github.com/WindVChen/DRENet) -> A Degraded Reconstruction Enhancement-Based Method for Tiny Ship Detection in Remote Sensing Images With a New Large-Scale Dataset · *DRENet LEVIR-Ship.*

- 🟡 [xView3-The-First-Place-Solution](https://github.com/BloodAxe/xView3-The-First-Place-Solution) -> A winning solution for [xView 3](https://iuu.xview.us/) challenge (Vessel detection, classification and length estimation on Sentinetl-1 images). Contains trained models, inference pipeline and training code & configs to reproduce the results. · *Reproducing the official competition score needs the external benchmark and ensemble choices.*

- 🟡 [vessel-detection-viirs](https://github.com/allenai/vessel-detection-viirs) -> Model and service code for streaming vessel detections from VIIRS satellite imagery · *Match the labelled detections and operating threshold to the precision and recall comparison.*

- 🟡 [wakemodel_llmassist](https://github.com/pbeukema/wakemodel_llmassist) -> wake detection in Sentinel-2, uses an EfficientNet-B0 architecture adapted for keypoint detection · *Identify the exact scene collection, negative samples and partition behind the reported run.*

- 🟢 [ORFENet](https://github.com/dyl96/ORFENet) -> Tiny Object Detection in Remote Sensing Images Based on Object Reconstruction and Multiple Receptive Field Adaptive Feature Enhancement. Uses LEVIR-Ship & AI-TODv2 datasets · *ORFENet LEVIR-Ship detection.*

- 🟡 [mayrajeo S2 ship-detection](https://github.com/mayrajeo/ship-detection) -> Detecting marine vessels from Sentinel-2 imagery with YOLOv8 · *Match the ship reference images to the exact test annotations.*

- 🟡 [CHPDet](https://github.com/zf020114/CHPDet) -> PyTorch implementation of "Arbitrary-Oriented Ship Detection through Center-Head Point Extraction" · *The documented test score requires submission to an external evaluation service.*

- 🟡 [VDS2Raw](https://github.com/sirbastiano/VDS2Raw) -> VFNet with ResNet-18 for Vessel Detection in S-2 Raw Imagery · *Recover the matched raw and Sentinel-2 test scenes and annotations used for the detector.*

- 🔴 [Global Fishing Capacity - Vessel Detection Model](https://github.com/allenai/global_fishing_capacity_detector) -> from Allen.ai and using Maxar imagery · *The authors cannot release the proprietary Maxar training imagery.*

- 🟡 [4Channel-YOLO-Maritime-Detection](https://github.com/eraygencc/4Channel-YOLO-Maritime-Detection) -> four-channel RGB-NIR YOLOv11 pipeline for Sentinel-2 ship detection with weak-label refinement and Monte Carlo dropout uncertainty estimation · *Confirm the four-channel preprocessing and detection thresholds for the scored run.*

- [Vessel Detection](https://github.com/anisayari/vessel-detection) -> Gradio application and reproducible local inference wrapper for a fine-tuned YOLOv8 Sentinel-2 vessel detector

- 🟡 [Kitagawa](https://github.com/RaghavGohil/kitagawa) -> multi-sensor Sentinel-1/2 vessel-detection pipeline with cloud and land filtering, AIS correlation, classification and trajectory interpolation and forecasting · *Confirm the Sentinel download dates and labelled inference areas.*

- 🟡 [Trident](https://github.com/kbhujbal/Trident-synthetic_aperture_radar_maritime_vessel_detection_yolov8) -> SAR maritime vessel-detection pipeline combining Lee speckle filtering with YOLOv8 oriented bounding boxes, including SSDD preparation, training and inference · *Link the exact detector weights and test manifest to each reported result.*

- 🟡 [dark-vessel-detection](https://github.com/esamoun/dark-vessel-detection) -> Full-scene vessel detection on Sentinel-1 SAR, with AIS matching demonstrated over Danish waters. · *Confirm the dataset snapshot and checkpoint used for each training stage.*

### Object detection - Cars, vehicles & trains

- 🟡 [Detection of parkinglots and driveways with retinanet](https://github.com/spiyer99/retinanet) · *Recover the labelled SpaceNet parking and driveway validation sample.*

- 🟡 [pytorch-vedai](https://github.com/MichelHalmes/pytorch-vedai) -> object detection on the VEDAI dataset: Vehicle Detection in Aerial Imagery · *Confirm the VEDAI fold and box conversion used for evaluation.*

- 🟡 [Truck Detection with Sentinel-2 during COVID-19 crisis](https://github.com/hfisser/Truck_Detection_Sentinel2_COVID19) -> moving objects in Sentinel-2 data causes a specific reflectance relationship in the RGB, which looks like a rainbow, and serves as a marker for trucks. Improve accuracy by only analysing roads. Not using object detection but relevant. Also see [S2TD](https://github.com/hfisser/S2TD) · *Match the acquisition dates and road mask to the reference traffic counts for the study period.*

- 🟡 [cowc_car_counting](https://github.com/motokimura/cowc_car_counting) -> car counting on the. Not sctictly object detection but a CNN to predict the car count in a tile · *Identify the COWC regions and held-out counting labels used for validation.*

- 🟡 [CarCounting](https://github.com/JacksonPeoples/CarCounting) -> using Yolov3 & COWC dataset · *Identify which of the twelve scenes supplied the held-out car annotations for mAP.*

- 🟡 [Rotation-EfficientDet-D0](https://github.com/HsLOL/Rotation-EfficientDet-D0) -> PyTorch implementation of Rotated EfficientDet, applied to a custom rotation vehicle dataset (car counting) · *The example does not identify a matching quantitative test protocol for the custom data.*

- [RSVC2021-Dataset](https://github.com/YinongGuo/RSVC2021-Dataset) -> A dataset for Vehicle Counting in Remote Sensing images, created from the DOTA & ITCVD

- 🟡 [Vehicle-Counting-in-Very-Low-Resolution-Aerial-Images](https://github.com/hbsszq/Vehicle-Counting-in-Very-Low-Resolution-Aerial-Images) -> Vehicle Counting in Very Low-Resolution Aerial Images via Cross-Resolution Spatial Consistency and Intraresolution Time Continuity · *The guide defers image download and preprocessing instructions needed for the counting run.*

- 🟡 [detecting-trucks](https://github.com/datasciencecampus/detecting-trucks) -> detecting large vehicles in Sentinel-2 · *Recover the held-out truck scenes and detection thresholds.*

- 🟡 [geo-trax](https://github.com/rfonod/geo-trax) -> detects and tracks cars, buses, trucks & motorcycles in high-altitude drone video, output as georeferenced trajectories · *Identify the video sequence split and tracking evaluation settings.*

### Object detection - Planes & aircraft
- 🟡 [FlightScope_Bench](https://github.com/toelt-llc/FlightScope_Bench) -> A Deep Comprehensive Assessment of Aircraft Detection Algorithms in Satellite Imagery, including Faster RCNN, DETR, SSD, RTMdet, RetinaNet, CenterNet, YOLOv5, and YOLOv8 · *Match the HRPlanes version to the scored detection partition.*

- 🟡 [Faster RCNN to detect airplanes](https://github.com/ShubhankarRawat/Airplane-Detection-for-Satellites) · *Identify the held-out aircraft annotations and postprocessing thresholds for the comparison.*

- 🟡 [yoltv4](https://github.com/avanetten/yoltv4) includes examples on the [RarePlanes dataset](https://registry.opendata.aws/rareplanes/) · *Confirm the image tiles and detection thresholds used after slicing.*

- 🟡 [aircraft-detection](https://github.com/hakeemtfrank/aircraft-detection) -> experiments to test the performance of a Gaussian process (GP) classifier with various kernels on the UC Merced land use land cover (LULC) dataset · *Match the batch of aircraft experiments to its evaluation image list.*

- 🟡 [aircraft-detection-from-satellite-images-yolov3](https://github.com/emrekrtorun/aircraft-detection-from-satellite-images-yolov3) -> trained on kaggle cgi-planes-in-satellite-imagery-w-bboxes dataset · *Match the notebook’s training and validation lists to the aircraft annotations used for scoring.*

- 🟡 [HRPlanesv2-Data-Set](https://github.com/dilsadunsal/HRPlanesv2-Data-Set) -> YOLOv4 and YOLOv5 weights trained on the HRPlanesv2 dataset · *Match the YOLOv4 config and weights to the exact aircraft test list used for mAP.*

- 🟡 [Deep-Learning-for-Aircraft-Recognition](https://github.com/Shayan-Bravo/Deep-Learning-for-Aircraft-Recognition) -> A CNN model trained to classify and identify various military aircraft through satellite imagery · *Recover the actual aircraft image allocation and the final independent test procedure.*

- 🟡 [FRCNN-for-Aircraft-Detection](https://github.com/Huatsing-Lau/FRCNN-for-Aircraft-Detection) · *Match the checkpoint and reference annotations to the reported score.*

- 🟡 [ergo-planes-detector](https://github.com/evilsocket/ergo-planes-detector) -> An ergo based project that relies on a convolutional neural network to detect airplanes from satellite imagery, uses the PlanesNet dataset · *Confirm the Keras version and dependencies used for training.*

- 🟡 [pytorch-remote-sensing](https://github.com/miko7879/pytorch-remote-sensing) -> Aircraft detection using the 'Airbus Aircraft Detection' dataset and Faster-RCNN with ResNet-50 backbone using pytorch · *Confirm the test annotations and scoring thresholds for the detector.*

- 🟡 [FasterRCNN_ObjectDetection](https://github.com/UKMIITB/FasterRCNN_ObjectDetection) -> faster RCNN model for aircraft detection and localisation in satellite images and creating a webpage with live server for public usage · *Identify the exact annotation split and checkpoint used for test detections.*

- [HRPlanes](https://github.com/TolgaBkm/HRPlanes) -> weights of YOLOv4 and Faster R-CNN networks trained with HRPlanes dataset

- 🟡 [aerial-detection](https://github.com/alexbakr/aerial-detection) -> uses Yolov5 & Icevision · *The notebook splits images randomly. Recover the validation membership used for average precision.*


- 🟡 [rareplanes-yolov5](https://github.com/jeffaudi/rareplanes-yolov5) -> using YOLOv5 and the RarePlanes dataset to detect and classify sub-characteristics of aircraft, with [article](https://medium.com/artificialis/detecting-aircrafts-on-airbus-pleiades-imagery-with-yolov5-5f3d464b75ad) · *Verify the real and synthetic scene membership and the YOLOv5 revision used to score it.*

- 🟡 [OnlyPlanes](https://github.com/naivelogic/OnlyPlanes) -> Incrementally Tuning Synthetic Training Datasets for Satellite Object Detection · *Match the inference detections to the labelled aircraft test scenes.*
  
- 🟡 [Efficient-YOLO-RS-Airplane-Detection](https://github.com/RSandAI/Efficient-YOLO-RS-Airplane-Detection) - Implementation of YOLOv8 and YOLOv9 for efficient airplane detection in VHR satellite imagery (2025). · *Connect the released weights and image resolution to the exact evaluation list behind the detection table.*


### Object detection - Infrastructure & utilities

- 🟡 [wind-turbine-detector](https://github.com/lbborkowski/wind-turbine-detector) -> Wind Turbine Object Detection from Aerial Imagery Using TensorFlow Object Detection API · *Confirm the held-out turbine sites and the detector checkpoint used for scoring.*

- 🟡 [Water Tanks and Swimming Pools Detection](https://github.com/EduardoFernandes1410/PATREO-Dengue) -> uses Faster R-CNN · *Confirm the PyTorch version and dependencies used for training.*

- [PCAN](https://www.mdpi.com/2072-4292/13/7/1243) -> Part-Based Context Attention Network for Thermal Power Plant Detection in Remote Sensing Imagery, with [dataset](https://github.com/wenxinYin/AIR-TPPDD)

- 🟡 [WindTurbineDetection](https://github.com/nvriese1/WindTurbineDetection) -> Implementation of transfer learning approach using the YOLOv7 framework to detect and rapidly quantify wind turbines in raw LANDSAT and NAIP satellite imagery · *Freeze the source vintages and labelled turbine locations for the original AP calculation.*

- 🟡 [Arctic-Infrastructure-Detection-Paper](https://github.com/eliasm56/Arctic-Infrastructure-Detection-Paper) -> Convolutional Neural Networks for Automated Built Infrastructure Detection in the Arctic Using Sub-Meter Spatial Resolution Satellite Imagery [paper](https://www.mdpi.com/2072-4292/14/11/2719) · *The exact sub-metre scene and annotation inventory remains unresolved.*

### Object detection - Oil storage tank detection

Oil is stored in tanks at many points between extraction and sale, and the volume of oil in storage is an important economic indicator.

- [A Beginner’s Guide To Calculating Oil Storage Tank Occupancy With Help Of Satellite Imagery](https://medium.com/planet-stories/a-beginners-guide-to-calculating-oil-storage-tank-occupancy-with-help-of-satellite-imagery-e8f387200178)

- 🟡 [Oil-Tank-Volume-Estimation](https://github.com/kheyer/Oil-Tank-Volume-Estimation) -> combines object detection and classical computer vision · *Confirm the held-out source images and the conversion from tile detections to volume estimates.*


- [SubpixelCircleDetection](https://github.com/anttad/SubpixelCircleDetection) -> CIRCULAR-SHAPED OBJECT DETECTION IN LOW RESOLUTION SATELLITE IMAGES

- 🟡 [oil_well_detector](https://github.com/dzubke/oil_well_detector) -> detect oil wells in the Bakken oil field based on satellite imagery · *Recover the well locations assigned to the Bakken test set.*

- 🟡 [Fast-Large-Image-Object-Detection-yolov7](https://github.com/shah0nawaz/Fast-Large-Image-Object-Detection-yolov7) -> The oil yolov7 model is trained on oil storage tanks (OST) dataset · *Retrieve the exact annotated oil-object scenes and held-out patches.*

- 🟡 [Oiltank-Capacity-Detection](https://github.com/GeNiaaz/Oiltank-Capacity-Detection) -> Analyse storage tanks around the world and identify the external floating roof tanks. · *Recover the annotation partition and the conversion from detections to the capacity metric.*

### Object detection - Animals

A variety of techniques can be used to count animals, including object detection and instance segmentation. For convenience they are all listed here:

- 🟡 [cownter_strike](https://github.com/IssamLaradji/cownter_strike) -> counting cows, located with point-annotations, two models: CSRNet (a density-based method) & LCFCN (a detection-based method) · *Recover the survey sample and held-out animal annotations.*

- 🟡 [deepCattleCount](https://github.com/leoniehodel/deepCattleCount) -> CSRNet-based cattle counting in very high-resolution satellite imagery to study land use and policy impacts in the Brazilian Amazon · *Match the cattle-counting reference annotations and model parameters to the scored images.*

- 🟡 [CNN-Mosquito-Detection](https://github.com/sriramelango/CNN-Mosquito-Detection) -> determining the locations of potentially dangerous breeding grounds, compared YOLOv4, YOLOR & YOLOv5 · *Confirm the Roboflow export and test split used with the YOLOR-P6 settings.*

- 🟡 [Borowicz_etal_Spacewhale](https://github.com/lynch-lab/Borowicz_etal_Spacewhale) -> locate whales using ResNet · *Match the generated patches to the original survey scenes before scoring.*

- 🟡 [walrus-detection-and-count](https://github.com/sweetlhare/walrus-detection-and-count) -> uses Mask R-CNN instance segmentation · *Match the checkpoint to the held-out image strips and counting protocol.*

- 🟡 [MarineMammalsDetection](https://github.com/Pangoraw/MarineMammalsDetection) -> Weakly Supervised Detection of Marine Animals in High Resolution Aerial Images · *Confirm the marine mammal annotations and IoU threshold used in evaluation.*

- 🟡 [Audubon_F21](https://github.com/RiceD2KLab/Audubon_F21) ->  Deep object detection for waterbird monitoring using aerial imagery · *Reconstruct the limited annotated subset and distinction between species-level and bird-only labels.*

- 🟢 [Beluga Whale Detection from Satellite Imagery with Point Labels](https://github.com/VoyagerXvoyagerx/beluga-seeker/tree/main) · *Beluga YOLO-SAM comparison.*

- 🟡 [HerdNet](https://github.com/Alexandre-Delplanque/HerdNet) -> From Crowd to Herd Counting: How to Precisely Detect and Count African Mammals using Aerial Imagery and Deep Learning? · *Identify the species-specific annotation CSVs and checkpoint used for the comparison.*

- 🟡 [sat-rhino](https://github.com/sat-rhino/sat-rhino) -> evaluating a YOLOv12 model, plus tools for generating synthetic data in Blender · *Confirm the rhino survey regions and held-out detection annotations.*

- [DroneMegaDetector](https://github.com/ConservationDronesAI/DroneMegaDetector) -> code for paper: DroneMegaDetector, A Generalised Model For Detecting Large Mammals In Aerial Imagery

### Object detection - Miscellaneous

- [Object Detection and Image Segmentation with Deep Learning on Earth Observation Data: A Review](https://www.mdpi.com/2072-4292/12/10/1667)

- [awesome-aerial-object-detection bu murari023](https://github.com/murari023/awesome-aerial-object-detection), [another by visionxiang](https://github.com/visionxiang/awesome-object-detection-in-aerial-images) and [awesome-tiny-object-detection](https://github.com/kuanhungchen/awesome-tiny-object-detection) list many relevant papers

- 🟡 [Satellite Imagery Multiscale Rapid Detection with Windowed Networks (SIMRDWN)](https://github.com/avanetten/simrdwn) -> combines some of the leading object detection algorithms into a unified framework designed to detect objects both large and small in overhead imagery. Train models and test on arbitrary image sizes with YOLO (versions 2 and 3), Faster R-CNN, SSD, or R-FCN. · *Match the window sizes and merged detections to a specific held-out image list.*

- 🟡 [YOLTv4](https://github.com/avanetten/yoltv4) -> YOLTv4 is designed to detect objects in aerial or satellite imagery in arbitrarily large images that far exceed the ~600×600 pixel size typically ingested by deep learning object detection frameworks · *Confirm the image tiles and detection thresholds used after slicing.*

- 🟡 [Tensorflow Benchmarks for Object Detection in Aerial Images](https://github.com/yangxue0827/RotationDetection) · *Official test scoring depends on the DOTA evaluation service.*

- 🟡 [Pytorch Benchmarks for Object Detection in Aerial Images](https://github.com/dingjiansw101/AerialDetection) · *The framework supports preparation and training but the official held-out test mAP requires external scoring.*

- 🟡 [ASPDNet](https://github.com/liuqingjie/ASPDNet) -> Counting dense objects in remote sensing images · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [xview-yolov3](https://github.com/ultralytics/xview-yolov3) -> xView 2018 Object Detection Challenge: YOLOv3 Training and Inference · *The official competition test score requires external evaluation.*

- 🟡 [Faster RCNN for xView satellite data challenge](https://github.com/samirsen/small-object-detection) · *Reconstruct the training environment and original chip partition, then distinguish local AP from challenge scoring.*

- 🟡 [Object Detection Satellite Imagery Multi-vehicles Dataset (SIMD)](https://github.com/asimniazi63/Object-Detection-on-Satellite-Images) -> RetinaNet,Yolov3 and Faster RCNN for multi object detection on satellite images dataset · *The authors report a RetinaNet evaluation error.*

- 🟡 [SNIPER/AutoFocus](https://github.com/mahyarnajibi/SNIPER) -> an efficient multi-scale object detection training/inference algorithm · *The documented test score requires submission to an external evaluation service.*

- 🟡 [Electric-Pylon-Detection-in-RSI](https://github.com/qsjxyz/Electric-Pylon-Detection-in-RSI) -> a dataset which contains 1500 remote sensing images of electric pylons used to train ten deep learning models · *Confirm which dataset revision and partition were used by each of the ten detectors.*

- 🟡 [IS-Count](https://github.com/sustainlab-group/IS-Count) -> IS-Count is a sampling-based and learnable method for estimating the total object count in a region · *Recover the sampling draws or repeat protocol for the selected covariate raster and budget.*

- 🟡 [Clustered-Object-Detection-in-Aerial-Image](https://github.com/fyangneil/Clustered-Object-Detection-in-Aerial-Image) · *Confirm the cluster crop settings and merged detection scoring procedure.*

- 🟡 [yolov5s_for_satellite_imagery](https://github.com/KevinMuyaoGuo/yolov5s_for_satellite_imagery) -> yolov5s applied to the DOTA dataset · *Confirm the DOTA tile partition and box conversion behind the YOLOv5 score.*

- 🟡 [RetinaNet-PyTorch](https://github.com/HsLOL/RetinaNet-PyTorch) -> RetinaNet implementation on remote sensing ship dataset (SSDD) · *Establish a distinct held-out evaluation and its image IDs before comparing detector performance.*

- 🟡 [Detecting-Cyclone-Centers-Custom-YOLOv3](https://github.com/ShubhayanS/Detecting-Cyclone-Centers-Custom-YOLOv3) -> tropical cyclones (TCs) are intense warm-cored cyclonic vortices, developed from low-pressure systems over the tropical oceans and driven by complex air-sea interaction · *Match the downloaded weights to the storm holdout and centre localisation tolerance.*

- 🟡 [Object-Detection-YoloV3-RetinaNet-FasterRCNN](https://github.com/bostankhan6/Object-Detection-YoloV3-RetinaNet-FasterRCNN) -> trained on a private dataset · *Align checkpoint, class mapping and mAP settings across the three architectures.*

- 🟡 [Google-earth-Object-Recognition](https://github.com/InnovAIco/Google-earth-Object-Recognition) -> Code for training and evaluating on Dior Dataset (Google Earth Images) using RetinaNet and YOLOV5 · *Match the generated image lists and evaluation settings across both detectors.*

- 🟡 [Detection of Multiclass Objects in Optical Remote Sensing Images](https://github.com/WenchaoliuMUC/Detection-of-Multiclass-Objects-in-Optical-Remote-Sensing-Images) -> Detection of Multiclass Objects in Optical Remote Sensing Images · *The documented test score requires submission to an external evaluation service.*

- 🟡 [SB-MSN](https://github.com/weihancug/Sampling-Balance_Multi-stage_Network) -> Improving Training Instance Quality in Aerial Image Object Detection With a Sampling-Balance-Based Multistage Network · *Match the DIOR conversion and sampling settings to the target run.*

- 🟡 [yoltv5](https://github.com/avanetten/yoltv5) -> detects objects in arbitrarily large aerial or satellite images that far exceed the ~600×600 pixel size typically ingested by deep learning object detection frameworks. Uses YOLOv5 & pytorch · *Generic COCO validation does not establish the vehicle benchmark partition.*

- 🟡 [AIR](https://github.com/Accenture/AIR) -> A deep learning object detector framework written in Python for supporting Land Search and Rescue Missions · *Match the RetinaNet backbone and scoring thresholds to the reported detections.*

- 🟡 [dior_detect](https://github.com/hm-better/dior_detect) -> benchmarks for object detection on DIOR dataset · *Check whether the DIOR evaluation uses local labels or the inherited submission path.*

- 🟡 [OPLD-Pytorch](https://github.com/yf19970118/OPLD-Pytorch) -> Learning Point-Guided Localization for Detection in Remote Sensing Images · *Official DOTA test mAP requires external scoring.*

- 🟡 [F3Net](https://github.com/yxhnjust/F3Net) -> Feature Fusion and Filtration Network for Object Detection in Optical Remote Sensing Images · *Match the checkpoint and reference annotations to the reported score.*

- 🟡 [GLNet](https://github.com/Zhu1Teng/GLNet) -> Global to Local: Clip-LSTM-Based Object Detection From Remote Sensing Images · *The test release leaves the training recipe for the evaluated checkpoint unclear.*

- 🟡 [SRAF-Net](https://github.com/Complicateddd/SRAF-Net) -> A Scene-Relevant Anchor-Free Object Detection Network in Remote Sensing Images · *Confirm the test annotations and scoring thresholds for the detector.*

- 🟡 [SHAPObjectDetection](https://github.com/hiroki-kawauchi/SHAPObjectDetection) -> SHAP-Based Interpretable Object Detection Method for Satellite Imagery · *The guide defers data selection and regularisation details to the paper.*

- 🟡 [NWD](https://github.com/jwwangchn/NWD) -> A Normalized Gaussian Wasserstein Distance for Tiny Object Detection. Uses AI-TOD dataset · *Identify the exact annotation version and AI-TOD detector settings before using the framework test tooling.*

- 🟡 [MSFC-Net](https://github.com/ZhAnGToNG1/MSFC-Net) -> Multiscale Semantic Fusion-Guided Fractal Convolutional Object Detection Network for Optical Remote Sensing Imagery · *Confirm the merge procedure and obtain the official test mAP externally.*

- 🟡 [LO-Det](https://github.com/Shank2358/LO-Det) -> LO-Det: Lightweight Oriented Object Detection in Remote Sensing Images · *Preserve the original annotation filtering and coordinate convention for AP.*

- 🟡 [R2IPoints](https://github.com/shnew/R2IPoints) ->  Pursuing Rotation-Insensitive Point Representation for Aerial Object Detection · *Match the prepared oriented annotation set and checkpoint to this variant.*

- 🔴 [Object-Detection](https://github.com/xiaojs18/Object-Detection) -> Multi-Scale Object Detection with the Pixel Attention Mechanism in a Complex Background · *The network and feature pyramid code lack a complete detector training and scoring workflow.*

- 🟡 [mmdet-rfla](https://github.com/Chasel-Tsui/mmdet-rfla) -> RFLA: Gaussian Receptive based Label Assignment for Tiny Object Detection · *Replace the generic detector example with the matching AI-TOD configuration and scoring partition.*

- 🟡 [Interactive-Multi-Class-Tiny-Object-Detection](https://github.com/ChungYi347/Interactive-Multi-Class-Tiny-Object-Detection) -> Interactive Multi-Class Tiny-Object Detection · *Official test scoring requires the DOTA service.*

- 🟡 [small-object-detection-benchmark](https://github.com/fcakyon/small-object-detection-benchmark) -> Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection (SAHI) · *Confirm the xView or VisDrone image list and detection thresholds used for the comparison.*

- 🟡 [OD-Satellite-iSAID](https://github.com/muzairkhattak/OD-Satellite-iSAID) -> Object Detection in Aerial Images: A Case Study on Performance Improvement using iSAID · *Distinguish the local validation partition from the benchmark test submission.*

- 🟡 [Large-Selective-Kernel-Network](https://github.com/zcablii/Large-Selective-Kernel-Network) -> Large Selective Kernel Network for Remote Sensing Object Detection · *The paper test comparison requires benchmark submission for scoring.*

- 🟡 [Satellite_Imagery_Detection_YOLOV7](https://github.com/Radhika-Keni/Satellite_Imagery_Detection_YOLOV7) -> YOLOV7 applied to xView1 Dataset · *Confirm the test annotations and scoring thresholds for the detector.*

- 🟡 [FSANet](https://github.com/Lausen-Ng/FSANet) -> FSANet: Feature-and-Spatial-Aligned Network for Tiny Object Detection in Remote Sensing Images · *Trace the paper’s feature-alignment variant and corresponding box annotations.*

- 🟡 [OAN](https://github.com/Ranchosky/OAN) Fewer is More: Efficient Object Detection in Large Aerial Images, based on MMdetection · *The paper’s official test AP depends on external DOTA evaluation.*

- 🟡 [DOTA-C](https://github.com/hehaodong530/DOTA-C) -> evaluating the robustness of object detection models to 19 types of image quality degradation · *Match the corruption settings and source detector checkpoint to the reported robustness comparison.*

- 🟡 [SFRNet](https://github.com/Ranchosky/SFRNet) -> SFRNet: Fine-Grained Oriented Object Recognition via Separate Feature Refinement · *The original oriented test-set result needs external scoring.*

- 🟡 [contrail-seg](https://github.com/junzis/contrail-seg) -> Neural network models for contrail detection and segmentation · *Identify the exact 400 examples and checkpoint used in the 30-minute few-shot comparison.*

- 🟡 [DQ-DETR](https://github.com/hoiliu-0801/DQ-DETR) -> DETR with Dynamic Query for Tiny Object Detection, uses AI-TOD-v1 and AI-TOD-v2 Datasets · *Match the AI-TOD-V2 test annotations to the 36-epoch result.*

## Object counting

When the object count, but not its shape is required, U-net can be used to treat this as an image-to-image translation problem.

- 🟡 [centroid-unet](https://github.com/gicait/centroid-unet) -> Centroid-UNet is deep neural network model to detect centroids from satellite images · *Recover the held-out centroid annotations and matching tolerance used for scoring.*

- 🟡 [cownter_strike](https://github.com/IssamLaradji/cownter_strike) -> counting cows, located with point-annotations, two models: CSRNet (a density-based method) & LCFCN (a detection-based method) · *Recover the survey sample and held-out animal annotations.*

- 🟡 [Bayesian-Car-Counting](https://github.com/albinjal/Bayesian-Car-Counting) -> car counting in overhead imagery using Bayesian loss with point supervision on the COWC dataset · *Specify the COWC regions and patch selection for the counting comparison.*

- 🟢 [TreeMatch](https://github.com/dgominski/treematch) -> tree density estimation from satellite imagery using optimal transport and mixed strong and weak point supervision; includes the multi-sensor TinyTrees benchmark · *TreeMatch density regression.*

- 🟡 [DO-U-Net](https://github.com/ToyahJade/DO-U-Net) -> an effective approach for when the size of an object needs to be known, as well as the number of objects in the image, initially created to segment and count Internally Displaced People (IDP) camps in Afghanistan · *Match the supplied annotation files to the original images and counting evaluation.*


- 🟡 [Counting from Sky](https://github.com/gaoguangshuai/Counting-from-Sky-A-Large-scale-Dataset-for-Remote-Sensing-Object-Counting-and-A-Benchmark-Method) -> A Large-scale Dataset for Remote Sensing Object Counting and A Benchmark Method · *Establish the test image list and density-to-count scoring procedure for the saved model.*

- 🟡 [PSGCNet](https://github.com/gaoguangshuai/PSGCNet) -> PSGCNet: A Pyramidal Scale and Global Context Guided Network for Dense Object Counting in Remote Sensing Images · *Rebuild the non-building RSOC subsets using the published filenames.*

- 🟡 [psgcnet](https://github.com/gaoguangshuai/psgcnet) -> A Pyramidal Scale and Global Context Guided Network for Dense Object Counting in Remote-Sensing Images · *Rebuild the non-building RSOC subsets using the published filenames.*

#
## Regression

<p align="center">
  <img src="images/regression.png" width="300">
  <br>
  <b>Regression prediction of windspeed.</b>
</p>

Regression in remote sensing involves predicting continuous variables such as wind speed, tree height, or soil moisture from an image. Both classical machine learning and deep learning approaches can be used to accomplish this task. Classical machine learning utilizes feature engineering to extract numerical values from the input data, which are then used as input for a regression algorithm like linear regression. On the other hand, deep learning typically employs a convolutional neural network (CNN) to process the image data, followed by a fully connected neural network (FCNN) for regression. The FCNN is trained to map the input image to the desired output, providing predictions for the continuous variables of interest. 🟡 [Image source](https://github.com/h-fuzzy-logic/python-windspeed) *(Recover the station and time assignments behind the reported training and evaluation samples.)*

- 🔴 [TerraMoisture](https://github.com/prajzwal08/terramoisture) -> Daily soil moisture at 300 m and three depth intervals using TerraMind embeddings and environmental covariates; code and sample weights are available. · *The release explicitly excludes the metric, comparison and label-building scripts required to reconstruct the tables.*

- 🟡 [GEDI-BDL](https://github.com/langnico/GEDI-BDL) -> Global canopy height regression and uncertainty estimation from GEDI LIDAR waveforms with deep ensembles · *The GEDI orbit demo does not establish the full training and uncertainty evaluation settings.*

- 🟡 [Global-Canopy-Height-Map](https://github.com/AI4Forest/Global-Canopy-Height-Map) -> Estimating Canopy Height at Scale (ICML2024) · *Match the canopy reference footprints and geographic holdout to the model release.*

- 🟡 [HighResCanopyHeight](https://github.com/facebookresearch/HighResCanopyHeight) -> code for Meta paper: Very high resolution canopy height maps from RGB imagery using self-supervised vision transformer and convolutional decoder trained on Aerial Lidar · *Match the canopy height inference tiles to the ground reference measurements.*

- 🟡 [OpticalWaveGauging_DNN](https://github.com/OpticalWaveGauging/OpticalWaveGauging_DNN) -> Optical wave gauging using deep neural networks · *Identify the recording-level test split and reference measurements used for scoring.*

- 🟡 [satellite-pose-estimation](https://github.com/eio/satellite-pose-estimation) -> adapts a ResNet50 model architecture to perform pose estimation on several series of satellite images (both real and synthetic) · *Identify the pose benchmark partition and scoring configuration.*

- [Tropical Cyclone Wind Estimation Competition](https://mlhub.earth/10.34911/rdnt.xs53up) -> on RadiantEarth MLHub

- 🟡 [DengueNet](https://github.com/mimikuo365/DengueNet-IJCAI) -> DengueNet: Dengue Prediction using Spatiotemporal Satellite Imagery for Resource-Limited Countries · *Confirm the geographic and temporal holdout used to score dengue estimates.*

- 🟡 [tropical_cyclone_uq](https://github.com/nilsleh/tropical_cyclone_uq) -> Uncertainty Aware Tropical Cyclone Wind Speed Estimation from Satellite Data · *The launcher sets seed 63. Confirm the storm holdout and checkpoint used for uncertainty scoring.*

- 🟡 [AQNet](https://github.com/CoDIS-Lab/AQNet) -> Predicting air quality via multimodal AI and satellite imagery · *Confirm the monitoring-site assignment and final checkpoint for NO₂.*

- 🟡 [Soil Moisture Retrieval from Google Research](https://github.com/google-research/google-research/tree/master/soil_moisture_retrieval) -> A Deep Learning Data Fusion Model Using Sentinel-1/2, SoilGrids, SMAP, and GLDAS for Soil Moisture Retrieval · *Additional ISMN observations are needed for the full comparison.*

- 🟡 [temp-mosaiks](https://github.com/reed-colloton/temp-mosaiks) -> predict ground-level temperature with MOSAIKS · *Recover the Planet imagery grid and observation assignments behind the reported random-split R².*

- 🟡 [biomsharp](https://github.com/laiaalbors/biomsharp) -> Biomass Super-resolution for High AccuRacy Prediction · *Match the ESA biomass release, target grid and validation footprint for the chosen comparison.*

- 🟡 [TREASURE-NET](https://github.com/Global-Earth-Observation/threasure-net) -> Super-Resolved Canopy Height Mapping from Sentinel-2 Time Series Using LiDAR HD Reference Data across Metropolitan France · *Confirm the held-out low-resolution and reference image pairs for reconstruction scoring.*

- 🟡 [Seabed-Net](https://github.com/pagraf/Seabed-Net) -> A multi-task network for joint bathymetry and pixel-based seabed classification from remote sensing imagery in shallow waters, uses [MagicBathyNet](https://www.magicbathy.eu/magicbathynet.html) dataset · *Match the checkpoint and reference annotations to the reported score.*

- 🟡 [ECHOSAT](https://github.com/AI4Forest/ECHOSAT) -> Estimating Canopy Height Over Space And Time, uses a Swin Video UNet architecture that processes multi-sensor satellite data. · *Identify the held-out lidar footprints and years used for the canopy estimates.*

- [Popcorn](https://popcorn-population.github.io/) -> High-resolution Population Maps Derived from Sentinel-1 and Sentinel-2, with follow up work 🟡 [Bourbon](https://github.com/nandometzger/bourbon) *(Match the distilled model and census reference regions to the reported geographic comparison.)*

- 🟡 [UrbanControlNet](https://github.com/kailaisun/UrbanControlNet/) -> Envisioning Global Urban Development with Satellite Imagery and Generative AI. · *Establish the geographic holdout and grid definition for prediction scoring.*

- 🟡 [Emb2Heights](https://github.com/VMarsocci/emb2heights-baselines) -> baseline for the Emb2Heights challenge - trains and runs inference for a model that predicts sub-pixel land cover percentages (Building, Vegetation, Water) and continuous structure heights (nDSM) directly from Earth Observation embeddings · *Recover the evaluation regions and height references for the baseline predictions.*

- 🟡 [pixel-level-transformers](https://github.com/SvenLigensa/pixel-level-transformers) -> code for paper: Pixel-Level Transformers in Remote Sensing: A Canopy Height Case Study · *Identify the source Sentinel-2 patches and French lidar references expected by the evaluation configs.*

- 🔴 [AGBD-GFMs](https://github.com/ghjuliasialelli/AGBD-GFMs) -> supervised and foundation-model baselines for estimating above-ground biomass from Earth-observation data. Paper: Above-ground Biomass Estimation with Geospatial Foundation Models · *The documented data record containing embeddings, trained weights and figure inputs is explicitly pending release.*

- 🟡 [Physics-Informed Geo-AI](https://github.com/Esmaeel-A/Physics-Informed-Geo-AI) -> a TabNet-based physics-informed neural network combining AlphaEarth embeddings with hydrological equations to estimate daily irrigation intensity. · *Confirm the challenge input snapshot and spatial partition used for the accuracy comparison.*

- 🟡 [calibrated-spatial-uq](https://github.com/dpjohnsoIU/calibrated-spatial-uq) -> estimates calibrated per-pixel prediction intervals for NDVI and land surface temperature from frozen OlmoEarth embeddings. Code for paper: Calibrated spatial uncertainty for Earth observation foundation models via Matérn-motivated latent stochastic regularization · *Recreate the aligned imagery and embedding snapshot used by the four-quadrant comparison.*

- 🔴 [swiss-tree-species-mapping](https://github.com/yixin-zhou/swiss-tree-species-mapping) -> maps tree-species basal-area shares across Switzerland using aerial RGB imagery, LiDAR, AlphaEarth embeddings and climate data. Code for paper: National-scale mapping of tree species composition in Switzerland from high-resolution aerial imagery and multimodal data · *The authors withhold both NFI training records and the original five-fold index under a data-sharing agreement.*

#
## Cloud detection & removal

<p align="center">
  <img src="images/clouds.png" width="550">
  <br>
  <b>(left) False colour image and (right) a cloud & shadow mask.</b>
</p>

Clouds are a major issue in remote sensing images as they can obscure the underlying ground features. This hinders the accuracy and effectiveness of remote sensing analysis, as the obscured regions cannot be properly interpreted. In order to address this challenge, various techniques have been developed to detect clouds in remote sensing images. Both classical algorithms and deep learning approaches can be employed for cloud detection. Classical algorithms typically use threshold-based techniques and hand-crafted features to identify cloud pixels. However, these techniques can be limited in their accuracy and are sensitive to changes in image appearance and cloud structure. On the other hand, deep learning approaches leverage the power of convolutional neural networks (CNNs) to accurately detect clouds in remote sensing images. These models are trained on large datasets of remote sensing images, allowing them to learn and generalize the unique features and patterns of clouds. The generated cloud mask can be used to identify the cloud pixels and eliminate them from further analysis or, alternatively, cloud inpainting techniques can be used to fill in the gaps left by the clouds. This approach helps to improve the accuracy of remote sensing analysis and provides a clearer view of the ground, even in the presence of clouds. Image adapted from the paper 'Refined UNet Lite: End-to-End Lightweight Network for Edge-precise Cloud Detection'

- [CloudSEN12](https://github.com/cloudsen12) -> Sentinel 2 cloud dataset with a 🟡 [varierty of models here](https://github.com/cloudsen12/models) *(Recreate the imagery export and temporal filtering used for the reference input)*

- [Segmentation of Clouds in Satellite Images Using Deep Learning](https://medium.com/swlh/segmentation-of-clouds-in-satellite-images-using-deep-learning-a9f56e0aa83d) -> semantic segmentation using a Unet on the Kaggle 38-Cloud dataset

- [Cloud Detection in Satellite Imagery](https://www.azavea.com/blog/2021/02/08/cloud-detection-in-satellite-imagery/) compares FPN+ResNet18 and CheapLab architectures on Sentinel-2 L1C and L2A imagery

- 🟡 [Benchmarking Deep Learning models for Cloud Detection in Landsat-8 and Sentinel-2 images](https://github.com/IPL-UV/DL-L8S2-UV) · *Connect the inference notebook to the held-out reference masks used in the sensor comparison.*

- 🟡 [Landsat-8 to Proba-V Transfer Learning and Domain Adaptation for Cloud detection](https://github.com/IPL-UV/pvl8dagans) · *Identify the PROBA-V cloud-mask sample used to compare the GAN outputs.*

- 🟡 [Multitemporal Cloud Masking in Google Earth Engine](https://github.com/IPL-UV/ee_ipl_uv) · *Reconstruct the Earth Engine collection and Biome evaluation settings.*

- [s2cloudmask](https://github.com/daleroberts/s2cloudmask) -> Sentinel-2 Cloud and Shadow Detection using Machine Learning

- [sentinel2-cloud-detector](https://github.com/sentinel-hub/sentinel2-cloud-detector) -> Sentinel Hub Cloud Detector for Sentinel-2 images in Python

- [pyatsa](https://github.com/agroimpacts/pyatsa) -> Python package implementing the Automated Time-Series Analysis method for masking clouds in satellite imagery developed by Zhu and Helmer 2018

- 🟡 [decloud](https://github.com/CNES/decloud) -> Decloud enables the training of various deep nets to remove clouds in optical image, using e.g. Sentinel 1 & 2 · *Match the pretrained model to the evaluation dates and cloud-free references used for PSNR.*

- 🟡 [cloudless](https://github.com/BradNeuberg/cloudless) -> Deep learning pipeline for orbital satellite data for detecting clouds · *Processed training databases are linked but the original imagery used for annotation is restricted.*

- 🟡 [Deep-Gapfill](https://github.com/remicres/Deep-Gapfill) -> Official implementation of Optical image gap filling using deep convolutional autoencoder from optical and radar images · *Recover the OTBTF training parameters and held-out acquisition dates for the exported model.*

- 🟡 [satellite-cloud-removal-dip](https://github.com/cidcom/satellite-cloud-removal-dip) -> Satellite cloud removal with Deep Image Prior, with [paper](https://www.mdpi.com/2072-4292/14/6/1342) · *Match the collocated auxiliary imagery and optimisation stopping point to the reported example.*

- 🟡 [cloudFCN](https://github.com/aliFrancis/cloudFCN) -> Python 3 package for Fully Convolutional Network development, specifically for cloud masking · *Reconstruct the cleaned cloud masks used for model comparison.*

- [Fmask](https://github.com/GERSL/Fmask) -> Fmask (Function of mask) is used for automated clouds, cloud shadows, snow, and water masking for Landsats 4-9 and Sentinel 2 images, in Matlab. Also see [PyFmask](https://github.com/akalenda/PyFmask)

- [HOW TO USE DEEP LEARNING, PYTORCH LIGHTNING, AND THE PLANETARY COMPUTER TO PREDICT CLOUD COVER IN SATELLITE IMAGERY](https://www.drivendata.co/blog/cloud-cover-benchmark/)

- 🟡 [cloud-cover-winners](https://github.com/drivendataorg/cloud-cover-winners) -> winning submissions for the On Cloud N: Cloud Cover Detection Challenge · *The final leaderboard result depends on the challenge evaluation set.*

- 🟡 [On-Cloud-N: Cloud Cover Detection Challenge - 19th Place Solution](https://github.com/max-schaefer-dev/on-cloud-n-19th-place-solution) · *The competition ranking depends on a private test set.*

- [ukis-csmask](https://github.com/dlr-eoc/ukis-csmask) -> package to masks clouds in Sentinel-2, Landsat-8, Landsat-7 and Landsat-5 images

- [OpenSICDR](https://github.com/dr-lizhiwei/OpenSICDR) -> long list of satellite image cloud detection resources

- 🟡 [RS-Net](https://github.com/JacobJeppesen/RS-Net) ->  A cloud detection algorithm for satellite imagery based on deep learning · *Confirm which cloud reference masks and checkpoint produced the comparison.*

- 🟡 [Clouds-Segmentation-Project](https://github.com/TamirShalev/Clouds-Segmentation-Project) -> treats as a 3 class problem; Open clouds, Closed clouds and no clouds, uses pytorch on a dataset that consists of IR & Visual Grayscale images · *Verify the infrared and visible image pairing and test mask list.*

- 🟡 [STGAN](https://github.com/ermongroup/STGAN) -> STGAN for Cloud Removal in Satellite Images · *Select the final batch size and normalisation settings for the STGAN comparison.*

- 🟡 [mcgan-cvprw2017-pytorch](https://github.com/enomotokenji/mcgan-cvprw2017-pytorch) -> Filmy Cloud Removal on Satellite Imagery with Multispectral Conditional Generative Adversarial Nets · *Identify the compatible dependency versions and train/test manifest.*

- 🟡 [Cloud-Net: A semantic segmentation CNN for cloud detection](https://github.com/SorourMo/Cloud-Net-A-semantic-segmentation-CNN-for-cloud-detection) -> an end-to-end cloud detection algorithm for Landsat 8 imagery, trained on 38-Cloud Training Set · *The 38-Cloud test script generates predictions. Confirm the benchmark scoring step.*

- 🟢 [fcd](https://github.com/jnyborg/fcd) -> Fixed-Point GAN for Cloud Detection. A weakly-supervised approach, training with only image-level labels · *Fixed-point GAN Landsat-8 Biome.*

- 🟡 [CloudX-Net](https://github.com/sumitkanu/CloudX-Net) -> an efficient and robust architecture used for detection of clouds from satellite images · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [cloud_detection_using_satellite_data](https://github.com/ZhouPeng-NIMST/cloud_detection_using_satellite_data) -> performed on Sentinel 2 data · *Identify the scene split and model settings for the notebook’s cloud evaluation.*

- [Luojia1-Cloud-Detection](https://github.com/dedztbh/Luojia1-Cloud-Detection) -> Luojia-1 Satellite Visible Band Nighttime Imagery Cloud Detection

- 🟡 [SEN12MS-CR-TS](https://github.com/PatrickTUM/SEN12MS-CR-TS) -> A Remote Sensing Data Set for Multi-modal Multi-temporal Cloud Removal · *The example commands reference baseline_resnet.pth. Confirm the exact initial weights for the three-input comparison.*

- 🟡 [ES-CCGAN](https://github.com/AnnaCUG/ES-CCGAN) -> This is a dehazed method for remote sensing image, which based on CycleGAN · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [Cloud_Classification_DL](https://github.com/nishp763/Cloud_Classification_DL) -> Classifying cloud organization patterns from satellite images using Deep Learning techniques (Mask R-CNN) · *Identify the held-out cloud observations and decision threshold.*

- 🟡 [CNN-based-Cloud-Detection-Methods](https://github.com/LK-Peng/CNN-based-Cloud-Detection-Methods) -> Understanding the Role of Receptive Field of Convolutional Neural Network for Cloud Detection in Landsat 8 OLI Imagery · *Reconstruct the original band stack and test-image list before comparing accuracy.*

- [cloud-removal-deploy](https://github.com/XavierJiezou/cloud-removal-deploy) -> flask app for cloud removal

- 🟡 [CloudMattingGAN](https://github.com/flyakon/CloudMattingGAN) -> Generative Adversarial Training for Weakly Supervised Cloud Matting · *Match the cloud masks and cloud-free reference pairs to the scoring run.*

- [km_predict](https://github.com/kappazeta/km_predict) -> KappaMask, or km-predict, is a cloud detector for Sentinel-2 Level-1C and Level-2A input products applied to S2 full image prediction

- 🟡 [CDnet](https://github.com/nkszjx/CDnet-pytorch-master) -> CNN-Based Cloud Detection for Remote Sensing Imager · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [GLNET](https://github.com/wuchangsheng951/GLNET) -> Convolutional Neural Networks Based Remote Sensing Scene Classification under Clear and Cloudy Environments · *Reconstruct the sampling of training pixels and test pixels for the reported comparison.*

- 🟡 [CDnetV2](https://github.com/nkszjx/CDnetV2-pytorch-master) -> CNN-Based Cloud Detection for Remote Sensing Imagery With Cloud-Snow Coexistence · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [grouped-features-alignment](https://github.com/nkszjx/grouped-features-alignment) -> Unsupervised Domain Adaptation for Cloud Detection Based on Grouped Features Alignment and Entropy Minimization · *Match the archived evaluator to the source and target imagery lists used for adaptation.*

- [Detecting Cloud Cover Via Sentinel-2 Satellite Data](https://benjaminwarner.dev/2022/03/11/detecting-cloud-cover-via-satellite) -> blog post on Benjamin Warners Top-10 Percent Solution to DrivenData’s On CloudN Competition using fast.ai & customized version of XResNeXt50. 🟡 [Repo](https://github.com/warner-benjamin/code_for_blog_posts/tree/main/2022/drivendata_cloudn) *(The competition ranking requires external scoring of the final predictions.)*

- 🟡 [AISD](https://github.com/RSrscoder/AISD) -> Deeply supervised convolutional neural network for shadow detection based on a novel aerial shadow imagery dataset · *Match the reconstruction scale and checkpoint to the reference images used by the MATLAB scorer.*

- 🟡 [CloudGAN](https://github.com/JerrySchonenberg/CloudGAN) -> Detecting and Removing Clouds from RGB-images using Image Inpainting · *Match the cloud-mask generation settings to the held-out reference scenes.*

- 🟡 [Using GANs to Augment Data for Cloud Image Segmentation Task](https://github.com/jain15mayank/GAN-augmentation-cloud-image-segmentation) · *Recover the sky-image training sample and generated-to-real ratio for the PLS comparison.*

- 🟡 [Cloud-Segmentation-from-Satellite-Imagery](https://github.com/vedantk-b/Cloud-Segmentation-from-Satellite-Imagery) -> applied to Sentinel-2 dataset · *The public leaderboard mIoU depends on external scoring.*

- [HRC_WHU](https://github.com/dr-lizhiwei/HRC_WHU) -> High-Resolution Cloud Detection Dataset comprising 150 RGB images and a resolution varying from 0.5 to 15 m in different global regions

- 🟡 [MEcGANs](https://github.com/andrzejmizera/MEcGANs) -> Cloud Removal from Satellite Imagery using Multispectral Edge-filtered Conditional Generative Adversarial Networks · *Match the cloud masks and cloud-free reference pairs to the scoring run.*

- 🟡 [CloudXNet](https://github.com/shyamfec/CloudXNet) -> CloudX-net: A robust encoder-decoder architecture for cloud detection from satellite remote sensing images · *Confirm the TensorFlow version and dependencies used for training.*

- [cloud-buster](https://github.com/azavea/cloud-buster) -> Sentinel-2 L1C and L2A Imagery with Fewer Clouds

- [SatelliteCloudGenerator](https://github.com/cidcom/SatelliteCloudGenerator) -> A PyTorch-based tool to generate clouds for satellite images

- 🟡 [SEnSeI](https://github.com/aliFrancis/SEnSeI) -> A python 3 package for developing sensor independent deep learning models for cloud masking in satellite imagery · *Confirm the sensor mixture and held-out scenes behind the cloud-mask score.*

- 🟡 [cloud-detection-venus](https://github.com/pesekon2/cloud-detection-venus) -> Using Convolutional Neural Networks for Cloud Detection on VENμS Images over Multiple Land-Cover Types · *Match the VENµS labels and cloud masks to the evaluation dates.*

- 🟡 [explaining_cloud_effects](https://github.com/JakobCode/explaining_cloud_effects) -> Explaining the Effects of Clouds on Remote Sensing Scene Classification · *Confirm which cloud filtering and time windows produced the comparison data.*

- 🟡 [Clouds-Images-Segmentation](https://github.com/DavidHuji/Clouds-Images-Segmentation) -> Marine Stratocumulus Cloud-Type Classification from SEVIRI Using Convolutional Neural Networks · *Verify the infrared and visible image pairing and test mask list.*

- 🟡 [DeCloud-GAN](https://github.com/pixiedust18/DeCloud-GAN) -> DeCloud GAN: An Advanced Generative Adversarial Network for Removing Cloud Cover in Optical Remote Sensing Imagery · *Match the checkpoint and reference annotations to the reported score.*

- 🟡 [cloud_segmentation_comparative](https://github.com/toelt-llc/cloud_segmentation_comparative) -> BenchCloudVision: A Benchmark Analysis of Deep Learning Approaches for Cloud Detection and Segmentation in Remote Sensing Imagery · *Confirm the instance mask convention and test set used for AJI.*

- 🟡 [PLFM-Clouds-Removal](https://github.com/alessandrosebastianelli/PLFM-Clouds-Removal) -> Spatio-Temporal SAR-Optical Data Fusion for Cloud Removal via a Deep Hierarchical Model · *Match the cloud masks and cloud-free reference pairs to the scoring run.*

- [Cloud-removal-model-collection](https://github.com/littlebeen/Cloud-removal-model-collection) -> A collection of the existing end-to-end cloud removal models

- 🟡 [SEnSeIv2](https://github.com/aliFrancis/SEnSeIv2) -> Sensor Independent Cloud and Shadow Masking with Ambiguous Labels and Multimodal Inputs · *The YAML entry point still needs the original mix of training inputs.*

- 🟡 [cloud-detection-venus](https://github.com/pesekon2/cloud-detection-venus) -> Using Convolutional Neural Networks for Cloud Detection on VENμS Images over Multiple Land-Cover Types · *Match the VENµS labels and cloud masks to the evaluation dates.*

- 🟢 [UnCRtainTS](https://github.com/PatrickTUM/UnCRtainTS) -> Uncertainty Quantification for Cloud Removal in Optical Satellite Time Series · *UnCRtainTS SEN12MS-CR-TS reconstruction.*

- 🟢 [U-TILISE](https://github.com/prs-eth/U-TILISE) -> A Sequence-to-sequence Model for Cloud Removal in Optical Satellite Time Series · *U-TILISE EarthNet2021 IID test.*

- 🟡 [cloudtran](https://github.com/DionysisChristopoulos/cloudtran) -> Cloud removal from multi-temporal satellite images using axial transformer networks · *Confirm the sampling configuration and validation image selection.*

- 🟡 [self-supervised-cloud-detection](https://github.com/eudesyawog/self-supervised-cloud-detection) -> Self-supervised representation learning for cloud detection using Sentinel-2 images · *Match the source checkpoint and sampled labels to each accuracy result.*

- 🟡 [AGFlow-model](https://github.com/AGFlow-model/AGFlow-model) -> A timestamp-conditioned spatiotemporal flow-matching framework for asynchronous Sentinel-1 SAR / Sentinel-2 optical fusion, targeting cloud removal, missing-frame reconstruction, and anytime optical image generation · *Match the timestamp-conditioned reconstruction configuration to the held-out frames.*

#
## Change detection

<p align="center">
  <img src="images/change.png" width="950">
  <br>
  <b>(left) Initial and (middle) after some development, with (right) the change highlighted.</b>
</p>

Change detection is a vital component of remote sensing analysis, enabling the monitoring of landscape changes over time. This technique can be applied to identify a wide range of changes, including land use changes, urban development, coastal erosion, and deforestation. Change detection can be performed on a pair of images taken at different times, or by analyzing multiple images collected over a period of time. It is important to note that while change detection is primarily used to detect changes in the landscape, it can also be influenced by the presence of clouds and shadows. These dynamic elements can alter the appearance of the image, leading to false positives in change detection results. Therefore, it is essential to consider the impact of clouds and shadows on change detection analysis, and to employ appropriate methods to mitigate their influence. [Image source](https://www.mdpi.com/2072-4292/11/3/240)

- 🟢 [ChangeScan](https://github.com/DionysisChristopoulos/changescan) -> Training-free, open-vocabulary localisation of where and when a text-described change occurred in satellite or aerial image sequences. · *ChangeScan FCPrague retrieval.*

- [awesome-remote-sensing-change-detection](https://github.com/wenhwu/awesome-remote-sensing-change-detection) lists many datasets and publications

- [Change-Detection-Review](https://github.com/MinZHANG-WHU/Change-Detection-Review) -> A review of change detection methods, including code and open data sets for deep learning

- 🟡 [STANet](https://github.com/justchenhao/STANet) -> STANet for remote sensing image change detection · *The PAM training command needs a correction to its model arguments.*

- 🟡 [UNet-based-Unsupervised-Change-Detection](https://github.com/annabosman/UNet-based-Unsupervised-Change-Detection) -> A convolutional neural network (CNN) and semantic segmentation is implemented to detect the changes between the images, as well as classify the changes into the correct semantic class · *Confirm the paired image lists and held-out change masks used for the reported comparison.*

- 🟡 [BIT_CD](https://github.com/justchenhao/BIT_CD) -> Official Pytorch Implementation of Remote Sensing Image Change Detection with Transformers · *LEVIR-CD patch and split-list preparation is unclear.*

- 🟡 [Unstructured-change-detection-using-CNN](https://github.com/vbhavank/Unstructured-change-detection-using-CNN) · *The patch comparison example leaves the benchmark patch pairs and scoring rule unclear.*

- [QGIS plugin for applying change detection algorithms on high resolution satellite imagery](https://github.com/dymaxionlabs/massive-change-detection)

- 🟡 [Fully Convolutional Siamese Networks for Change Detection](https://github.com/rcdaudt/fully_convolutional_change_detection) · *The OSCD notebook lacks a versioned environment and per-model run instructions.*

- 🔴 [Urban Change Detection for Multispectral Earth Observation Using Convolutional Neural Networks](https://github.com/rcdaudt/patch_based_change_detection) -> used the Onera Satellite Change Detection (OSCD) dataset · *The two network definitions lack the training and scoring workflow for the paper.*

- 🟡 [IAug_CDNet](https://github.com/justchenhao/IAug_CDNet) -> Official Pytorch Implementation of Adversarial Instance Augmentation for Building Change Detection in Remote Sensing Images · *Match the generator checkpoint and synthetic examples to the downstream detector run.*

- 🟡 [dpm-rnn-public](https://github.com/olliestephenson/dpm-rnn-public) -> Code implementing a damage mapping method combining satellite data with deep learning · *Confirm event-specific acquisition pairs and reference labels for quantitative assessment.*

- 🟡 [SenseEarth2020-ChangeDetection](https://github.com/LiheYoung/SenseEarth2020-ChangeDetection) -> 1st place solution to the Satellite Image Change Detection Challenge hosted by SenseTime; predictions of five HRNet-based segmentation models are ensembled, serving as pseudo labels of unchanged areas · *The challenge ranking also requires official test evaluation and compatible dependencies.*

- 🟡 [KPCAMNet](https://github.com/I-Hope-Peace/KPCAMNet) -> Python implementation of the paper Unsupervised Change Detection in Multi-temporal VHR Images Based on Deep Kernel PCA Convolutional Mapping Network · *Confirm the training sample indices and held-out pixels used for each change dataset.*

- 🟡 [CDLab](https://github.com/Bobholamovic/CDLab) -> benchmarking deep learning-based change detection methods. · *Check the preprocessing used for WHU because sliding-window testing limits custom processing.*

- 🟡 [Siam-NestedUNet](https://github.com/likyoo/Siam-NestedUNet) -> SNUNet-CD: A Densely Connected Siamese Network for Change Detection of VHR Images · *The standalone CDD evaluator differs from the paper’s procedure.*

- 🟡 [SUNet-change_detection](https://github.com/ShaoRuizhe/SUNet-change_detection) -> Implementation of paper SUNet: Change Detection for Heterogeneous Remote Sensing Images from Satellite and UAV Using a Dual-Channel Fully Convolution Network · *Reconstruct the test partition and mask threshold used by the IoU computation.*

- 🟡 [Self-supervised Change Detection in Multi-view Remote Sensing Images](https://github.com/cyx669521/self-supervised_change_detetction) · *Confirm the PyTorch version and dependencies used for training.*

- 🟢 [MFPNet](https://github.com/wzjialang/MFPNet) -> Remote Sensing Change Detection Based on Multidirectional Adaptive Feature Fusion and Perceptual Similarity · *MFPNet LEVIR-CD F1.*

- [GitHub for the DIUx xView Detection Challenge](https://github.com/DIUx-xView) -> The xView2 Challenge focuses on automating the process of assessing building damage after a natural disaster

- 🟡 [DASNet](https://github.com/lehaifeng/DASNet) -> Dual attentive fully convolutional siamese networks for change detection of high-resolution satellite images · *Confirm the BCDD test list and preprocessing used by the default loader.*

- [planet-movement](https://github.com/rhammell/planet-movement) -> Find and process Planet image pairs to highlight object movement

- 🟡 [temporal-cluster-matching](https://github.com/microsoft/temporal-cluster-matching) -> detecting change in structure footprints from time series of remotely sensed imagery · *Confirm the change labels used to evaluate temporal cluster matching.*

- [autoRIFT](https://github.com/nasa-jpl/autoRIFT) -> fast and intelligent algorithm for finding the pixel displacement between two images

- 🟡 [DSAMNet](https://github.com/liumency/DSAMNet) -> A Deeply Supervised Attention Metric-Based Network and an Open Aerial Image Dataset for Remote Sensing Change Detection · *Specify the transformation of image pairs and checkpoint used for final IoU.*

- 🟡 [SRCDNet](https://github.com/liumency/SRCDNet) -> Super-resolution-based Change Detection Network with Stacked Attention Module for Images with Different Resolutions. SRCDNet is designed to learn and predict change maps from bi-temporal images with different resolutions · *Establish the degradation process and final evaluation checkpoint for scale four.*

- 🟡 [A deeply supervised image fusion network for change detection in high resolution bi-temporal remote sening images](https://github.com/GeoZcx/A-deeply-supervised-image-fusion-network-for-change-detection-in-remote-sensing-images) · *Match the Keras model and released image pairs to the checkpoint and evaluation procedure.*

- 🟡 [ChangeFormer](https://github.com/wgcban/ChangeFormer) -> A Transformer-Based Siamese Network for Change Detection. Uses transformer architecture to address the limitations of CNN in handling multi-scale long-range details. Demonstrates that ChangeFormer captures much finer details compared to the other SOTA methods, achieving better performance on benchmark datasets · *LEVIR-CD instructions and scripts specify different initial weights.*

- 🟡 [Heterogeneous_CD](https://github.com/llu025/Heterogeneous_CD) -> Heterogeneous Change Detection in Remote Sensing Images · *Match the checkpoint and reference annotations to the reported score.*

- 🔴 [ChangeDetectionProject](https://github.com/previtus/ChangeDetectionProject) -> Trying out Active Learning in with deep CNNs for Change detection on remote sensing data · *The guide says the original Swisstopo dataset is unavailable publicly.*

- 🟡 [DSFANet](https://github.com/rulixiang/DSFANet) -> Unsupervised Deep Slow Feature Analysis for Change Detection in Multi-Temporal Remote Sensing Images · *Confirm the paired scenes and reference change masks used to compute the reported score.*

- 🟡 [siamese-change-detection](https://github.com/mvkolos/siamese-change-detection) -> Targeted synthesis of multi-temporal remote sensing images for change detection using siamese neural networks · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [Bi-SRNet](https://github.com/ggsDing/Bi-SRNet) -> Bi-Temporal Semantic Reasoning for the Semantic Change Detection in HR Remote Sensing Images · *Confirm the PyTorch version and dependencies used for training.*

- 🔴 [SiROC](https://github.com/lukaskondmann/SiROC) -> Spatial Context Awareness for Unsupervised Change Detection in Optical Satellite Images. Applied to Sentinel-2 and high-resolution Planetscope imagery on four datasets · *The team lacks permission to share the three smaller datasets.*

- 🟡 [DSMSCN](https://github.com/I-Hope-Peace/DSMSCN) -> Tensorflow implementation for Change Detection in Multi-temporal VHR Images Based on Deep Siamese Multi-scale Convolutional Neural Networks · *Recover the exact labelled sample assignment used to compute validation loss.*

- 🟢 [RaVAEn](https://github.com/spaceml-org/RaVAEn) -> a lightweight, unsupervised approach for change detection in satellite data based on Variational Auto-Encoders (VAEs) with the specific purpose of on-board deployment. It flags changed areas to prioritise for downlink, shortening the response time · *RaVAEn small VAE.*

- 🟢 [SemiCD](https://github.com/wgcban/SemiCD) -> Revisiting Consistency Regularization for Semi-supervised Change Detection in Remote Sensing Images. Achieves the performance of supervised CD even with access to as little as 10% of the annotated training data · *SemiCD processed LEVIR-CD.*

- 🟡 [FCCDN_pytorch](https://github.com/chenpan0615/FCCDN_pytorch) -> FCCDN: Feature Constraint Network for VHR Image Change Detection. · *Match the checkpoint and reference annotations to the reported score.*

- 🟡 [INLPG_Python](https://github.com/zcsisiyao/INLPG_Python) -> Structure Consistency based Graph for Unsupervised Change Detection with Homogeneous and Heterogeneous Remote Sensing Images · *Match the input image pairs and graph settings to the reference change masks.*

- 🟡 [NSPG_Python](https://github.com/zcsisiyao/NSPG_Python) -> Nonlocal patch similarity based heterogeneous remote sensing change detection · *Identify the image pairs and patch similarity settings used for the published maps.*

- 🟡 [LGPNet-BCD](https://github.com/TongfeiLiu/LGPNet-BCD) -> Building Change Detection for VHR Remote Sensing Images via Local-Global Pyramid Network and Cross-Task Transfer Learning Strategy · *Derive the exact paired-image lists and mask conventions for the chosen benchmark.*

- 🟡 [DS_UNet](https://github.com/SebastianHafner/DS_UNet) -> Sentinel-1 and Sentinel-2 Data Fusion for Urban Change Detection using a Dual Stream U-Net, uses Onera Satellite Change Detection dataset · *Determine which dates and Sentinel scene pairs were held out for evaluation.*

- 🟡 [SiameseSSL](https://github.com/SebastianHafner/SiameseSSL) -> Urban change detection with a Dual-Task Siamese network and semi-supervised learning. Uses SpaceNet 7 dataset · *Confirm the source and target scenes used for the transfer comparison.*

- [CD-SOTA-methods](https://github.com/wgcban/CD-SOTA-methods) -> Remote sensing change detection: State-of-the-art methods and available datasets

- 🟡 [multimodalCD_ISPRS21](https://github.com/PatrickTUM/multimodalCD_ISPRS21) -> Fusing Multi-modal Data for Supervised Change Detection · *Match the paired modalities to the original change masks and test split.*

- 🟡 [Unsupervised-CD-in-SITS-using-DL-and-Graphs](https://github.com/ekalinicheva/Unsupervised-CD-in-SITS-using-DL-and-Graphs) -> Unsupervised Change Detection Analysis in Satellite Image Time Series using Deep Learning Combined with Graph-Based Approaches · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [LSNet](https://github.com/qaz670756/LSNet) ->  Extremely Light-Weight Siamese Network For Change Detection in Remote Sensing Image · *Confirm the paired image lists and held-out change masks used for the reported comparison.*

- 🔴 [End-to-end-CD-for-VHR-satellite-image](https://github.com/daifeng2016/End-to-end-CD-for-VHR-satellite-image) -> End-to-End Change Detection for High Resolution Satellite Images Using Improved UNet++ · *The script constructs the network and prints its output shape. Training and evaluation drivers are absent.*

- 🟡 [Semantic-Change-Detection](https://github.com/daifeng2016/Semantic-Change-Detection) -> SCDNET: A novel convolutional network for semantic change detection in high resolution optical remote sensing imagery · *Match the random split and paired images to the reported F1.*

- 🟡 [ERCNN-DRS_urban_change_monitoring](https://github.com/It4innovations/ERCNN-DRS_urban_change_monitoring) -> Neural Network-Based Urban Change Monitoring with Deep-Temporal Multispectral and SAR Remote Sensing Data · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [EGRCNN](https://github.com/luting-hnu/EGRCNN) -> Edge-guided Recurrent Convolutional Neural Network for Multi-temporal Remote Sensing Image Building Change Detection · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [Unsupervised-Remote-Sensing-Change-Detection](https://github.com/TangXu-Group/Unsupervised-Remote-Sensing-Change-Detection) -> An Unsupervised Remote Sensing Change Detection Method Based on Multiscale Graph Convolutional Network and Metric Learning · *Match the graph training settings to the evaluation pairs and reference change masks.*

- 🟡 [CropLand-CD](https://github.com/liumency/CropLand-CD) -> A CNN-transformer Network with Multi-scale Context Aggregation for Fine-grained Cropland Change Detection · *Trace the best validation model through a separate test-set scoring step.*

- 🟡 [contrastive-surface-image-pretraining](https://github.com/isaaccorley/contrastive-surface-image-pretraining) -> Supervising Remote Sensing Change Detection Models with 3D Surface Semantics · *Identify the exact pretraining partition and downstream log directory for this transfer.*

- 🟡 [dcvaVHROptical](https://github.com/sudipansaha/dcvaVHROptical) -> Unsupervised Deep Change Vector Analysis for Multiple-Change Detection in VHR Images · *Match the pretrained features and change threshold to the reference image pair and labels.*

- 🟡 [hyperdimensionalCD](https://github.com/sudipansaha/hyperdimensionalCD) -> Change Detection in Hyperdimensional Images Using Untrained Models · *Confirm the scene-specific sampling settings for the reported accuracy.*

- 🟡 [DSFANet](https://github.com/wwdAlger/DSFANet) -> Unsupervised Deep Slow Feature Analysis for Change Detection in Multi-Temporal Remote Sensing Images · *Match the training pixel count and sampling rule to the reported change map.*

- 🟡 [FCD-GAN-pytorch](https://github.com/Cwuwhu/FCD-GAN-pytorch) -> Fully Convolutional Change Detection Framework with Generative Adversarial Network (FCD-GAN) is a framework for change detection in multi-temporal remote sensing images · *Recover the scene membership of the training list and test pairs used for Kappa.*

- 🟡 [DARNet-CD](https://github.com/jimmyli08/DARNet-CD) -> A Densely Attentive Refinement Network for Change Detection Based on Very-High-Resolution Bitemporal Remote Sensing Images · *Recover exact tile assignments for the evaluation script.*

- 🟡 [xView2_Vulcan](https://github.com/RitwikGupta/xView2-Vulcan) -> Damage assessment using pre and post orthoimagery. Modified + productionized model based off the first-place model from the xView2 challenge. · *The official competition test score requires external evaluation.*

- 🟡 [ESCNet](https://github.com/Bobholamovic/ESCNet) -> An End-to-End Superpixel-Enhanced Change Detection Network for Very-High-Resolution Remote Sensing Images · *The demo does not establish the paper’s held-out image pairs and scoring procedure.*

 - 🟡 [deforestation-detection](https://github.com/vldkhramtsov/deforestation-detection) -> DEEP LEARNING FOR HIGH-FREQUENCY CHANGE DETECTION IN UKRAINIAN FOREST ECOSYSTEM WITH SENTINEL-2 · *Confirm the step from predicted deforestation masks to held-out metrics.*

- 🟡 [forest_change_detection](https://github.com/QuantuMobileSoftware/forest_change_detection) -> forest change segmentation with time-dependent models, including Siamese, UNet-LSTM, UNet-diff, UNet3D models · *Match the time-dependent model to its own test split and scorer.*

- 🟡 [SentinelClearcutDetection](https://github.com/vldkhramtsov/SentinelClearcutDetection) -> Scripts for deforestation detection on the Sentinel-2 Level-A images · *Match the downloadable tiles and dates to the held-out clearcut masks used for evaluation.*

- 🟡 [clearcut_detection](https://github.com/QuantuMobileSoftware/clearcut_detection) -> research & web-service for clearcut detection · *Match the mapped tile IDs and reference masks to the F1 notebook.*

- 🟡 [CDRL](https://github.com/cjf8899/CDRL) -> Unsupervised Change Detection Based on Image Reconstruction Loss · *Reconstruct the input patch lists for the referenced LEVIR release.*

- 🟡 [ddpm-cd](https://github.com/wgcban/ddpm-cd) ->  Remote Sensing Change Detection (Segmentation) using Denoising Diffusion Probabilistic Models · *Match the diffusion pretraining checkpoint to the downstream change run.*

- 🔴 [DreamCD](https://github.com/tangkai-RS/DreamCD) -> Change detection in remote sensing images · *The authors released a synthesis demo and deferred the remaining implementation.*

- [Remote-sensing-time-series-change-detection](https://github.com/liulianni1688/Remote-sensing-time-series-change-detection) -> Graph-based block-level urban change detection using Sentinel-2 time series

- 🟡 [dfc2021-msd-baseline](https://github.com/calebrob6/dfc2021-msd-baseline) -> Multitemporal Semantic Change Detection track of the 2021 IEEE GRSS Data Fusion Competition · *Recover the reference labels used to score the DFC2021 change predictions.*

- 🟡 [CorrFusionNet](https://github.com/rulixiang/CorrFusionNet) -> Multi-Temporal Scene Classification and Scene Change Detection with Correlation based Fusion · *Verify the date pairs and held-out change labels used for validation.*

- 🟡 [IRCNN](https://github.com/thebinyang/IRCNN) -> IRCNN: An Irregular-Time-Distanced Recurrent Convolutional Neural Network for Change Detection in Satellite Time Series · *Confirm the acquisition-time ordering, sample partition and checkpoint selected by the test script.*

- 🟡 [UTRNet](https://github.com/thebinyang/UTRNet) -> An Unsupervised Time-Distance-Guided Convolutional Recurrent Network for Change Detection in Irregularly Collected Images · *Match the temporal sampling and test labels to the reported result.*

- [open-cd](https://github.com/likyoo/open-cd) -> an open source change detection toolbox based on a series of open source general vision task tools

- 🟢 [Tiny_model_4_CD](https://github.com/AndreaCodegoni/Tiny_model_4_CD) -> TINYCD: A (Not So) Deep Learning Model For Change Detection. Uses LEVIR-CD & WHU-CD datasets · *TinyCD processed-data evaluation.*

- 🟢 [FHD](https://github.com/ZSVOS/FHD) -> Feature Hierarchical Differentiation for Remote Sensing Image Change Detection · *FHD LEVIR-CD.*

- 🟡 [building-expansion](https://github.com/reglab/building_expansion) -> Enhancing Environmental Enforcement with Near Real-Time Monitoring: Likelihood-Based Detection of Structural Expansion of Intensive Livestock Farms · *Planet geolocation metadata is withheld. Match the provided image arrays to the study’s weekly evaluation windows.*

- 🟡 [SaDL_CD](https://github.com/justchenhao/SaDL_CD) -> Semantic-aware Dense Representation Learning for Remote Sensing Image Change Detection · *Match the pretraining checkpoint to the downstream evaluation sample and protocol.*

- 🟡 [EGCTNet_pytorch](https://github.com/chen11221/EGCTNet_pytorch) -> Building Change Detection Based on an Edge-Guided Convolutional Neural Network Combined with a Transformer · *Confirm the patch lists used to compute the reported change metrics.*

- 🟡 [A-loss-function-for-change-detection](https://github.com/Chuan-shanjia/A-loss-function-for-change-detection) -> UAL: Unchanged Area Loss-Function for Change Detection Networks · *Reconstruct the runtime and validation protocol for the published loss comparison.*

- 🟡 [IEEE_TGRS_SSTFormer](https://github.com/yanhengwang-heu/IEEE_TGRS_SSTFormer) -> Spectral–Spatial–Temporal Transformers for Hyperspectral Image Change Detection · *The seeded demo specifies the dataset but leaves the compatible PyTorch environment unclear.*

- 🟡 [DMINet](https://github.com/ZhengJianwei2/DMINet) -> Change Detection on Remote Sensing Images Using Dual-Branch Multilevel Intertemporal Network · *Confirm the patch lists used to compute the reported change metrics.*

- 🟡 [AFCF3D-Net](https://github.com/wm-Githuber/AFCF3D-Net) -> Adjacent-level Feature Cross-Fusion with 3D CNN for Remote Sensing Image Change Detection · *Recover the patch coordinates and test list associated with the reported checkpoint.*

- 🟢 [DSAHRNet](https://github.com/Githubwujinming/DSAHRNet) -> A Deeply Attentive High-Resolution Network for Change Detection in Remote Sensing Images · *DSAHRNet SYSU-CD.*

- 🔴 [RDPNet](https://github.com/Chnja/RDPNet) -> RDP-Net: Region Detail Preserving Network for Change Detection · *The CDD instructions direct readers to request the dataset from its author.*

- 🟡 [BGAAE_CD](https://github.com/xauter/BGAAE_CD) -> Bipartite Graph Attention Autoencoders for Unsupervised Change Detection Using VHR Remote Sensing Images · *Confirm the paired image lists and held-out change masks used for the reported comparison.*

- 🟡 [Metric-CD](https://github.com/wgcban/Metric-CD) -> Deep Metric Learning for Unsupervised Change Detection in Remote Sensing Images · *Confirm the paired scenes and reference change masks used to compute the reported score.*

- 🟢 [HANet-CD](https://github.com/ChengxiHAN/HANet-CD) -> HANet: A hierarchical attention network for change detection with bi-temporal very-high-resolution remote sensing images · *HANet WHU change detection.*

- 🟡 [SRGCAE](https://github.com/ChenHongruixuan/SRGCAE) -> Unsupervised Multimodal Change Detection Based on Structural Relationship Graph Representation Learning · *Confirm the paired scenes and reference change masks used to compute the reported score.*

- 🟡 [change_detection_onera_baselines](https://github.com/previtus/change_detection_onera_baselines) -> Siamese version of U-Net baseline model · *Match the selected cities and mask transformation to the test metrics.*

- 🟡 [SiamCRNN](https://github.com/ChenHongruixuan/SiamCRNN) -> Change Detection in Multisource VHR Images via Deep Siamese Convolutional Multiple-Layers Recurrent Neural Network · *Resolve the local dataset lists and patch assignments before comparing precision and recall.*

- 🟡 [Graph-based methods for change detection in remote sensing images](https://github.com/jfflorez/Graph-based-methods-for-change-detection-in-remote-sensing-images) -> Graph Learning Based on Signal Smoothness Representation for Homogeneous and Heterogeneous Change Detection · *Verify which image pairs and graph settings produced the reported comparison.*

- 🟡 [TransUNetplus2](https://github.com/aj1365/TransUNetplus2) -> TransU-Net++: Rethinking attention gated TransU-Net for deforestation mapping. Uses the Amazon and Atlantic forest dataset · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [AR-CDNet](https://github.com/guanyuezhen/AR-CDNet) -> Towards Accurate and Reliable Change Detection of Remote Sensing Images via Knowledge Review and Online Uncertainty Estimation · *Resolve the model alias and checkpoint before attributing the Dice score.*

- 🟡 [CICNet](https://github.com/ZhengJianwei2/CICNet) -> Compact Intertemporal Coupling Network for Remote Sensing Change Detection · *Confirm the acquisition pairs and reference masks used for scoring.*

- 🟡 [BGINet](https://github.com/JackLiu-97/BGINet) -> Remote Sensing Image Change Detection with Graph Interaction · *Confirm the intended model and matching weights.*

- 🟡 [DSNUNet](https://github.com/NightSongs/DSNUNet) -> DSNUNet: An Improved Forest Change Detection Network by Combining Sentinel-1 and Sentinel-2 Images · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [Forest-CD](https://github.com/NightSongs/Forest-CD) -> Forest-CD: Forest Change Detection Network Based on VHR Images · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [S3Net_CD](https://github.com/OMEGA-RS/S3Net_CD) -> Superpixel-Guided Self-Supervised Learning Network for Change Detection in Multitemporal Image Change Detection · *Match the bundled image pair and superpixel labels to the network checkpoint and threshold used for scoring.*

- 🔴 [T-UNet](https://github.com/Pl-2000/T-UNet) -> T-UNet: Triplet UNet for Change Detection in High-Resolution Remote Sensing Images · *The release includes network modules but no executable training and evaluation pipeline.*

- 🟡 [UCDFormer](https://github.com/zhu-xlab/UCDFormer) -> UCDFormer: Unsupervised Change Detection Using a Transformer-driven Image Translation · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [satellite-change-events](https://github.com/utkarshmall13/satellite-change-events) -> Change Event Dataset for Discovery from Spatio-temporal Remote Sensing Imagery, uses Sentinel 2 CaiRoad & CalFire datasets · *Recover the event labels and temporal windows used for testing.*

- 🟡 [CACo](https://github.com/utkarshmall13/CACo) -> Change-Aware Sampling and Contrastive Learning for Satellite Images · *The guide lists custom sampling and several downstream evaluation setups as unfinished.*

- 🟡 [LightCDNet](https://github.com/NightSongs/LightCDNet) -> LightCDNet: Lightweight Change Detection Network Based on VHR Images · *Match the crop size and schedule to the corresponding test checkpoint.*

- 🟡 [OpenMineChangeDetection](https://github.com/Dibz15/OpenMineChangeDetection) -> Characterising Open Cast Mining from Satellite Data (Sentinel 2), implements TinyCD, LSNet & DDPM-CD · *Recover the selected mine pairs and hybrid masks before comparing F1.*

- 🟡 [multi-task-L-UNet](https://github.com/mpapadomanolaki/multi-task-L-UNet) -> A Deep Multi-Task Learning Framework Coupling Semantic Segmentation and Fully Convolutional LSTM Networks for Urban Change Detection. Applied to SpaceNet7 dataset · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [urban_change_detection](https://github.com/SebastianHafner/urban_change_detection) *(Confirm the source and target scenes used for the transfer comparison)* -> Detecting Urban Changes With Recurrent Neural Networks From Multitemporal Sentinel-2 Data. 🟡 [fabric](https://github.com/granularai/fabric) *(Match the feature archive and urban change masks to the reported comparison)* is another implementation

- 🟡 [UNetLSTM](https://github.com/mpapadomanolaki/UNetLSTM) -> Detecting Urban Changes With Recurrent Neural Networks From Multitemporal Sentinel-2 Data · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [SDACD](https://github.com/Perfect-You/SDACD) -> An End-to-end Supervised Domain Adaptation Framework for Cross-domain Change Detection · *Recover the original pair allocation to match the evaluation script.*

- 🟡 [CycleGAN-Based-DA-for-CD](https://github.com/pjsoto/CycleGAN-Based-DA-for-CD) -> CycleGAN-based Domain Adaptation for Deforestation Detection · *Confirm the source and target scenes used for the transfer comparison.*

- 🟢 [CGNet-CD](https://github.com/ChengxiHAN/CGNet-CD) -> Change Guiding Network: Incorporating Change Prior to Guide Change Detection in Remote Sensing Imagery · *CGNet WHU change detection.*

- 🟡 [PA-Former](https://github.com/liumency/PA-Former) -> PA-Former: Learning Prior-Aware Transformer for Remote Sensing Building Change Detection · *Confirm the PyTorch version and dependencies used for training.*

- 🔴 [AERNet](https://github.com/zjd1836/AERNet) -> AERNet: An Attention-Guided Edge Refinement Network and a Dataset for Remote Sensing Building Change Detection (HRCUS-CD) · *The network and metric modules lack a training pipeline for the linked dataset.*

- 🟢 [S1GFlood-Detection](https://github.com/Tamer-Saleh/S1GFlood-Detection) -> DAM-Net: Global Flood Detection from SAR Imagery Using Differential Attention Metric-Based Vision Transformers. Includes S1GFloods dataset · *DAM-Net S1GFloods.*

- 🟡 [Changen](https://github.com/Z-Zheng/Changen) -> Scalable Multi-Temporal Remote Sensing Change Data Generation via Simulating Stochastic Change Process · *Trace the synthetic generation settings and training corpus behind the released ChangeStar checkpoints.*

- 🟡 [TTP](https://github.com/KyanChen/TTP) -> Time Travelling Pixels: Bitemporal Features Integration with Foundation Model for Remote Sensing Image Change Detection · *Preserve the generated lists to match the original evaluation.*

- 🟡 [SAM-CD](https://github.com/ggsDing/SAM-CD) -> Adapting Segment Anything Model for Change Detection in HR Remote Sensing Images · *Preserve tile membership and the modified encoder version.*

- 🟡 [SCanNet](https://github.com/ggsDing/SCanNet) -> Joint Spatio-Temporal Modeling for Semantic Change Detection in Remote Sensing Images · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [ELGC-Net](https://github.com/techmn/elgcnet) -> Efficient Local-Global Context Aggregation for Remote Sensing Change Detection · *Confirm the patch lists used to compute the reported change metrics.*

- 🟡 [Official_Remote_Sensing_Mamba](https://github.com/walking-shadow/Official_Remote_Sensing_Mamba) -> RS-Mamba for Large Remote Sensing Image Dense Prediction · *Identify the Massachusetts Roads configuration and patch list rather than applying the classification example.*

- 🟡 [ChangeMamba](https://github.com/ChenHongruixuan/MambaCD) -> Remote Sensing Change Detection with Spatio-Temporal State Space Model · *Match the holdout list and inference weights to the selected change task.*

- 🟢 [ClearSCD](https://github.com/tangkai-RS/ClearSCD) -> Comprehensively leveraging semantics and change relationships for semantic change detection in high spatial resolution remote sensing imagery · *ClearSCD Hi-UCD-mini.*

- 🟢 [RSCaMa](https://github.com/Chen-Yang-Liu/RSCaMa) -> Remote Sensing Image Change Captioning with State Space Model · *RSCaMa LEVIR-CC captioning.*

- 🟡 [ChangeBind](https://github.com/techmn/changebind) -> A Hybrid Change Encoder for Remote Sensing Change Detection · *Match the paired data and change masks to the reported checkpoint.*

- 🟡 [OctaveNet](https://github.com/farhadinima75/OctaveNet) -> An efficient multi-scale pseudo-siamese network for change detection in remote sensing images · *Match the notebook’s training and test list files to the published segmentation split.*

- 🟡 [MaskCD](https://github.com/EricYu97/MaskCD) -> A Remote Sensing Change Detection Network Based on Mask Classification · *Confirm the paired image lists and held-out change masks used for the reported comparison.*

- 🟢 [I3PE](https://github.com/ChenHongruixuan/I3PE) -> Exchange means change: an unsupervised single-temporal change detection framework based on intra- and inter-image patch exchange · *I3PE Wuhan change detection.*

- 🟡 [BDANet](https://github.com/ShaneShen/BDANet-Building-Damage-Assessment) -> Multiscale Convolutional Neural Network with Cross-directional Attention for Building Damage Assessment from Satellite Images · *Confirm the PyTorch version and dependencies used for training.*

- 🟢 [BAN](https://github.com/likyoo/BAN) -> A New Learning Paradigm for Foundation Model-based Remote Sensing Change Detection · *BAN ViT-L/14 MiT-B0 on LEVIR-CD.*

- 🟡 [ubdd](https://github.com/fzmi/ubdd) -> Learning Efficient Unsupervised Satellite Image-based Building Damage Detection, uses xView2 · *The checkpoint link is marked as forthcoming. Retraining requires a separate run.*

- 🟡 [SGSLN](https://github.com/NJU-LHRS/offical-SGSLN) -> Exchanging Dual-Encoder–Decoder: A New Strategy for Change Detection With Semantic Guidance and Spatial Localization · *Identify the partition and normalisation statistics corresponding to the WHU comparison.*

- 🟢 [ChangeViT](https://github.com/zhuduowang/ChangeViT) -> Unleashing Plain Vision Transformers for Change Detection · *ChangeViT small on LEVIR-CD.*

- [pytorch-change-models](https://github.com/Z-Zheng/pytorch-change-models) -> out-of-box contemporary spatiotemporal change model implementations, standard metrics, and datasets

- 🟡 [FFCTL](https://github.com/lauraset/FFCTL) -> A full-level fused cross-task transfer learning method for building change detection using noise-robust pretrained networks on crowdsourced labels · *Match the inference file to each dataset and restore the original pixel masks.*

- 🟡 [SARAS-Net](https://github.com/f64051041/SARAS-Net) -> SARAS-Net: Scale And Relation Aware Siamese Network for Change Detection · *Confirm the paired image lists and held-out change masks used for the reported comparison.*

- 🟡 [Change_Detection_FCNs](https://github.com/DLoboT/Change_Detection_FCNs) -> Deforestation Detection with Fully Convolutional Networks in the Amazon Forest from Landsat-8 and Sentinel-2 Images · *Recover the per-fold scene assignments used to aggregate the pretrained FCN scores.*

- 🟡 [HyperNet](https://github.com/meiqihu/HyperNet) -> HyperNet: Self-Supervised Hyperspectral SpatialSpectral Feature Understanding Network for Hyperspectral Change Detection · *Confirm the labelled sample used for the downstream hyperspectral evaluation.*

- 🟡 [CMCDNet](https://github.com/CAU-HE/CMCDNet) -> CMCDNet: Cross-modal change detection flood extraction based on convolutional neural network · *Distinguish local scoring from submission mode in the inherited evaluation utilities.*

- 🟡 [Dsfer-Net](https://github.com/ShizhenChang/Dsfer-Net) -> A Deep Supervision and Feature Retrieval Network for Bitemporal Change Detection Using Modern Hopfield Network · *Confirm the PyTorch version and dependencies used for training.*

- [Simple-Remote-Sensing-Change-Detection-Framework](https://github.com/walking-shadow/Simple-Remote-Sensing-Change-Detection-Framework) -> Simplified implementation of remote sensing change detection based on Pytorch

- 🟡 [BCE-Net](https://github.com/liaochengcsu/BCE-Net) -> BCE-Net: Reliable Building Footprints Change Extraction based on Historical Map and Up-to-Date Images using Contrastive Learning · *Match those inputs to the released weights.*

- 🔴 [sits-change-detection](https://github.com/adebowaledaniel/sits-change-detection) -> Detecting Land Cover Changes Between Satellite Image Time Series By Exploiting Self-Supervised Representation Learning Capabilities · *The guide says the complete time series cannot be distributed.*

- 🟡 [USSFC-Net](https://github.com/SUST-reynole/USSFC-Net) -> Ultralightweight Spatial–Spectral Feature Cooperation Network for Change Detection in Remote Sensing Images · *Confirm the PyTorch version and dependencies used for training.*

- 🟢 [VcT_Remote_Sensing_Change_Detection](https://github.com/Event-AHU/VcT_Remote_Sensing_Change_Detection) -> VcT: Visual change Transformer for Remote Sensing Image Change Detection · *VcT processed change benchmark.*

- 🟡 [HabitAlp 2.0](https://github.com/hkristen/habitalp_2) -> Habitat and Land Cover Change Detection in Alpine Protected Areas: A Comparison of AI Architectures · *Revision training facts and efficiency figures additionally draw on specific W&B logs.*

- 🟡 [ChangeDINO](https://github.com/chingheng0808/ChangeDINO) -> DINOv3-Driven Building Change Detection in Optical Remote Sensing Imagery. · *Confirm the exact DINOv3 initialisation file and corresponding prepared scene splits for the chosen dataset.*

- 🔴 [mason_cd](https://github.com/blaz-r/mason_cd) -> Make Some Noise: Unsupervised Remote Sensing Change Detection Using Latent Space Perturbations · *The omitted backbone requires a separate access request.*

- 🟡 [Noise2Map](https://github.com/alishibli97/noise2map) ->  End-to-End Diffusion Model for Semantic Segmentation and Change Detection · *Confirm how the scene was partitioned into tiles.*

- 🟡 [MBCTD](https://github.com/abdelpy/MBCTD) -> Multi-Label Building Change Type Detection · *The inference release does not identify the exact held-out FOTBCD masks behind the reported mIoU.*

- 🟡 [FAIR-EO-CD-benchmark](https://github.com/biasvariancelabs/FAIR-EO-CD-benchmark) -> code for paper: A comprehensive and trustworthy benchmark of AI methods for change detection in Earth observation · *Pair the specific loader, model configuration and evaluation layer for the selected comparison.*

- 🔴 [CF-MAE](https://github.com/AnandaKrishnan11/CF-MAE) -> code for paper: CF-MAE: A Change-Fused Masked Autoencoder for Earth Observation-Based Multi-Hazard Change Detection · *The compiled PANDORA pretraining release is still marked as forthcoming.*

- 🟡 [BRCD](https://github.com/jfloresf17/brcd) -> training and evaluation code for multitemporal Sentinel-1/2 change detection of buildings and roads. · *Match the collaborative checkpoint and multitemporal split to the IoU table.*

- 🟡 [MambaCD (Buddhi19)](https://github.com/Buddhi19/MambaCD) -> code for paper: Precision Spatio-Temporal Feature Fusion for Robust Remote Sensing Change Detection. Extends ChangeMamba for binary change detection. · *Match the local LEVIR file lists and evaluation settings to the plus variant.*

#
## Time series

<p align="center">
  <img src="images/time-series.png" width="350">
  <br>
  <b>Prediction of the next image in a series.</b>
</p>

The analysis of time series observations in remote sensing data has numerous applications, including enhancing the accuracy of classification models and forecasting future patterns and events. [Image source](https://www.mdpi.com/2072-4292/13/23/4822). Note: since classifying crops and predicting crop yield are such prominent use case for time series data, these tasks have dedicated sections after this one.

- [LANDSAT Time Series Analysis for Multi-temporal Land Cover Classification using Random Forest](https://github.com/agr-ayush/Landsat-Time-Series-Analysis-for-Multi-Temporal-Land-Cover-Classification)

- 🔴 [temporalCNN](https://github.com/charlotte-pel/temporalCNN) -> Temporal Convolutional Neural Network for the Classification of Satellite Image Time Series · *The authors can only share subsamples of the original training and test sets.*

- 🟡 [pytorch-psetae](https://github.com/VSainteuf/pytorch-psetae) -> Satellite Image Time Series Classification with Pixel-Set Encoders and Temporal Self-Attention · *Match weights and normalisation from the same implementation revision before comparing older results.*

- [satflow](https://github.com/openclimatefix/satflow) -> optical flow models for predicting future satellite images from current and past ones

- 🟡 [esa-superresolution-forecasting](https://github.com/PiSchool/esa-superresolution-forecasting) -> Forecasting air pollution using ESA Sentinel-5p data, and an encoder-decoder convolutional LSTM neural network architecture · *Check which PROBA-V scenes have local references for scoring.*

- 🟢 [lightweight-temporal-attention-pytorch](https://github.com/VSainteuf/lightweight-temporal-attention-pytorch) -> Light Temporal Attention Encoder (L-TAE) for satellite image time series · *PSE-LTAE SentinelAgri evaluation.*

- [dtwSat](https://github.com/vwmaus/dtwSat) -> Time-Weighted Dynamic Time Warping for satellite image time series analysis

- 🟢 [MTLCC](https://github.com/MarcCoru/MTLCC) -> Multitemporal Land Cover Classification Network. A recurrent neural network approach to encode multi-temporal data for land cover classification · *MTLCC ConvGRU.*

- 🟡 [PWWB](https://github.com/PannuMuthu/PWWB) -> Real-Time Spatiotemporal Air Pollution Prediction with Deep Convolutional LSTM through Satellite Image Analysis · *Confirm the Keras version and dependencies used for training.*

- 🟡 [spaceweather](https://github.com/sarttiso/spaceweather) -> predicting geomagnetic storms from satellite measurements of the solar wind and solar corona, uses LSTMs · *Confirm the training and verification periods used to generate the manuscript plots.*

- 🟡 [ConvTimeLSTM](https://github.com/jdiaz4302/ConvTimeLSTM) -> Extension of ConvLSTM and Time-LSTM for irregularly spaced images, appropriate for Remote Sensing · *Identify the withheld sequence dates and scoring horizon for the notebook predictions.*

- 🟡 [ConvLSTM](https://github.com/Zewen-Shang/ConvLstm/tree/master) -> a PyTorch implementation of convolutional LSTM networks for precipitation nowcasting · *The training environment and dependency versions remain unclear.*

- 🟡 [dl-time-series](https://github.com/NexGenMap/dl-time-series) -> Deep Learning algorithms applied to characterization of Remote Sensing time-series · *Confirm the temporal partition used for the deforestation test sequence.*

- 🟢 [tpe](https://github.com/jnyborg/tpe) -> Generalized Classification of Satellite Image Time Series With Thermal Positional Encoding · *Thermal positional encoding on TimeMatch.*

- 🟢 [wildfire_forecasting](https://github.com/Orion-AI-Lab/wildfire_forecasting) -> Deep Learning Methods for Daily Wildfire Danger Forecasting. Uses ConvLSTM · *Greece daily wildfire LSTM.*

- 🟢 [satellite_image_forecasting](https://github.com/rudolfwilliam/satellite_image_forecasting) -> predict future satellite images from past ones using features such as precipitation and elevation maps. Entry for the [EarthNet2021](https://www.earthnet.tech/) challenge · *Satellite forecasting IID test.*

- 🟡 [Deep Learning for Cloud Gap-Filling on Normalized Difference Vegetation Index using Sentinel Time-Series](https://github.com/Agri-Hub/Deep-Learning-for-Cloud-Gap-Filling-on-Normalized-Difference-Vegetation-Index) -> A CNN-RNN based model that identifies correlations between optical and SAR data and exports dense Normalized Difference Vegetation Index (NDVI) time-series of a static 6-day time resolution and can be used for Events Detection tasks · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [DeepSatModels](https://github.com/michaeltrs/DeepSatModels) -> ViTs for SITS: Vision Transformers for Satellite Image Time Series · *Identify the exact context pretraining run and downstream fold for the reported result.*

- 🟡 [Presto](https://github.com/nasaharvest/presto) -> Lightweight, Pre-trained Transformers for Remote Sensing Timeseries · *Match the chosen checkpoint and task-specific sampling to the published comparison.*

- 🟡 [LULC mapping using time series data & spectral bands](https://github.com/developmentseed/time-series-for-lulc) -> uses 1D convolutions that learn from time-series data. Accompanies blog post: [Time-Traveling Pixels: A Journey into Land Use Modeling](https://developmentseed.org/blog/2023-06-29-time-travel-pixels) · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [hurricane-net](https://github.com/hammad93/hurricane-net) -> A deep learning framework for forecasting Atlantic hurricane trajectory and intensity. · *Freeze the storm archive and train/test chronology for the forecast error calculation.*

- 🟡 [CAPES](https://github.com/twin22jw/CAPES/tree/main) -> Construction changes are detected using the U-net model and satellite time series · *Confirm the TensorFlow version and dependencies used for training.*

- 🟢 [Exchanger4SITS](https://github.com/TotalVariation/Exchanger4SITS) -> Rethinking the Encoding of Satellite Image Time Series · *Exchanger Mask2Former PASTIS.*

- 🟡 [Rapid Wildfire Hotspot Detection Using Self-Supervised Learning on Temporal Remote Sensing Data](https://github.com/links-ads/igarss-multi-temporal-hotspot-detection) · *Verify which fire events and dates were held out for scoring.*

- 🟡 [stenn-pytorch](https://github.com/ThinkPak/stenn-pytorch) -> A Spatio-temporal Encoding Neural Network for Semantic Segmentation of Satellite Image Time Series · *Recover the dates and regions held out of the sequence model.*

- 🟡 [RQUNet-DPC](https://github.com/trile83/RQUNet-DPC) -> Dense Predictive Coding and UNet framework for satellite image time series segmentation · *Reconstruct the sampled image sequences used in the comparison.*

- 🟡 [encroaching-species-cerrado](https://github.com/osmarluiz/encroaching-species-cerrado) -> Detecting Encroaching Species in the Cerrado Using Deep Learning Time-Series Classification · *Separate results for random and geographic splits of the species observations.*

- 🟢 [SITS-Former](https://github.com/linlei1214/SITS-Former) -> SITS-Former: A Pre-Trained Spatio-Spectral-Temporal Representation Model for Sentinel-2 Time Series Classification · *SITS-Former supervised transfer.*

- 🟡 [graph-dynamic-earth-net](https://github.com/corentin-dfg/graph-dynamic-earth-net) -> Graph Dynamic Earth Net: Spatio-Temporal Graph Benchmark for Satellite Image Time Series [paper](https://ieeexplore.ieee.org/abstract/document/10281458) · *The precomputed data link is empty. Build the graphs from raw data.*

- 🟡 [multi-stage-convSTAR-network](https://github.com/0zgur0/multi-stage-convSTAR-network) -> Pytorch implementation for hierarchical time series classification with multi-stage convolutional RNN · *Confirm the PyTorch version and dependencies used for training.*

- 🟢 [RESTORE-DiT](https://github.com/SQD1/RESTORE-DiT) -> Reliable satellite image time series reconstruction by multimodal sequential diffusion transformer · *RESTORE-DiT PASTIS-R reconstruction.*

- 🟢 [CanadaFireSat](https://github.com/eceo-epfl/CanadaFireSat-Model) -> CNN-based using ResNet encoders and Transformer-based using ViT encoders · *CanadaFireSat ResNet MULTI segmentation.*

- 🟡 [MMNet](https://github.com/YXu556/MMNet) -> Integration of Snapshot and Time Series Data for Improving SMAP Soil Moisture Downscaling · *Match station exclusions, export dates and fold membership to the reference evaluation.*

- 🔴 [CNN-LSTM_for_DSM](https://github.com/leizhang-geo/CNN-LSTM_for_DSM) -> A CNN-LSTM model for soil organic carbon content prediction with long time series of MODIS-based phenological variables · *The sample table used for training requires a request to the author.*

- 🟡 [S-TSViT](https://github.com/hukaiems/Spiking_Temporo-Spatial_Vision_Transformer) -> Spiking Temporo-Spatial Vision Transformer for satellite image time series analysis · *Verify that the backup split CSV matches the published fold.*

- 🔴 [rice-irrigation-mapping-s1s2](https://github.com/microsoft/rice-irrigation-mapping-s1s2) -> Mapping rice irrigation using Sentinel-1 and Sentinel-2 data · *The authors identify the field observations for approximately 1,400 plots as proprietary.*

- [Terrascope openEO Algorithm Catalog](https://github.com/VITObelgium/openeo_algorithm_catalog) -> catalog of reusable openEO processes for Sentinel-1/2 MOGPR reconstruction, phenology and peak detection, Whittaker smoothing, biophysical variables, and spectral indices

- 🟡 [RBC-SatImg](https://github.com/neu-spiral/RBC-SatImg) -> recursive Bayesian classification framework for satellite-image time series, demonstrated on land-cover and water mapping and deforestation detection · *Match the WATNet weights and imagery to the reference water masks.*

- 🟡 [E²Forecast](https://github.com/ucam-eo/e2forecast) -> forecasts Earth-observation foundation-model embeddings at arbitrary dates from irregular observation histories, with uncertainty estimates and anomaly-based change detection. Code for paper: Forecasting Earth Surface Change in Embedding Space · *The GSA anomaly component is explicitly unreleased, leaving the combined comparison incomplete.*

- 🟢 [MiSTR](https://github.com/timgzhou/MiSTR) -> code for paper: MiSTR: Adaptively Mixing Spatiotemporal Resolution for Satellite Image Time Series. Uses coarse seasonal composites and adds finer tokens where and when the task needs them. · *MiSTR paper table regeneration.*

- 🟢 [EO-JEPA](https://github.com/mbzuai-oryx/EO-JEPA) -> code for paper: EO-JEPA: Learning Long-Horizon Dynamics of Earth Observation. Uses ERA5-Land weather to condition forecasts of Sentinel-2 imagery. · *EO-JEPA EarthNet2021 IID forecast scoring.*

#
## Crop classification

<p align="center">
  <img src="images/crops.jpg" width="600">
  <br>
  <b>(left) false colour image and (right) the crop map.</b>
</p>

Crop classification in remote sensing is the identification and mapping of different crops in images or sequences of images. It aims to provide insight into the distribution and composition of crops in a specific area, with applications that include monitoring crop growth and evaluating crop damage. Both traditional machine learning methods, such as decision trees and support vector machines, and deep learning techniques, such as convolutional neural networks (CNNs), can be used to perform crop classification. The optimal method depends on the size and complexity of the dataset, the desired accuracy, and the available computational resources. However, the success of crop classification relies heavily on the quality and resolution of the input data, as well as the availability of labeled training data. Image source: High resolution satellite imaging sensors for precision agriculture by Chenghai Yang

- [Classification of Crop Fields through Satellite Image Time Series](https://medium.com/dida-machine-learning/classification-of-crop-fields-through-satellite-image-time-serie-dida-machine-learning-9b64ce2b8c10) -> using a 🟡 [pytorch-psetae](https://github.com/VSainteuf/pytorch-psetae) *(Match weights and normalisation from the same implementation revision before comparing older results)* & Sentinel-2 data

- 🟡 [CropDetectionDL](https://github.com/karimmamer/CropDetectionDL) -> using GRU-net, First place solution for Crop Detection from Satellite Imagery competition organized by CV4A workshop at ICLR 2020 · *Recover the held-out fields and crop seasons used for evaluation.*

- 🟡 [Radiant-Earth-Spot-the-Crop-Challenge](https://github.com/DariusTheGeek/Radiant-Earth-Spot-the-Crop-Challenge) -> The main objective of this challenge was to use time-series of Sentinel-2 multi-spectral data to classify crops in the Western Cape of South Africa. The challenge was to build a machine learning model to predict crop type classes for the test dataset · *The ensemble uses internal folds. The official challenge score relies on external test labels.*

- 🔴 [Crop-Classification](https://github.com/bhavesh907/Crop-Classification) -> crop classification using multi temporal satellite images · *The imagery requires acceptance to the Planet research programme.*

- 🟡 [DeepCropMapping](https://github.com/Lab-IDEAS/DeepCropMapping) -> A multi-temporal deep learning approach with improved spatial generalizability for dynamic corn and soybean mapping, uses LSTM · *Rebuild missing arrays from Landsat ARD and cropland layers.*

- 🟡 [CropMappingInterpretation](https://github.com/Lab-IDEAS/CropMappingInterpretation) -> An interpretation pipeline towards understanding multi-temporal deep learning approaches for crop mapping · *Rebuild the omitted Landsat arrays with the same dates and field selections before interpreting predictions.*

- 🟡 [timematch](https://github.com/jnyborg/timematch) -> A method to perform unsupervised cross-region adaptation of crop classifiers trained with satellite image time series. We also introduce an open-access dataset for cross-region adaptation with SITS from four different regions in Europe · *Recover the exact assignment associated with the published pretrained run.*

- 🟡 [elects](https://github.com/MarcCoru/elects) -> End-to-End Learned Early Classification of Time Series for In-Season Crop Type Mapping · *Confirm the specific time cut-offs and partition used for each early decision score.*

- 🟡 [3d-fpn-and-time-domain](https://gitlab.com/ignazio.gallo/sentinel-2-time-series-with-3d-fpn-and-time-domain-cai) -> Sentinel 2 Time Series Analysis with 3D Feature Pyramid Network and Time Domain Class Activation Intervals for Crop Mapping · *Confirm which split and tuning run produced the target result.*

- 🟡 [in-season-and-dynamic-crop-mapping](https://gitlab.com/artelabsuper/in-season-and-dynamic-crop-mapping) -> In-season and dynamic crop mapping using 3D convolution neural networks and sentinel-2 time series, uses the Lombardy crop dataset · *Confirm the published temporal split and model selection.*

- 🟡 [MultiviewCropClassification](https://github.com/fmenat/MultiviewCropClassification) -> A COMPARATIVE ASSESSMENT OF MULTI-VIEW FUSION LEARNING FOR CROP CLASSIFICATION · *Match the single-view and multiview crop runs to the same held-out fields.*

- 🟡 [Detection of manure application on crop fields leveraging satellite data and Machine Learning](https://github.com/Amatofrancesco99/master-thesis) · *Recover the held-out field observations and dates for manure detection.*

- 🟡 [StressNet: A spatial-spectral-temporal deformable attention-based framework for water stress classification in maize](https://github.com/tejasri19/Stressnet) -> Water Stress Classification on Multispectral data of Maize captured by UAV · *Recover the held-out sites and dates for the stress classification result.*

- 🟡 [model_ecaas_agrifieldnet_gold](https://github.com/radiantearth/model_ecaas_agrifieldnet_gold) -> AgriFieldNet Model for Crop Types Detection. First place solution of the of the [Zindi AgriFieldNet India Challenge](https://zindi.africa/competitions/agrifieldnet-india-challenge) for Crop Types Detection from Satellite Imagery. · *Match the AgriFieldNet inputs to the scored field partition.*

- 🟢 [H2Crop](https://github.com/flyakon/H2Crop) -> Fine-grained Hierarchical Crop Type Classification from Integrated Hyperspectral EnMAP Data and Multispectral Sentinel-2 Time Series: A Large-scale Dataset and Dual-stream Transformer Method · *H2Crop single-scene S2 and hyperspectral classification.*

- 🟡 [Mask-PSTIN](https://github.com/BruceKai/Mask-PSTIN) -> Improving crop type mapping by integrating LSTM with temporal random masking and pixel-set spatial information · *Confirm the crop label source and held-out dates used for validation accuracy.*

- 🟡 [Self-Attention for Raw Optical Satellite Time Series Classification](https://github.com/MarcCoru/crop-type-mapping) *(Identify the selected trial, validation criterion and held-out region)* and 🟡 [Explaining Attention with Domain Knowledge](https://github.com/IvicaObadic/crop-type-classification-explainability) *(Confirm the BavarianCrops regions assigned to each evaluation fold)*

- 🟢 [T3S](https://github.com/moturkoglu/T3S) -> Think in Thermal Time for Generalizable Crop Mapping from Satellite Image Time Series. A model-agnostic, phenology-aware method that uses cumulative growing degree days (cGDD) to improve crop mapping across years and regions. · *T³S SwissCrop U-TAE.*

- 🟢 [SwissCrop25](https://github.com/thomaslauber/SwissCrop25) -> code and dataset for paper: SwissCrop25: A National Multi-Year Benchmark for Operational Crop Mapping · *SwissCrop25 U-TAE leave-one-year-out evaluation.*

- 🟢 [CropNet](https://github.com/x-ytong/CropNet) -> cross-region crop-type classification experiments comparing harmonic and temporal-median features, geospatial foundation-model embeddings, and augmentation-based invariant learning. Paper: Invariant Features for Global Crop Type Classification · *CropNet France transfer.*

- 🟢 [Benchmarking GeoFMs for Agriculture Applications](https://github.com/Sanmay-Das/Benchmarking-GeoFMs-for-Agriculture-Applications) -> reproducible crop segmentation and change-detection evaluation of SatMAE, SpectralGPT, and Prithvi across agricultural regions in Iowa, Minnesota, North Carolina, and California. Paper: Benchmarking Geospatial Foundation Models for Agriculture Applications · *SatMAE North Carolina segmentation.*

- 🟡 [CatCrops](https://github.com/UEA-Irta/CatCrops) -> crop-type classification library combining Sentinel-2 time series with crop-history and irrigation-system metadata using a Transformer model. Paper: Early Crop Type Classification and Mapping Combining Remote Sensing and Ancillary Data · *Specify the year and zone combination and selected checkpoint for the classification result.*

- 🟡 [STCLN](https://github.com/XiaoleiQinn/STCLN) -> spatiotemporal masked pretraining and collaborative learning for label-scarce, early-season, and cross-year crop mapping from satellite image time series. Paper: Spatiotemporal masked pre-training for advancing crop mapping on satellite image time series with limited labels · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [FineCrop](https://github.com/LL0912/FineCrop) -> class-aware feature decoupling and parcel-aware class rebalancing for fine-grained crop classification from Sentinel-2 time series. Paper: FineCrop: Mapping fine-grained crops using class-aware feature decoupling and parcel-aware class rebalancing with Sentinel-2 time series · *Recover the held-out fields and crop seasons used for evaluation.*

- [VITO agricultural monitoring tutorials](https://github.com/VITO-agri/vito-agri-tutorials) -> hands-on notebooks for parcel phenology and crop-type classification, Sentinel-2 retrieval, drought monitoring, and satellite time-series analysis

#
## Crop yield & vegetation forecasting

<p align="center">
  <img src="images/yield.png" width="600">
  <br>
  <b>Wheat yield data. Blue vertical lines denote observation dates.</b>
</p>

Crop yield is a crucial metric in agriculture, as it determines the productivity and profitability of a farm. It is defined as the amount of crops produced per unit area of land and is influenced by a range of factors including soil fertility, weather conditions, the type of crop grown, and pest and disease control. By utilizing time series of satellite images, it is possible to perform accurate crop type classification and take advantage of the seasonal variations specific to certain crops. This information can be used to optimize crop management practices and ultimately improve crop yield. However, to achieve accurate results, it is essential to consider the quality and resolution of the input data, as well as the availability of labeled training data. Appropriate pre-processing and feature extraction techniques must also be employed. [Image source](https://www.mdpi.com/2072-4292/14/17/4193).

- [ARC (Archetypes for Crops)](https://github.com/MarcYin/ARC) -> Estimates crop biophysical traits by fitting Sentinel-2 time series to simulated crop growth archetypes.

- 🟡 [Crop yield Prediction with Deep Learning](https://github.com/JiaxuanYou/crop_yield_prediction) *(Confirm the TensorFlow version and dependencies used for training)* -> Deep Gaussian Process for Crop Yield Prediction Based on Remote Sensing Data. 🟡 [PyTorch implementation](https://github.com/gabrieltseng/pycrop-yield-prediction) *(Match the crop-year holdout and temperature inputs to the yield comparison)* and 🟡 [an extension for soybean crop forecasting in Argentina](https://github.com/alvin-in/PyCropYieldPrediction-withTransfer) *(Match the crop-year holdout and temperature inputs to the yield comparison)*

- 🟡 [Deep-Transfer-Learning-Crop-Yield-Prediction](https://github.com/sustainlab-group/Deep-Transfer-Learning-Crop-Yield-Prediction) · *Identify the source and target year splits behind the reported prediction error.*

- 🟡 [SPACY](https://github.com/rlee360/PLaTYPI) -> Satellite Prediction of Aggregate Corn Yield · *Recreate the Earth Engine export and crop-year holdout used for the MAE comparison.*

- 🟡 [CNN-RNN-Yield-Prediction](https://github.com/saeedkhaki92/CNN-RNN-Yield-Prediction) ->A CNN-RNN Framework for Crop Yield Prediction · *The guide describes both a soybean download and an email request. Confirm which inputs reproduce the yield comparison.*

- 🟡 [MMST-ViT](https://github.com/fudong03/MMST-ViT) -> Climate Change-aware Crop Yield Prediction via Multi-Modal Spatial-Temporal Vision Transformer. This paper utilizes the Tiny CropNet dataset of county-level crop yield predictions · *Pin the held-out FIPS codes and forecast years used in the paper.*

- 🟢 [Greenearthnet](https://github.com/vitusbenson/greenearthnet) -> Multi-modal learning for geospatial vegetation forecasting · *GreenEarthNet OOD temporal evaluation.*

- 🟡 [crop-forecasting](https://github.com/association-rosia/crop-forecasting) -> Predicting rice field yields · *Recover the held-out fields and crop seasons used for evaluation.*

- 🟢 [SICKLE](https://github.com/Depanshu-Sani/SICKLE) -> A Multi-Sensor Satellite Imagery Dataset Annotated with Multiple Key Cropping Parameters. Basline solutions: U-TAE, U-Net3D and ConvLSTM · *SICKLE 3D U-Net on Sentinel-1.*

- 🟡 [yieldCNN](https://github.com/waldnerf/yieldCNN) -> Training temporal Convolution Neural Networks (CNNs) on satellite image time series for yield forecasting · *Match the training-only statistics and optimisation fold to the comparison.*

- [Pixel-based yield mapping and prediction from Sentinel-2 using spectral indices and neural networks](https://www.research-collection.ethz.ch/entities/researchdata/9e080be5-b995-4f47-aa82-44c0d22203a7)

- 🟡 [Predicting Crop Yield Lows Through Highs via Binned Deep Imbalanced Regression](https://github.com/plant-ai-biophysics-lab/imbalance_deep_regression_yield_forecasting) · *Recover the label distribution and bins used for the imbalanced regression comparison.*

- [List of CNNs in Agriculture](https://github.com/MohammadElSakka/CNN_in_AGRI)

- 🟡 [DFYP](https://github.com/onef1shy/DFYP) -> dynamic fusion framework combining spectral-channel attention and adaptive operator learning for crop-yield prediction from processed MODIS data and the Sentinel-2 Tiny-CropNet dataset. Paper: DFYP: A Dynamic Fusion Framework with Spectral Channel Attention and Adaptive Operator Learning for Crop Yield Prediction · *Confirm the geographic holdout across the yearly MODIS files.*

- 🟡 [Terra](https://github.com/GedikEngin/terra-corn-yield-forecasting) -> in-season county-level US corn-yield forecasting system that fuses NASS, gridMET, gSSURGO, drought, MODIS NDVI, and HLS data with per-date XGBoost models and calibrated uncertainty estimates · *The state-level layer downloads need to be joined to the original master table and forecast cut-off dates.*

- 🔴 [Mapping Sowing Dates in Smallholder Farming Systems](https://github.com/JainsLab/sowing-date-smallholders) -> reproducible Sentinel-2, MODIS, and HLS time-series workflow using smoothing and start-of-season detection to estimate grain-crop sowing dates in Bihar, India. Paper: Mapping grain crop sowing date in smallholder systems using optical imagery · *The Bihar sample omits restricted field observations needed for the full study.*

- 🟡 [DeepYield](https://github.com/kgavahi/DeepYield) -> A combined convolutional neural network with long short-term memory for crop yield forecasting · *Recover the crop-year assignments behind the training and validation filename lists.*

- 🔴 [CropMOSAIKS Crop Modeling](https://github.com/cropmosaiks/crop-modeling) -> predicting crop yields in Zambia using MOSAIKS · *The district-level observations require individual access from the project team.*

- 🟡 [UniCrop](https://github.com/CoDIS-Lab/UniCrop) -> a configuration-driven, universal data pipeline designed to automate the construction of analysis-ready environmental datasets for crop yield modelling · *Verify the agricultural export vintage and geographic holdout.*

- 🟡 [rs-spatiotemporal-vineyard-yield-forecasting](https://github.com/plant-ai-biophysics-lab/rs-spatiotemporal-vineyard-yield-forecasting) -> Spatiotemporal vineyard yield forecasting using satellite imagery (Sentinel 2) and management practice data · *Specify the scenario and temporal windows used for evaluation.*

- 🟡 [AgriGuard: Multi-Modal Crop Disease Detection System](https://github.com/debanjan06/Agriguard) -> Multi-spectral satellite data analysis system combining Sentinel-2 imagery with deep learning for early crop disease detection in precision agriculture applications. · *Match the baseline evaluation to the same crop sample and time period.*

- [cleanRfield](https://github.com/filipematias23/cleanRfield) -> a compilation of functions to clean and filter observations from yield monitors or other agricultural spatial point data.

- 🟡 [Yield-Loss](https://github.com/mmiranda-l/Yield-Loss) -> Informed Learning for Estimating Drought Stress at Fine-Scale Resolution Enables Accurate Yield Prediction · *Recreate the source-year alignment and field splits before computing errors.*

- 🟡 [VITA](https://github.com/neehan/VITA) -> Variational Pretraining of Transformers for Climate-Robust Crop Yield Forecasting · *Confirm the target year and crop-specific evaluation protocol.*

- 🟡 [Bayesian-posterior-based-EnKF](https://github.com/paperoses/Bayesian-posterior-based-EnKF) -> The improved winter wheat yield estimation by assimilating GLASS LAI into a crop growth model with the proposed Bayesian posterior-based ensemble Kalman filter. · *Match the wheat configuration and partition to the reference observations used for MAE.*

- 🟡 [PBCNN](https://github.com/rssiuiuc/PBCNN) -> A Phenology-guided Bayesian-CNN (PB-CNN) framework for soybean yield estimation and uncertainty analysis. · *Rebuild the CDL and MODIS export with the original regional and growing-season selections.*

- 🟡 [imbalance_deep_regression_yield_forecasting](https://github.com/plant-ai-biophysics-lab/imbalance_deep_regression_yield_forecasting) -> Predicting Crop Yield Lows Through Highs via Binned Deep Imbalanced Regression · *Recover the label distribution and bins used for the imbalanced regression comparison.*

- [YieldSAT](https://yieldsat.github.io/) -> A Multimodal Benchmark Dataset for High-Resolution Crop Yield Prediction.

- 🟢 [Yield Africa](https://github.com/yoadjei/yield-africa) -> Do Foundation Model Embeddings Improve Cross-Country Crop Yield Generalisation? A Leave-One-Country-Out Evaluation in Sub-Saharan Africa · *Yield Africa leave-one-country-out figures.*

- 🟢 [Transfer Learning for Cross-Regional Soybean Yield Prediction](https://github.com/rssiuiuc/soybean-yield-domain-shift) · *Soybean cross-state LSTM.*

- [Sentinel-Yield](https://github.com/sanatladkat/sentinel-yield) -> Unsupervised agricultural anomaly detection using satellite foundation model embeddings.

- 🟡 [Cotton-Yield-Forecast-2025](https://github.com/Feanor1021/Cotton-Yield-Forecast-2025) -> LSTM for Multi-Source Cotton Yield Estimation and Temporal Interpretability Across Agro-Ecological Regions in Türkiye · *The additional temporal interpretation analysis needs reconstruction beyond the model fit.*

- 🟡 [OmniTerra: Global Yield Intelligence](https://github.com/Aghawafaabbass/OmniTerra-Global-M) -> a Multi-Modal Spatio-Temporal Transformer (ST-Transformer) framework for global crop yield intelligence and carbon sequestration modelling · *The guide gives a 20% validation fraction without identifying the held-out observations.*

- 🟡 [HarvestSight](https://github.com/Alex0420W/HarvestSight) -> Geospatial-AI corn yield forecasting for the U.S. Corn Belt. Fine-tuning NASA/IBM Prithvi-EO-2.0-600M with LoRA, fused with weather/soil/drought features and calibrated uncertainty cones. · *Match the input vintages and label build to the holdout year.*

- 🟢 [PhenoYieldNet](https://github.com/roroyo/PhenoYieldNet) -> Learning Crop-Aware Phenological Responses for Multi-Crop Yield Prediction. · *PhenoYieldNet per-crop regression.*

- 🟡 [CropFusionNet](https://github.com/geonextgis/CropFusionNet) -> an interpretable deep learning framework for probabilistic crop yield forecasting in Germany that fuses satellite, climate, soil, and topographic data · *Match the split-file version and regions to the wheat comparison.*

- 🟡 [CropBench](https://github.com/vishalned/CropBench/tree/main) -> A set of heterogeneous agriculture tasks to evaluate models. · *Identify the benchmark task, crop labels and split for the selected training run.*

- 🟡 [GEOMaize](https://github.com/EOAfrica/GEOMaize) -> few-shot maize yield prediction and Low/High yield mapping in Ghana using Earth observation data and the Presto foundation model · *Identify the held-out maize observations and forecast period.*

- [ANIN drought indices](https://github.com/VitoTAP/ANIN-drought-indices) -> openEO implementations of soil-moisture anomaly, SPI, SPEI, VCI, FAPAR anomaly, and combined drought indicators for agricultural monitoring

#
## Wealth and economic activity

<p align="center">
  <img src="images/economic.png" width="450">
  <br>
  <b>COVID-19 impacts on human and economic activities.</b>
</p>

The traditional approach of collecting economic data through ground surveys is a time-consuming and resource-intensive process. However, advancements in satellite technology and machine learning offer an alternative solution. By utilizing satellite imagery and applying machine learning algorithms, it is possible to obtain accurate and current information on economic activity with greater efficiency. This shift towards satellite imagery-based forecasting not only provides cost savings but also offers a wider and more comprehensive perspective of economic activity. As a result, it is poised to become a valuable asset for both policymakers and businesses. [Image source](https://arxiv.org/abs/2004.07438).

- [Using publicly available satellite imagery and deep learning to understand economic well-being in Africa, Nature Comms 22 May 2020](https://www.nature.com/articles/s41467-020-16185-w) -> Used CNN on Ladsat imagery (night & day) to predict asset wealth of African villages

- 🟡 [satellite_led_liverpool](https://github.com/darribas/satellite_led_liverpool) ->  Remote Sensing-Based Measurement of Living Environment Deprivation - Improving Classical Approaches with Machine Learning · *Confirm the observation dates and reference measurements for the evaluation.*

- 🟡 [Predicting_Energy_Consumption_With_Convolutional_Neural_Networks](https://github.com/healdz/Predicting_Energy_Consumption_With_Convolutional_Neural_Networks) · *Recover the energy-label join and held-out geographic units for the CNN comparison.*

- [SustainBench](https://github.com/sustainlab-group/sustainbench/) -> Benchmarks for Monitoring the Sustainable Development Goals with Machine Learning

- 🔴 [Measuring the Impacts of Poverty Alleviation Programs with Satellite Imagery and Deep Learning](https://github.com/luna983/beyond-nightlight) · *Sensitive trial geolocations require IRB approval.*

- [deeppop](https://deeppop.github.io/) -> Deep Learning Approach for Population Estimation from Satellite Imagery, also [on Github](https://github.com/deeppop)

- 🟡 [Estimating telecoms demand in areas of poor data availability](https://github.com/edwardoughton/taddle) · *Match the LSMS survey records and spatial holdout to the reported ridge regression score.*

- 🟡 [satimage](https://github.com/mani-shailesh/satimage) -> Code and models for the manuscript "Predicting Poverty and Developmental Statistics from Satellite Images using Multi-task Deep Learning". Predict the main material of a roof, source of lighting and source of drinking water for properties, from satellite imagery · *Identify the geographic split and checkpoint corresponding to the three validation curves.*

- 🔴 [africa_poverty](https://github.com/sustainlab-group/africa_poverty) -> Using publicly available satellite imagery and deep learning to understand economic well-being in Africa · *The authors provide summary statistics for plotting but cannot release the underlying microdata.*

- 🟡 [Predicting-Poverty](https://github.com/jmathur25/predicting-poverty-replication) -> Combining satellite imagery and machine learning to predict poverty, in PyTorch · *The shared feature model and ridge folds support the replication variant only.*

- 🟡 [income-prediction](https://github.com/tnarayanan/income-prediction) -> Predicting average yearly income based on satellite imagery using CNNs, uses pytorch · *The training guide excludes the imagery and income files without identifying a complete matching release.*

- 🟡 [urban_score](https://github.com/Sungwon-Han/urban_score) -> Learning to score economic development from satellite imagery · *Reconstruct the source observations used to calculate the urban score.*

- 🟡 [READ](https://github.com/Sungwon-Han/READ) -> Lightweight and robust representation of economic scales from satellite imagery · *Confirm the sample retained after pruning and PCA fitting.*

 - 🟡 [Slum-classification](https://github.com/Jesse-DE/Slum-classification) -> Binary classification on a very high-resolution satellite image in case of mapping informal settlements using unet · *Recover the original spatial sample IDs for the test comparison.*

 - 🟡 [Predicting_Poverty](https://github.com/cyuancheng/Predicting_Poverty) -> uses daytime & luminosity of nighttime satellite images · *Verify access to the original DHS observations and the cluster holdout used for transfer.*

- 🟡 [Cancer-Prevalence-Satellite-Images](https://github.com/theJamesChen/Cancer-Prevalence-Satellite-Images) -> Predict Health Outcomes from Features of Satellite Images · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [Mapping Poverty in Bangladesh with Satellite Images and Deep Learning](https://github.com/huydang90/Mapping-Poverty-With-Satellite-Images) -> combines health data with OpenStreetMaps Data & night and daytime satellite imagery · *Confirm access to the Bangladesh DHS wealth observations and original geographic split.*

 - 🟡 [Population Estimation from Satellite Imagery](https://github.com/ManuelSerranoR/Population-Estimation-from-Satellite-Imagery-using-Deep-Learning) · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [Deep_Learning_Satellite_Imd](https://github.com/surendran-berkeley/Deep_Learning_Satellite_Imd) -> Using Deep Learning on Satellite Imagery to predict population and economic indicators · *Match the downloaded tiles and VGG features to the survey labels and geographic holdout.*

- 🟡 [GRAM](https://github.com/DS4H-GIS/GRAM) -> a test-time adaptation framework for robust slum segmentation · *Identify the region partition and upstream checkpoint used for the reported metric.*

- 🔴 [poverty-cnn](https://github.com/OnurHaniffa/poverty-cnn) -> predicting village-level asset wealth across 23 African countries from publicly-available Landsat satellite imagery · *Country-specific survey access must be requested.*

#
## Disaster response

<p align="center">
  <img src="images/disaster.png" width="750">
  <br>
  <b>Detecting buildings destroyed in a disaster.</b>
</p>

Remote sensing images are used in disaster response to identify and assess damage to an area. This imagery can be used to detect buildings that are damaged or destroyed, identify roads and road networks that are blocked, determine the size and shape of a disaster area, and identify areas that are at risk of flooding. Remote sensing images can also be used to detect and monitor the spread of forest fires and monitor vegetation health. Also checkout the sections on change detection and water/fire/building segmentation. [Image source](https://developer.nvidia.com/blog/ai-helps-detect-disaster-damage-from-satellite-imagery/).

- 🟢 [AlphaEarth Disaster Pipeline](https://github.com/whotank/alphaearth-disaster-pipeline) -> compares year-to-year AlphaEarth embedding changes with mapped disaster references on an H3 grid, including a held-out evaluation on ten wildfires. · *AlphaEarth held-out event statistics from frozen inputs.*

- 🟡 [DisaVu](https://github.com/SrzStephen/DisaVu) -> combines building & damage detection and provides an app for viewing predictions · *Match the reference annotations and evaluation split to the chosen model.*

- [Soteria](https://github.com/Soteria-ai/Soteria) -> uses machine learning with satellite imagery to map natural disaster impacts for faster emergency response

- [DisasterHack](https://github.com/MarjorieRWillner/DisasterHack) -> Wildfire Mitigation: Computer Vision Identification of Hazard Fuels Using Landsat

- 🟡 [forestcasting](https://github.com/ivanzvonkov/forestcasting) -> Forest fire prediction powered by analytics · *Verify which fire events and dates were held out for scoring.*

- [Machine Learning-based Damage Assessment for Disaster Relief on Google AI blog](https://ai.googleblog.com/2020/06/machine-learning-based-damage.html) -> uses object detection to locate buildings, then a classifier to determine if a building is damaged. Challenge of generalising due to small dataset

- 🟡 [hurricane_damage](https://github.com/allankapoor/hurricane_damage) -> Post-hurricane structure damage assessment based on aerial imagery with CNN · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [rescue](https://github.com/dbdmg/rescue) -> code of the paper: Attention to fires: multi-channel deep-learning models for wildfire severity prediction · *Reconstruct the request-only archive from the listed locations and dates.*

- 🟡 [Disaster-Classification](https://github.com/bostankhan6/Disaster-Classification) -> A disaster classification model to predict the type of disaster given an input image · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [Coarse-to-fine weakly supervised learning method for green plastic cover segmentation](https://github.com/lauraset/Coarse-to-fine-weakly-supervised-GPC-segmentation) · *Match coverage and acquisition times to the original cues.*

- 🟡 [Detection of destruction in satellite imagery](https://github.com/usmanali414/Destruction-Detection-in-Satellite-Imagery) · *Reconcile the two dataset links with the destruction annotations and evaluation split.*

- 🔴 [BDD-Net](https://github.com/jinyuan30/Recognize-damaged-buildings) -> A General Protocol for Mapping Buildings Damaged by a Wide Range of Disasters Based on Satellite Imagery · *BDD.py defines the network but omits the training and evaluation pipeline.*

- 🟡 [building-segmentation-disaster-resilience](https://github.com/kbrodt/building-segmentation-disaster-resilience) -> 2nd place solution in the Open Cities AI Challenge: Segmenting Buildings for Disaster Resilience · *The final ranking requires the challenge scorer and exact ensemble submission.*

- 🟡 [Flooding Damage Detection from Post-Hurricane Satellite Imagery Based on Convolutional Neural Networks](https://github.com/weining20000/Flooding-Damage-Detection-from-Post-Hurricane-Satellite-Imagery-Based-on-CNN) · *Confirm the flood damage label conversion and test partition.*

- [IBM-Disaster-Response-Hack](https://github.com/NicoDeshler/IBM-Disaster-Response-Hack) -> identifying optimal terrestrial routes through calamity-stricken areas. Satellite image data informs road condition assessment and obstruction detection

- [Automatic Damage Annotation on Post-Hurricane Satellite Imagery](https://dds-lab.github.io/disaster-damage-detection/) -> detect damaged buildings using tensorflow object detection API. With repos 🟡 [here](https://github.com/DDS-Lab/disaster-image-processing) *(Match the geographic split used by the Harvey pipeline to the downstream detection score.)* and 🟡 [here](https://github.com/annieyan/PreprocessSatelliteImagery-ObjectDetection) *(The splitter specifies 80/20 proportions. Match the held-out buildings to the SSD and Faster R-CNN comparison.)*

- 🟡 [Hurricane-Damage-Detection](https://github.com/Ryan-Awad/Hurricane-Damage-Detection) -> Waterloo's Hack the North 2020++ submission. A convolutional neural network model used to detect hurricane damage in RGB satellite images · *Check how correlated image patches were separated between training and testing.*

- 🟢 [wildfire_forecasting](https://github.com/Orion-AI-Lab/wildfire_forecasting) -> Deep Learning Methods for Daily Wildfire Danger Forecasting. Uses ConvLSTM · *Greece daily wildfire LSTM.*

- [Satellite Image Analysis with fast.ai for Disaster Recovery](https://appsilon.com/satellite-image-analysis-with-fast-ai-for-disaster-recovery/)

- [shackleton](https://github.com/avanetten/shackleton) -> leverages remote sensing imagery and machine learning techniques to provide insights into various transportation and evacuation scenarios in an interactive dashboard that conducts real-time computation

- [AI Helps Detect Disaster Damage From Satellite Imagery](https://developer.nvidia.com/blog/ai-helps-detect-disaster-damage-from-satellite-imagery/) -> NVIDIA blog post

- 🟡 [MS4D-Net-Building-Damage-Assessment](https://github.com/YJ-He/MS4D-Net-Building-Damage-Assessment) -> MS4D-Net: Multitask-Based Semi-Supervised Semantic Segmentation Framework with Perturbed Dual Mean Teachers for Building Damage Assessment from High-Resolution Remote Sensing Imagery · *Identify the building damage test split used after training.*

- 🟡 [DAHiTra](https://github.com/nka77/DAHiTra) -> Large-scale Building Damage Assessment using a Novel Hierarchical Transformer Architecture on Satellite Images. Uses xView2 xBD dataset · *Confirm the exact xBD lists used for the combined localisation and damage metric.*

- 🟡 [skai](https://github.com/google-research/skai) -> a machine learning based tool from Goolge for performing automatic building damage assessments on aerial imagery of disaster sites. · *Confirm the event holdout and label source for the damage comparison.*

- [building-damage-assessment](https://github.com/microsoft/building-damage-assessment) -> A toolkit that enables building damage assessments from remotely sensed imagery

- 🟢 [building-damage-assessment-cnn-siamese](https://github.com/microsoft/building-damage-assessment-cnn-siamese) -> from the Microsoft Ai for Good lab · *xBD building damage assessment.*

- 🟡 [Building-Guided Pseudo-Label Learning](https://github.com/Henryjiepanli/Building-Guided-Pseudo-Label-Learning-for-Cross-Modal-Building-Damage-Mapping) -> two-stage building extraction and optical–SAR change-detection pipeline for all-weather building-damage mapping. Paper: Building-Guided Pseudo-Label Learning for Cross-Modal Building Damage Mapping · *Distinguish the pseudo-label sample from independent building evaluation masks.*

#
## Super-resolution

<p align="center">
  <img src="images/super-res.jpg" width="500">
  <br>
  <b>Super resolution using multiple low resolution images as input.</b>
</p>

Super-resolution is a technique aimed at improving the resolution of an imaging system. This process can be applied prior to other image processing steps to increase the visibility of small objects or boundaries. Despite its potential benefits, the use of super-resolution is controversial due to the possibility of introducing artifacts that could be mistaken for real features. Super-resolution techniques are broadly categorized into two groups: single image super-resolution (SISR) and multi-image super-resolution (MISR). SISR focuses on enhancing the resolution of a single image, while MISR utilizes multiple images of the same scene to create a high-resolution output. Each approach has its own advantages and limitations, and the choice of method depends on the specific application and desired outcome. [Image source](https://github.com/worldstrat/worldstrat).

- [Awesome Geospatial Super-Resolution](https://github.com/khlaifiabilel/awesome-geospatial-super-resolution) -> A curated list of algorithms, datasets, models, code, papers, and resources for super-resolution of geospatial and remote sensing data

### Multi image super-resolution (MISR)
Note that nearly all the MISR publications resulted from the PROBA-V Super Resolution competition

- 🟡 [deepsum](https://github.com/diegovalsesia/deepsum) -> Deep neural network for Super-resolution of Unregistered Multitemporal images (ESA PROBA-V challenge) · *Identify the PROBA-V scenes with reference images for local scoring.*

- 🟡 [3DWDSRNet](https://github.com/frandorr/3DWDSRNet) -> Satellite Image Multi-Frame Super Resolution (MISR) Using 3D Wide-Activation Neural Networks · *Check which PROBA-V scenes have local references for scoring.*

- 🟡 [RAMS](https://github.com/EscVM/RAMS) -> Multi-Image Super Resolution of Remotely Sensed Images Using Residual Attention Deep Neural Networks · *Check which PROBA-V scenes have local references for scoring.*

- 🟡 [TR-MISR](https://github.com/Suanmd/TR-MISR) ->  Transformer-based MISR framework for the the PROBA-V super-resolution challenge. With [paper](https://ieeexplore.ieee.org/abstract/document/9684717) · *Separate local PSNR from the leaderboard-trained model and its external score.*

- 🟡 [HighRes-net](https://github.com/ElementAI/HighRes-net) -> Pytorch implementation of HighRes-net, a neural network for multi-frame super-resolution, trained and tested on the European Space Agency’s Kelvin competition · *The original competition score depends on the held-out challenge data.*

- [ProbaVref](https://github.com/centreborelli/ProbaVref) -> Repurposing the Proba-V challenge for reference-aware super resolution

- 🟡 [MSTT-STVSR](https://github.com/XY-boy/MSTT-STVSR) -> Space-time Super-resolution for Satellite Video: A Joint Framework Based on Multi-Scale Spatial-Temporal Transformer, JAG, 2022 · *Confirm the temporal sampling and evaluation frame list behind the averaged result.*

- [Self-Supervised Super-Resolution for Multi-Exposure Push-Frame Satellites](https://centreborelli.github.io/HDR-DSP-SR/)

- 🟡 [DDRN](https://github.com/kuijiang94/DDRN) -> Deep Distillation Recursive Network for Video Satellite Imagery Super-Resolution · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [worldstrat](https://github.com/worldstrat/worldstrat) -> SISR and MISR implementations of SRCNN · *Match the core imagery variant and model settings to the particular benchmark score.*

- 🟡 [MISR-GRU](https://github.com/rarefin/MISR-GRU) -> Pytorch implementation of MISR-GRU, a deep neural network for multi image super-resolution (MISR), for ProbaV Super Resolution Competition · *The Kelvin competition score depends on hidden targets.*

- 🟢 [MSDTGP](https://github.com/XY-boy/MSDTGP) -> Satellite Video Super-Resolution via Multiscale Deformable Convolution Alignment and Temporal Grouping Projection · *MSDTGP Jilin-189 reconstruction.*

- 🟡 [proba-v-super-resolution-challenge](https://github.com/cedricoeldorf/proba-v-super-resolution-challenge) -> Solution to ESA's satellite imagery super resolution challenge · *Check which PROBA-V scenes have local references for scoring.*

- 🟡 [PROBA-V-Super-Resolution](https://github.com/spicy-mama/PROBA-V-Super-Resolution) -> solution using a custom deep learning architecture · *The official hidden-target result cannot be scored from that archive alone.*

- 🟢 [satlas-super-resolution](https://github.com/allenai/satlas-super-resolution) -> Satlas Super Resolution: model is an adaptation of ESRGAN, with changes that allow the input to be a time series of Sentinel-2 images. · *ESRGAN urban S2–NAIP super-resolution.*

- 🟡 [MISR Remote Sensing SRGAN](https://github.com/simon-donike/Remote-Sensing-SRGAN) -> PyTorch SRGAN for RGB Remote Sensing imagery, performing both SISR and MISR. MISR implementation inspired by RecursiveNet (HighResNet). Includes pretrained Checkpoints. · *Confirm the held-out low-resolution and reference image pairs for reconstruction scoring.*

- 🟡 [MISR-S2](https://github.com/aimiokab/MISR-S2) -> Cross-sensor super-resolution of irregularly sampled Sentinel-2 time series · *A compatible runtime for those scripts still needs establishing.*

### Single image super-resolution (SISR)

- 🟢 [Swin2-MoSE](https://github.com/IMPLabUniPr/swin2-mose) -> Swin2-MoSE: A New Single Image Super-Resolution Model for Remote Sensing · *Swin2-MoSE SEN2VENµS.*

- [sentinel2_superresolution](https://github.com/Evoland-Land-Monitoring-Evolution/sentinel2_superresolution) -> Super-resolution of 10 Sentinel-2 bands to 5-meter resolution, starting from L1C or L2A (Theia format) products. Trained on Sen2Venµs

- 🟡 [Super Resolution for Satellite Imagery - srcnn repo](https://github.com/WarrenGreen/srcnn) · *Identify the original training imagery and test partition used by preprocessing.*

- 🟡 [TensorFlow implementation of "Accurate Image Super-Resolution Using Very Deep Convolutional Networks" adapted for working with geospatial data](https://github.com/CosmiQ/VDSR4Geo) · *The validation subset is user-selected.*

- [Random Forest Super-Resolution (RFSR repo)](https://github.com/jshermeyer/RFSR) including [sample data](https://github.com/jshermeyer/RFSR/tree/master/SampleImagery)

- 🟡 [super-resolution-using-gan](https://github.com/saraivaufc/super-resolution-using-gan) -> Super-Resolution of Sentinel-2 Using Generative Adversarial Networks · *Match the notebook’s Google Drive train.h5 file to a public set of training pairs.*

- 🟡 [SSPSR-Pytorch](https://github.com/junjun-jiang/SSPSR) -> A spatial-spectral prior deep network for single hyperspectral image super-resolution · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [CinCGAN](https://github.com/Junshk/CinCGAN-pytorch) -> Unsupervised Image Super-Resolution using Cycle-in-Cycle Generative Adversarial Networks · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [Satellite-image-SRGAN using PyTorch](https://github.com/xjohnxjohn/Satellite-image-SRGAN) · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [hs-sr-tvtv](https://github.com/marijavella/hs-sr-tvtv) -> Enhanced Hyperspectral Image Super-Resolution via RGB Fusion and TV-TV Minimization · *Match the reference scenes to the RMSE and ERGAS evaluation routine.*

- [sr4rs](https://github.com/remicres/sr4rs) -> Super resolution for remote sensing, with pre-trained model for Sentinel-2, SRGAN-inspired

- 🟡 [RFSR_TGRS](https://github.com/wxywhu/RFSR_TGRS) -> Hyperspectral Image Super-Resolution via Recurrent Feedback Embedding and Spatial-Spectral Consistency Regularization · *Confirm the PyTorch version and dependencies used for training.*

- [SEN2VENµS](https://zenodo.org/record/6514159#.YoRxM5PMK3I) -> a dataset for the training of Sentinel-2 super-resolution algorithms. With [paper](https://www.mdpi.com/2306-5729/7/7/96)

- 🟢 [TransENet](https://github.com/Shaosifan/TransENet) -> Transformer-based Multi-Stage Enhancement for Remote Sensing Image Super-Resolution · *TransENet AID reconstruction.*

 - 🟡 [SG-FBGAN](https://github.com/hanlinwu/SG-FBGAN) -> Remote Sensing Image Super-Resolution via Saliency-Guided Feedback GANs · *Confirm the held-out low-resolution and reference image pairs for reconstruction scoring.*

- 🟡 [finetune_ESRGAN](https://github.com/johnjaniczek/finetune_ESRGAN) -> finetune the ESRGAN super resolution generator for remote sensing images and video · *Reconstruct the intended input collection and runtime for the supplied RRDB initialisation.*

- 🟡 [MIP](https://github.com/jiaming-wang/MIP) -> Unsupervised Remote Sensing Super-Resolution via Migration Image Prior · *Confirm the held-out low-resolution and reference image pairs for reconstruction scoring.*

- 🟡 [Optical-RemoteSensing-Image-Resolution](https://github.com/wenjiaXu/Optical-RemoteSensing-Image-Resolution) -> Deep Memory Connected Neural Network for Optical Remote Sensing Image Restoration. Two applications: Gaussian image denoising and single image super-resolution · *Confirm the held-out low-resolution and reference image pairs for reconstruction scoring.*

- 🟢 [HSENet](https://github.com/Shaosifan/HSENet) -> Hybrid-Scale Self-Similarity Exploitation for Remote Sensing Image Super-Resolution · *HSENet UC Merced PSNR and SSIM.*

- 🟡 [SR_RemoteSensing](https://github.com/Jing25/SR_RemoteSensing) -> Super-Resolution deep learning models for remote sensing data based on [BasicSR](https://github.com/XPixelGroup/BasicSR) · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [RSI-Net](https://github.com/EricBrock/RSI-Net) -> A Deep Multi-task Convolutional Neural Network for Remote Sensing Image Super-resolution and Colorization · *Match the NWPU-45 degradation settings and evaluation partition to the SSIM comparison.*

- 🟡 [EDSR-Super-Resolution](https://github.com/RakeshRaj97/EDSR-Super-Resolution) -> EDSR model using PyTorch applied to satellite imagery · *Match the EDSR scale and degradation settings to the scored image pairs.*

- 🟡 [CycleCNN](https://github.com/haopzhang/CycleCNN) -> Nonpairwise-Trained Cycle Convolutional Neural Network for Single Remote Sensing Image Super-Resolution · *The archive includes test data and model settings. Identify the unpaired training collections used for the published run.*

- 🟡 [SISR with with Real-World Degradation Modeling](https://github.com/zhangjizhou-bit/Single-image-Super-Resolution-of-Remote-Sensing-Images-with-Real-World-Degradation-Modeling) -> Single-Image Super Resolution of Remote Sensing Images with Real-World Degradation Modeling · *Match the DIV2KRK degradation parameters to the reference image set.*

- 🟡 [pixel-smasher](https://github.com/ekcomputer/pixel-smasher) -> Super-Resolution Surface Water Mapping on the Canadian Shield Using Planet CubeSat Images and a Generative Adversarial Network · *Rebuild the scene manifest and identify the scoring procedure for the target output.*

- 🟡 [satellite-image-super-resolution](https://github.com/farahmand-m/satellite-image-super-resolution) -> A Comparative Study on CNN-Based Single-Image Super-Resolution Techniques for Satellite Images · *The results page links upstream models. Reconstruct the common training and evaluation protocol used across them.*

- 🟡 [SatelliteSR](https://github.com/kmalhan/SatelliteSR) -> comparison of a number of techniques on the DOTA dataset · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [Super resolution using GAN / 4x Improvement](https://github.com/purijs/satellite-superresolution) -> applied to Sentinel 2 · *Confirm the training corpus, degradation kernel and holdout for the benchmark PSNR.*

- 🔴 [rs-esrgan](https://github.com/luissalgueiro/rs-esrgan) -> RS-ESRGAN: Super-Resolution of Sentinel-2 Imagery Using Generative Adversarial Networks · *The authors cannot share the paired training images under the acquisition terms.*

- 🟡 [TS-RSGAN](https://github.com/yicrane/TS-RSGAN) -> Super-Resolution of Remote Sensing Images for ×4 Resolution without Reference Images. Applied to Sentinel-2 · *Confirm the held-out low-resolution and reference image pairs for reconstruction scoring.*

- 🟡 [CDCR](https://github.com/Suanmd/CDCR) -> Combining Discrete and Continuous Representation: Scale-Arbitrary Super-Resolution for Satellite Images · *Confirm the paired image lists and held-out change masks used for the reported comparison.*

- 🟢 [FunSR](https://github.com/KyanChen/FunSR) -> cContinuous Remote Sensing Image Super-Resolution based on Context Interaction in Implicit Function Space · *FunSR AID reconstruction.*

- 🟢 [HAUNet_RSISR](https://github.com/likakakaka/HAUNet_RSISR) -> Hybrid Attention-Based U-Shaped Network for Remote Sensing Image Super-Resolution · *HAUNet UC Merced reconstruction.*

- 🟡 [L1BSR](https://github.com/centreborelli/L1BSR) -> Exploiting Detector Overlap for Self-Supervised SISR of Sentinel-2 L1B Imagery · *Confirm which overlapping detector acquisitions form the held-out 5 m comparison.*

- 🟡 [Deep-Harmonization](https://github.com/venkatesh-thiru/Deep-Harmonization) -> Deep Learning-based Harmonization and Super-Resolution of Landsat-8 and Sentinel-2 images · *Recreating the exact processed HDF5 inputs requires matching acquisition versions and cloud handling.*

- 🟡 [SGDM](https://github.com/wwangcece/SGDM) -> Semantic Guided Large Scale Factor Remote Sensing Image Super-resolution with Generative Diffusion Prior · *Recover the source imagery vintage and vector maps from the released sampling locations.*

- [SEN2SR](https://github.com/ESAOpenSR/SEN2SR) -> A Python package to super-resolve Sentinel-2 satellite imagery up to 2.5 meters.

- 🟡 [Latent-Diffusion Super-Resolution: Sentinel-2](https://github.com/ESAOpenSR/opensr-model) -> Latent diffusion model to SR RGB-NIR of Sentinel-2 by a factor of 4. Features Interactive Colab demo, run the model on your own coordinates immediately. Can be used together with [SEN2SR](https://github.com/ESAOpenSR/SEN2SR) to SR all 10 & 20m bands of S2 to 2.5m. · *Confirm that the evaluation scenes were excluded from training before interpreting the preview scores.*
  
- 🟡 [sisr4rs](https://github.com/Evoland-Land-Monitoring-Evolution/sisr4rs) -> Single Image Super-Resolution for HR remote-sensing sensors · *Confirm the held-out low-resolution and reference image pairs for reconstruction scoring.*

- 🟡 [DS-HAT: Dual-Stream Hierarchical Attention Transformer for DEM Super-Resolution](https://github.com/sayantanonfire/DSHAT-Code-of-Computer-Vision-for-DEM-Super-resolution) · *Identify the source ALOS and reference DEM files used before the seeded 70/30 patch split.*

- 🟡 [Remote-Sensing-SRGAN](https://github.com/ESAOpenSR/SRGAN) -> GAN framework for super-resolution of Sentinel-2 and other remote-sensing imagery. It supports arbitrary band counts, configurable generator/discriminator designs, scalable depth/width, and a modular loss system designed for stable GAN training on EO data. · *Establish the complete spatial training partition behind the full reference result.*

- [OpenSR Test](https://github.com/ESAOpenSR/opensr-test) -> A comprehensive benchmark for real-world Sentinel-2 imagery super-resolution

- 🟡 [Sentinel-5P Super-Resolution](https://github.com/hyamomar/Sentinel-5P-Super-Resolution/tree/main) -> Supervised and Self-Supervised Deep Learning for Hyperspectral Image Super-Resolution. · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [SFG-SwinSR](https://github.com/aminurhossain/SFG-SwinSR) -> Spatial-Frequency Gated Swin Transformer for Remote Sensing Single-Image Super-Resolution · *Confirm which scenes and degradation settings produced the reported reconstruction scores.*

- 🟡 [SYNAPSE-SR](https://github.com/SharadhNaidu/synapse-sr) -> physics-consistent single-image super-resolution of Sentinel-2 imagery from 10 m to 2 m, with per-pixel trust maps and calibrated uncertainty · *Match the fetched imagery dates and reference tiles to the OpenSR-Test evaluation.*

- 🔴 [SR-Agriculture](https://github.com/arifmasrur/SR-Agriculture) -> super-resolution of Sentinel-2 imagery from 10 m to 1 m for precision agriculture, evaluated against UAS-harmonized ground truth mosaics · *Sharing restrictions exclude the original georeferenced Sentinel-2 and UAS mosaics.*

- 🟡 [CrossVAR](https://github.com/SHANOAL/RSSR) -> reconstructs 1 m RGB imagery from a single 10 m Sentinel-2 composite using visual autoregressive modelling. Code for paper: From Sentinel-2 to 1-m Imagery: Real-World ×10 Cross-Sensor Super-Resolution via Visual Autoregressive Modeling · *Confirm the VAE and reconstruction checkpoints used together for testing.*

### Super-resolution - Miscellaneous

- 🟡 [RoughNet](https://github.com/tessacannon48/RoughNet) -> Conditional diffusion generates 1 m Arctic sea-ice roughness residuals from six 10 m Sentinel-2 observations, using airborne LiDAR targets. · *Rebuild the omitted paired LiDAR and Sentinel inputs with the original ordering.*

- [The value of super resolution — real world use case](https://medium.com/sentinel-hub/the-value-of-super-resolution-real-world-use-case-2ba811f4cd7f) -> Medium article on parcel boundary detection with super-resolved satellite imagery

- [Super-Resolution on Satellite Imagery using Deep Learning](https://medium.com/the-downlinq/super-resolution-on-satellite-imagery-using-deep-learning-part-1-ec5c5cd3cd2) -> Nov 2016 blog post by CosmiQ Works with a nice introduction to the topic. Proposes and demonstrates a new architecture with perturbation layers with practical guidance on the methodology and [code](https://github.com/CosmiQ/super-resolution). [Three part series](https://medium.com/the-downlinq/super-resolution-on-satellite-imagery-using-deep-learning-part-3-2e2f61eee1d3)

- [Introduction to spatial resolution](https://medium.com/sentinel-hub/the-most-misunderstood-words-in-earth-observation-d0106adbe4b0)

- [Awesome-Super-Resolution](https://github.com/ptkin/Awesome-Super-Resolution) -> another 'awesome' repo, getting a little out of date now

- [Super-Resolution (python) Utilities for managing large satellite images](https://github.com/jshermeyer/SR_Utils)

- [pytorch-enhance](https://github.com/isaaccorley/pytorch-enhance) -> Library of Image Super-Resolution Models, Datasets, and Metrics for Benchmarking or Pretrained Use. Also [checkout this implementation in Jax](https://github.com/isaaccorley/jax-enhance)

- [Super Resolution in OpenCV](https://learnopencv.com/super-resolution-in-opencv/)

- [AI-based Super resolution and change detection to enforce Sentinel-2 systematic usage](https://medium.com/@sistema_gmbh/ai-based-super-resolution-and-change-detection-to-enforce-sentinel-2-systematic-usage-65aa37d0365) -> Worldview-2 images (2m) were used to create a reference dataset and increase the spatial resolution of the Copernicus sensor from 10m to 5m

- 🟡 [SRCDNet](https://github.com/liumency/SRCDNet) -> Super-resolution-based Change Detection Network with Stacked Attention Module for Images with Different Resolutions. SRCDNet is designed to learn and predict change maps from bi-temporal images with different resolutions · *Establish the degradation process and final evaluation checkpoint for scale four.*

- 🟡 [Model-Guided Deep Hyperspectral Image Super-resolution](https://github.com/chengerr/Model-Guided-Deep-Hyperspectral-Image-Super-resolution) -> code accompanying the paper: Model-Guided Deep Hyperspectral Image Super-Resolution · *Confirm the PyTorch version and dependencies used for training.*

- [Super-resolving beyond satellite hardware](https://github.com/smpetrie/superres) -> [paper](https://arxiv.org/abs/2103.06270) assessing SR performance in reconstructing realistically degraded satellite images

- 🟡 [satellite-pixel-synthesis-pytorch](https://github.com/KellyYutongHe/satellite-pixel-synthesis-pytorch) -> PyTorch implementation of NeurIPS 2021 paper: Spatial-Temporal Super-Resolution of Satellite Imagery via Conditional Pixel Synthesis · *Establish the held-out housing records and generation metric for the comparison.*

- 🟡 [SRE-HAN](https://github.com/bostankhan6/SRE-HAN) -> Squeeze-and-Residual-Excitation Holistic Attention Network improves super-resolution (SR) on remote-sensing imagery compared to other state-of-the-art attention-based SR models · *Separate reconstruction scores from the downstream YOLOv5 evaluation.*

- 🟡 [satsr](https://github.com/deephdc/satsr) -> A project to perform super-resolution on multispectral images from any satellite, including Sentinel 2, Landsat 8, VIIRS &MODIS · *The exact training and validation memberships need to be reconstructed.*

- [OLI2MSI](https://github.com/wjwjww/OLI2MSI) -> dataset for remote sensing imagery super-resolution composed of Landsat8-OLI and Sentinel2-MSI images

- 🟡 [MMSR](https://github.com/palmdong/MMSR) -> Learning Mutual Modulation for Self-Supervised Cross-Modal Super-Resolution · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [HSRnet](https://github.com/liangjiandeng/HSRnet) -> Hyperspectral Image Super-resolution via Deep Spatio-spectral Attention Convolutional Neural Networks · *The supplied CAVE test produces a reconstruction. Recover the simulated training and validation arrays for retraining.*

- 🟡 [RRSGAN](https://github.com/dongrunmin/RRSGAN) -> RRSGAN: Reference-Based Super-Resolution for Remote Sensing Image · *Verify that the included validation files match the paper’s full test cohort.*

- 🟡 [HDR-DSP-SR](https://github.com/centreborelli/HDR-DSP-SR) -> Self-supervised multi-image super-resolution for push-frame satellite images · *The inspected MSE routine covers synthetic validation. Confirm the equivalent metric for real SkySat imagery.*

- 🟡 [GAN-HSI-SR](https://github.com/AlanMorningLight/GAN-HSI-SR) -> Chen Zhuang's reimplementation of Hyperspectral Image Super-Resolution by Band Attention Through Adversarial Learning · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [SalDRN](https://github.com/hanlinwu/SalDRN) -> Lightweight Stepless Super-Resolution of Remote Sensing Images via Saliency-Aware Dynamic Routing Strategy [paper](https://arxiv.org/abs/2210.07598) · *The example leaves the exact training YAML and checkpoint pairing to the reader.*

- 🟡 [BlindSRSNF](https://github.com/hanlinwu/BlindSRSNF) -> Conditional Stochastic Normalizing Flows for Blind Super-Resolution of Remote Sensing Images [paper](https://arxiv.org/abs/2210.07751) · *Document the random degradation realisation and checkpoint selection for a matching PSNR comparison.*

- 🟡 [Sentinel2-SR-Toolbox](https://github.com/matciotola/Sentinel2-SR-Toolbox) -> A Comprehensive Benchmarking Framework for Sentinel-2 Sharpening: Methods, Dataset, and Evaluation Metrics · *Match the downloaded scenes and preprocessing options to the reported resolution comparison.*

#
## Pansharpening

<p align="center">
  <img src="images/pansharpen.png" width="500">
  <br>
  <b>Pansharpening example with a resolution difference of factor 4.</b>
</p>

Pansharpening is a data fusion method that merges the high spatial detail from a high-resolution panchromatic image with the rich spectral information from a lower-resolution multispectral image. The result is a single, high-resolution color image that retains both the sharpness of the panchromatic band and the color information of the multispectral bands. This process enhances the spatial resolution while preserving the spectral qualities of the original images. [Image source](https://www.researchgate.net/publication/308121983_Computer_Vision_for_Large_Format_Digital_Aerial_Cameras)

- Several algorithms described [in the ArcGIS docs](http://desktop.arcgis.com/en/arcmap/10.3/manage-data/raster-and-images/fundamentals-of-panchromatic-sharpening.htm), with the simplest being taking the mean of the pan and RGB pixel value.

- 🟡 [PGCU](https://github.com/Zeyu-Zhu/PGCU) -> Probability-based Global Cross-modal Upsampling for Pansharpening · *Recover the degradation settings and paired reference scenes for fusion scoring.*

- [rio-pansharpen](https://github.com/mapbox/rio-pansharpen) -> pansharpening Landsat scenes

- [Simple-Pansharpening-Algorithms](https://github.com/ThomasWangWeiHong/Simple-Pansharpening-Algorithms)

- [Working-For-Pansharpening](https://github.com/yuanmaoxun/Working-For-Pansharpening) -> long list of pansharpening methods and update of [Awesome-Pansharpening](https://github.com/Lihui-Chen/Awesome-Pansharpening)

- 🟡 [PSGAN](https://github.com/liuqingjie/PSGAN) -> A Generative Adversarial Network for Remote Sensing Image Pan-sharpening · *The scripts ask readers to construct the pansharpening dataset. Recover the exact image pairs.*

- 🟡 [Pansharpening-by-Convolutional-Neural-Network](https://github.com/ThomasWangWeiHong/Pansharpening-by-Convolutional-Neural-Network) · *Confirm the degradation and test crop settings used for the reported image metrics.*

- [PBR_filter](https://github.com/dbuscombe-usgs/PBR_filter) -> Pansharpening by Background Removal algorithm for sharpening RGB images

- [py_pansharpening](https://github.com/codegaj/py_pansharpening) -> multiple algorithms implemented in python

- 🟡 [Deep-Learning-PanSharpening](https://github.com/xyc19970716/Deep-Learning-PanSharpening) -> deep-learning based pan-sharpening code package, we reimplemented include PNN, MSDCNN, PanNet, TFNet, SRPPNN, and our purposed network DIPNet · *The exact IKONOS scenes and split must be recovered.*

- 🟢 [HyperTransformer](https://github.com/wgcban/HyperTransformer) -> A Textural and Spectral Feature Fusion Transformer for Pansharpening · *HyperTransformer Chikusei.*

- 🟢 [DIP-HyperKite](https://github.com/wgcban/DIP-HyperKite) -> Hyperspectral Pansharpening Based on Improved Deep Image Prior and Residual Reconstruction · *DIP-HyperKite Botswana.*

- 🟡 [D2TNet](https://github.com/Meiqi-Gong/D2TNet) -> A ConvLSTM Network with Dual-direction Transfer for Pan-sharpening · *Recover the dates and regions held out of the sequence model.*

- 🟡 [PanColorGAN-VHR-Satellite-Images](https://github.com/esertel/PanColorGAN-VHR-Satellite-Images) -> Rethinking CNN-Based Pansharpening: Guided Colorization of Panchromatic Images via GANs · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [MTL_PAN_SEG](https://github.com/andrewekhalel/MTL_PAN_SEG) -> Multi-task deep learning for satellite image pansharpening and segmentation · *Confirm the pairing of panchromatic inputs and segmentation labels.*

- 🟡 [Z-PNN](https://github.com/matciotola/Z-PNN) -> Pansharpening by convolutional neural networks in the full resolution framework · *Recover the degradation settings and paired reference scenes for fusion scoring.*

- 🟡 [GTP-PNet](https://github.com/HaoZhang1018/GTP-PNet) -> GTP-PNet: A residual learning network based on gradient transformation prior for pansharpening · *Recover the degradation settings and paired reference scenes for fusion scoring.*

- 🟡 [UDL](https://github.com/XiaoXiao-Woo/UDL) -> Dynamic Cross Feature Fusion for Remote Sensing Pansharpening · *Identify the toolbox configuration and evaluation data used for the fusion paper.*

- [PSData](https://github.com/yisun98/PSData) -> A Large-Scale General Pan-sharpening DataSet, which contains PSData3 (QB, GF-2, WV-3) and PSData4 (QB, GF-1, GF-2, WV-2).

- 🟡 [AFPN](https://github.com/yisun98/AFPN) -> Adaptive Detail Injection-Based Feature Pyramid Network For Pan-sharpening · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [pan-sharpening](https://github.com/yisun98/pan-sharpening) -> multiple methods demonstrated for multispectral and panchromatic images · *Match the evaluation file list and degradation settings to the reported PSNR results.*

- 🟡 [PSGan-Family](https://github.com/zhysora/PSGan-Family) -> PSGAN: A Generative Adversarial Network for Remote Sensing Image Pan-Sharpening · *The scripts ask readers to construct the pansharpening dataset. Recover the exact image pairs.*

- 🟡 [PanNet-Landsat](https://github.com/oyam/PanNet-Landsat) -> A Deep Network Architecture for Pan-Sharpening · *Recover the degradation settings and paired reference scenes for fusion scoring.*

- 🔴 [DLPan-Toolbox](https://github.com/liangjiandeng/DLPan-Toolbox) ->  Machine Learning in Pansharpening: A Benchmark, from Shallow to Deep Networks · *Copyright prevents release of the original benchmark images.*

- 🟡 [LPPN](https://github.com/ChengJin-git/LPPN) -> Laplacian pyramid networks: A new approach for multispectral pansharpening · *Confirm which reference scenes and degradation settings correspond to the reported fusion result.*

- 🟡 [S2_SSC_CNN](https://github.com/hvn2/S2_SSC_CNN) -> Zero-shot Sentinel-2 Sharpening Using A Symmetric Skipped Connection Convolutional Neural Network · *Identify the evaluation scenes and target resolution used for sharpening.*

- 🟡 [S2S_UCNN](https://github.com/hvn2/S2S_UCNN) -> Sentinel 2 sharpening using a single unsupervised convolutional neural network with MTF-Based degradation model · *Identify the evaluation scenes and target resolution used for sharpening.*

- 🟡 [SSE-Net](https://github.com/RSMagneto/SSE-Net) -> Spatial and Spectral Extraction Network With Adaptive Feature Fusion for Pansharpening · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [UCGAN](https://github.com/zhysora/UCGAN) -> Unsupervised Cycle-consistent Generative Adversarial Networks for Pan-sharpening · *Recover the degradation settings and paired reference scenes for fusion scoring.*

- 🔴 [GCPNet](https://github.com/Keyu-Yan/GCPNet) -> When Pansharpening Meets Graph Convolution Network and Knowledge Distillation · *The supplied script checks output shape on synthetic tensors. The distillation training pipeline is missing.*

- 🟡 [PanFormer](https://github.com/zhysora/PanFormer) -> PanFormer: a Transformer Based Model for Pan-sharpening · *Recover the degradation settings and paired reference scenes for fusion scoring.*

- 🟡 [Pansharpening](https://github.com/nithin-gr/Pansharpening) -> Pansformers: Transformer-Based Self-Attention Network for Pansharpening · *Reconstruct the reference-resolution simulation used for pansharpening scores.*

- [Sentinel-2 Band Pan-Sharpening](https://github.com/purijs/Sentinel-2-Superresolution)

- 🟡 [UAPN](https://github.com/keviner1/UAPN) -> Official PyTorch implementation of our TGRS paper: Deep Adaptive Pansharpening via Uncertainty-aware Image Fusion. · *Confirm the test annotations and scoring thresholds for the detector.*

- 🟡 [pansharpening-toolkit](https://github.com/Osman-Geomatics93/pansharpening-toolkit-) -> Pansharpening toolkit with classic and deep learning methods · *Pin the precise test scenes and resolution degradation used by each run.*

#
## Image-to-image translation

<p align="center">
  <img src="images/translation.png" width="500">
  <br>
  <b>(left) Sentinel-1 SAR input, (middle) translated to RGB and (right) Sentinel-2 true RGB image for comparison.</b>
</p>

Image-to-image translation is a crucial aspect of computer vision that utilizes machine learning models to transform an input image into a new, distinct output image. In the field of remote sensing, it plays a significant role in bridging the gap between different imaging domains, such as converting Synthetic Aperture Radar (SAR) images into RGB (Red Green Blue) images. This technology has a wide range of applications, including improving image quality, filling in missing information, and facilitating cross-domain image analysis and comparison. By leveraging deep learning algorithms, image-to-image translation has become a powerful tool in the arsenal of remote sensing researchers and practitioners. [Image source](https://www.researchgate.net/publication/335648375_SAR-to-Optical_Image_Translation_Using_Supervised_Cycle-Consistent_Adversarial_Networks)

- [How to Develop a Pix2Pix GAN for Image-to-Image Translation](https://machinelearningmastery.com/how-to-develop-a-pix2pix-gan-for-image-to-image-translation/) -> how to develop a Pix2Pix model for translating satellite photographs to Google map images. A good intro to GANS

- [A growing problem of ‘deepfake geography’: How AI falsifies satellite images](https://www.washington.edu/news/2021/04/21/a-growing-problem-of-deepfake-geography-how-ai-falsifies-satellite-images/)

- [Kaggle Pix2Pix Maps](https://www.kaggle.com/datasets/alincijov/pix2pix-maps) -> dataset for pix2pix to take a google map satellite photo and build a street map

- 🟡 [guided-deep-decoder](https://github.com/tuezato/guided-deep-decoder) -> With guided deep decoder, you can solve different image pair fusion problems, allowing super-resolution, pansharpening or denoising · *Match the demo inputs and optimisation stopping point to the reported reconstruction.*

- 🟡 [hackathon-ci-2020](https://github.com/paulaharder/hackathon-ci-2020) -> generate nighttime imagery from infrared observations · *Reconstruct the paired input and target times used for the SSIM comparison.*

- 🟡 [satellite-to-satellite-translation](https://github.com/anonymous-ai-for-earth/satellite-to-satellite-translation) -> VAE-GAN architecture for unsupervised image-to-image translation with shared spectral reconstruction loss. Model is trained on GOES-16/17 and Himawari-8 L1B data · *Match the paired satellite acquisitions and generation metrics to the published test.*

- [Pytorch implementation of UNet for converting aerial satellite images into google maps kinda images](https://github.com/greed2411/unet_pytorch)

- 🟡 [Seamless-Satellite-image-Synthesis](https://github.com/Misaliet/Seamless-Satellite-image-Synthesis) -> generate abitrarily large RGB images from a map · *Rebuild the original Digimap tile selection under the source licence.*

- [How to Develop a Pix2Pix GAN for Image-to-Image Translation](https://machinelearningmastery.com/how-to-develop-a-pix2pix-gan-for-image-to-image-translation/) -> article on machinelearningmastery.com

- 🟡 [Satellite-Imagery-to-Map-Translation-using-Pix2Pix-GAN-framework](https://github.com/anh-nn01/Satellite-Imagery-to-Map-Translation-using-Pix2Pix-GAN-framework) · *The generator weights are linked. The paired test images and quantitative comparison need confirmation.*

- 🟡 [RSIT_SRM_ISD](https://github.com/summitgao/RSIT_SRM_ISD) -> PyTorch implementation of Remote sensing image translation via style-based recalibration module and improved style discriminator · *Confirm the PyTorch version and dependencies used for training.*

- [ACPV-Net](https://heinzjiao.github.io/acpv-net-project-page/) -> All-Class Polygonal Vectorization for Seamless Vector Map Generation from Aerial Imagery

- 🟡 [pix2pix_google_maps](https://github.com/manishemirani/pix2pix_google_maps) -> Converts satellite images to map images using pix2pix models · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [sar2color-igarss2018-chainer](https://github.com/enomotokenji/sar2color-igarss2018-chainer) -> Image Translation Between Sar and Optical Imagery with Generative Adversarial Nets · *Match the PALSAR and ASTER test pairs to the quantitative colour evaluation.*

- [HSI2RGB](https://github.com/JakobSig/HSI2RGB) -> Create realistic looking RGB images using remote sensing hyperspectral images

- 🟡 [sat_to_map](https://github.com/shagunuppal/sat_to_map) -> Learning mappings to generate city maps images from corresponding satellite images · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [pix2pix-GANs](https://github.com/shashi7679/pix2pix-GANs) -> Generate Map using Satellite Image & PyTorch · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [map-sat](https://github.com/miquel-espinosa/map-sat) -> Generate Your Own Scotland: Satellite Image Generation Conditioned on Maps · *Recover the paired map and satellite test areas.*

- 🟢 [SAR Image Colorization — Attention GAN](https://github.com/fahad-mughal-rehman/sar-colorization-gan) -> translates grayscale SAR imagery into optical-style RGB using an Attention U-Net generator and multi-scale PatchGAN discriminator · *Paired SAR colourisation PSNR and SSIM.*

- 🟡 [Any2Any](https://github.com/MiliLab/Any2Any) -> unified latent-diffusion framework for arbitrary translation among heterogeneous remote-sensing modalities, trained with the paired five-modality RST-1M dataset. Paper: Any2Any: Unified Arbitrary Modality Translation for Remote Sensing · *Match each comparison to an available checkpoint and evaluation manifest.*

#
## Data fusion

<p align="center">
  <img src="images/fusion.png" width="800">
  <br>
  <b>Illustration of a fusion workflow.</b>
</p>

Data fusion is a technique for combining information from different sources such as Synthetic Aperture Radar (SAR), optical imagery, and non-imagery data such as Internet of Things (IoT) sensor data. The integration of diverse data sources enables data fusion to overcome the limitations of individual sources, leading to the creation of models that are more accurate and informative than those constructed from a single source. [Image source](https://www.mdpi.com/2072-4292/14/18/4458)

- 🟡 [SCION](https://github.com/medalimoussa/SCION) -> Adds a gated Sentinel-1 branch to THREASURE-Net's Sentinel-2 time series for canopy height mapping against LiDAR in France. · *Regenerate the omitted trained checkpoints before rebuilding figure inputs.*

- [Awesome-Data-Fusion-for-Remote-Sensing](https://github.com/px39n/Awesome-Data-Fusion-for-Remote-Sensing)

- 🟡 [UDALN_GRSL](https://github.com/JiaxinLiCAS/UDALN_GRSL) -> Deep Unsupervised Blind Hyperspectral and Multispectral Data Fusion · *Confirm the degradation settings and reference images used for fusion scoring.*

- 🟡 [CropTypeMapping](https://github.com/ellaampy/CropTypeMapping) -> Crop type mapping from optical and radar (Sentinel-1&2) time series using attention-based deep learning · *Match the region-specific temporal sampling and software versions to the target accuracy.*

- 🟡 [Multimodal-Remote-Sensing-Toolkit](https://github.com/likyoo/Multimodal-Remote-Sensing-Toolkit) -> uses Hyperspectral and LiDAR Data · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [Aerial-Template-Matching](https://github.com/m-hamza-mughal/Aerial-Template-Matching) -> development of an algorithm for template Matching on aerial imagery applied to UAV dataset · *Match the released template pairs and acceptance threshold to the reported comparison.*

- 🟡 [DS_UNet](https://github.com/SebastianHafner/DS_UNet) -> Sentinel-1 and Sentinel-2 Data Fusion for Urban Change Detection using a Dual Stream U-Net, uses Onera Satellite Change Detection dataset · *Determine which dates and Sentinel scene pairs were held out for evaluation.*

- 🟡 [DDA_UrbanExtraction](https://github.com/SebastianHafner/DDA_UrbanExtraction) -> Unsupervised Domain Adaptation for Global Urban Extraction using Sentinel-1 and Sentinel-2 Data · *Preserve the original date filters, regions and export grid for the comparison.*

- 🟡 [swinstfm](https://github.com/LouisChen0104/swinstfm) -> Remote Sensing Spatiotemporal Fusion using Swin Transformer · *Match the chosen temporal image triplets to the RMSE comparison.*

- 🟡 [LoveCS](https://github.com/Junjue-Wang/LoveCS) -> Cross-sensor domain adaptation for high-spatial resolution urban land-cover mapping: from airborne to spaceborne imagery · *Confirm which fold assignments were used to aggregate the reported metrics.*

- 🟡 [comingdowntoearth](https://github.com/aysim/comingdowntoearth) -> Implementation of 'Coming Down to Earth: Satellite-to-Street View Synthesis for Geo-Localization' · *Match the pretraining checkpoint to the downstream evaluation sample and protocol.*

- 🟡 [Matching between acoustic and satellite images](https://github.com/giovgiac/neptune) · *Confirm which ARACATI 2017 pairs and matching threshold are used.*

- 🟡 [MapRepair](https://github.com/zorzi-s/MapRepair) -> Deep Cadastre Maps Alignment and Temporal Inconsistencies Fix in Satellite Images · *Match the predicted repairs to the reference polygons used for evaluation.*

- 🟡 [Compressive-Sensing-and-Deep-Learning-Framework](https://github.com/rahulgite94/Compressive-Sensing-and-Deep-Learning-Framework) ->  Compressive Sensing is used as an initial guess to combine data from multiple sources, with LSTM used to refine the result · *Fix the filtering and partition before comparing reconstructed images.*

- 🟡 [DeepSim](https://github.com/wangxiaodiu/DeepSim) -> DeepSIM: GPS Spoofing Detection on UAVs using Satellite Imagery Matching · *Confirm the location-level grouping and exact comparison pairs before using its accuracy.*

- 🟡 [MHF-net](https://github.com/XieQi2015/MHF-net) -> Multispectral and Hyperspectral Image Fusion by MS/HS Fusion Net · *Match the fusion experiment to its spatial degradation settings and reference image.*

- 🟡 [Remote_Sensing_Image_Fusion](https://github.com/huangshanshan33/Remote_Sensing_Image_Fusion) -> Semi-Supervised Remote Sensing Image Fusion Using Multi-Scale Conditional Generative Adversarial network with Siamese Structure · *Identify the input scene release and test crops passed to the fusion evaluator.*

- 🟡 [CNNs for Multi-Source Remote Sensing Data Fusion](https://github.com/yyyyangyi/CNNs-for-Multi-Source-Remote-Sensing-Data-Fusion) -> Single-stream CNN with Learnable Architecture for Multi-source Remote Sensing Data · *Confirm which sampling and model configuration generated the reported OA and Kappa.*

- 🟡 [Deep Generative Reflectance Fusion](https://github.com/Cervest/ds-generative-reflectance-fusion) -> Achieving Landsat-like reflectance at any date by fusing Landsat and MODIS surface reflectance with deep generative models · *Identify the generated samples and run configurations used for the averaged scores.*

- 🟡 [IEEE_TGRS_MDL-RS](https://github.com/danfenghong/IEEE_TGRS_MDL-RS) ->  More Diverse Means Better: Multimodal Deep Learning Meets Remote-Sensing Imagery Classification · *Match the modality combination and labelled pixel split to the selected CNN result.*

- 🟡 [SSRNET](https://github.com/hw2hwei/SSRNET) -> SSR-NET: Spatial-Spectral Reconstruction Network for Hyperspectral and Multispectral Image Fusion · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [cross-view-image-matching](https://github.com/kregmi/cross-view-image-matching) -> Bridging the Domain Gap for Ground-to-Aerial Image Matching · *Identify which CVUSA checkpoint and feature fusion settings produced the reported score.*

- 🟡 [CoF-MSMG-PCNN](https://github.com/WeiTan1992/CoF-MSMG-PCNN) -> Remote Sensing Image Fusion via Boundary Measured Dual-Channel PCNN in Multi-Scale Morphological Gradient Domain · *Identify the reference image pairs and metric settings behind the published comparison.*

- 🟡 [robust_matching_network_on_remote_sensing_imagery_pytorch](https://github.com/mrk1992/robust_matching_network_on_remote_sensing_imagery_pytorch) -> A Robust Matching Network for Gradually Estimating Geometric Transformation on Remote Sensing Imagery · *Match the pretrained model to the held-out transformations and error threshold.*

- 🟡 [edcstfn](https://github.com/theonegis/edcstfn) -> An Enhanced Deep Convolutional Model for Spatiotemporal Image Fusion · *Confirm the spatial partition and matching dates for fusion evaluation.*

- 🟡 [ganstfm](https://github.com/theonegis/ganstfm) -> A Flexible Reference-Insensitive Spatiotemporal Fusion Model for Remote Sensing Images Using Conditional Generative Adversarial Network · *Recover the input date pairs and target images for the reported fusion errors.*

- 🔴 [CMAFF](https://github.com/DocF/CMAFF) -> Cross-Modality Attentive Feature Fusion for Object Detection in Multispectral Remote Sensing Imagery · *The release contains fusion diagrams and results but no executable detector implementation.*

- 🟡 [SOLC](https://github.com/yisun98/SOLC) -> MCANet: A joint semantic segmentation framework of optical and SAR images for land use classification. Uses [WHU-OPT-SAR-dataset](https://github.com/AmberHen/WHU-OPT-SAR-dataset) · *Identify the specific model run and checkpoint for each reported OA and mIoU pair.*

- 🟡 [MFT](https://github.com/AnkurDeria/MFT) -> Multimodal Fusion Transformer for Remote Sensing Image Classification · *Match the model settings and checkpoint to the Trento run.*

- 🟡 [ISPRS_S2FL](https://github.com/danfenghong/ISPRS_S2FL) -> Multimodal Remote Sensing Benchmark Datasets for Land Cover Classification with A Shared and Specific Feature Learning Model · *The demo covers Houston. Berlin and Augsburg need separate settings.*

- 🟡 [HSHT-Satellite-Imagery-Synthesis](https://github.com/yuvalofek/HSHT-Satellite-Imagery-Synthesis) -> Improving Flood Maps by Increasing the Temporal Resolution of Satellites Using Hybrid Sensor Fusion · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [MDC](https://github.com/Kasra2020/MDC) -> Unsupervised Data Fusion With Deeper Perspective: A Novel Multisensor Deep Clustering Algorithm · *Recover the paired sensor inputs and label matching convention used for clustering scores.*

- 🟡 [FusAtNet](https://github.com/ShivamP1993/FusAtNet) -> FusAtNet: Dual Attention based SpectroSpatial Multimodal Fusion Network for Hyperspectral and LiDAR Classification · *Confirm per-class training indices and initialisation used for the reported accuracy.*

- 🟢 [AMM-FuseNet](https://github.com/oktaykarakus/ReSIF/tree/main/AMM-FuseNet) -> Attention-Based Multi-Modal Image Fusion Network for Land Cover Mapping · *AMM-FuseNet Hunan.*

- 🔴 [MANet](https://github.com/caohuimin/MANet) -> MANet: A Network Architecture for Remote Sensing Spatiotemporal Fusion Based on Multiscale and Attention Mechanisms · *The release supplies the network definition but no training or evaluation pipeline.*

- 🔴 [DCSA-Net](https://github.com/Julia90/DCSA-Net) -> Dynamic Convolution Self-Attention Network for Land-Cover Classification in VHR Remote-Sensing Images · *The release lacks training and evaluation pipelines.*

- 🟡 [deforestation-from-data-fusion](https://github.com/felferrari/deforestation-from-data-fusion) -> Fusing Sentinel-1 and Sentinel-2 images for deforestation detection in the Brazilian Amazon under diverse cloud conditions · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [sct-fusion](https://git.tu-berlin.de/rsim/sct-fusion) -> Transformer-based Multi-Modal Learning for Multi Label Remote Sensing Image Classification · *Check the exact BigEarthNet split CSV files and LMDB construction before rating.*

- 🟡 [RSI-MMSegmentation](https://github.com/EarthNets/RSI-MMSegmentation) -> GAMUS: A Geometry-aware Multi-modal Semantic Segmentation Benchmark for Remote Sensing Data · *Match the dataset version and loader to the model configuration used for the benchmark.*

- 🟡 [dfc2022-baseline](https://github.com/isaaccorley/dfc2022-baseline) -> baseline solution to the 2022 IEEE GRSS Data Fusion Contest (DFC2022) using TorchGeo, PyTorch Lightning, and Segmentation Models PyTorch to train a U-Net with a ResNet-18 backbone and a loss function of Focal + Dice loss to perform semantic segmentation on the DFC2022 dataset · *The documented test score requires submission to an external evaluation service.*

- [multiviewRS-models](https://github.com/fmenat/multiviewRS-models) -> List of multi-view fusion learning models proposed for remote sensing (RS) multi-view data

- 🟡 [TIF: Time-series-based Image Fusion](https://github.com/GERSL/TIF) -> produce 10 m Harmonized Landsat and Sentinel-2 (HLS) data by fusing 30 m Landsat 8-9 and 10 m Sentinel-2 A/B time series · *Identify which dates and pixels were withheld from the time series for the RMSE comparison.*

- 🟢 [AnytimeFormer](https://github.com/tangkai-RS/AnytimeFormer) -> Fusing irregular and asynchronous SAR-optical time series to reconstruct reflectance at any given time · *AnytimeFormer Germany site.*

- 🟡 [Rose](https://github.com/bailubin/Rose) -> Integrating remote sensing with OpenStreetMap data for comprehensive scene understanding through multi-modal self-supervised learning · *Match the pretraining run to the target segmentation split.*

- 🟡 [MDAF-Net](https://github.com/MSFLabX/MDAF-Net) -> a multimodal fusion framework designed for joint classification of hyperspectral imaging (HSI) and LiDAR data · *Recover the exact ten IF_CALC partitions used to compute the average accuracy.*

#
## Generative networks

<p align="center">
  <img src="images/gan.png" width="500">
  <br>
  <b>Example generated images using a GAN.</b>
</p>

Generative networks (e.g. GANs and diffusion models) aim to generate new, synthetic data that appears similar to real-world data. This generated data can be used for a wide range of purposes, including data augmentation, data imbalance correction, and filling in missing or corrupted data. Including generating synthetic data can improve the performance of remote sensing algorithms and models, leading to more accurate and reliable results. [Image source](https://arxiv.org/abs/2207.14580)

- 🟡 [NIR-GAN](https://github.com/simon-donike/NIR-GAN) -> NIR-GAN: Generate a synthetic NIR band from RGB Remote Sensing Imagery (Sentinel-2, SPOT, basemaps, ...) · *Establish the held-out paired scenes and quantitative metric protocol for the comparison.*

- [Using Generative Adversarial Networks to Address Scarcity of Geospatial Training Data](https://medium.com/radiant-earth-insights/using-generative-adversarial-networks-to-address-scarcity-of-geospatial-training-data-e61cacec986e) -> GAN perform better than CNN in segmenting land cover classes outside of the training dataset (article, no code)

- 🟡 [Building-A-Nets](https://github.com/lixiang-ucas/Building-A-Nets) -> robust building extraction from high-resolution remote sensing images with adversarial networks · *Match the segmentation test tiles and class mapping to the reported metric.*

- 🟡 [GANmapper](https://github.com/ualsg/GANmapper) -> a building footprint generator using Generative Adversarial Networks · *Confirm the building footprint reference set and geometric scoring procedure.*

- 🟡 [CSA-CDGAN](https://github.com/wangle53/CSA-CDGAN) -> Channel Self-Attention Based Generative Adversarial Network for Change Detection of Remote Sensing Images · *Record the generated partition lists and random state.*

- 🟡 [DSGAN](https://github.com/lzhengchun/DSGAN) -> a conditinal GAN for dynamic precipitation downscaling · *Only Encoded-CGAN is released for the five-model comparison.*

- [MarsGAN](https://github.com/kheyer/MarsGAN) -> GAN trained on satellite photos of Mars

- 🟡 [HC_ADGAN](https://github.com/summitgao/HC_ADGAN) -> codes for the paper Adaptive Dropblock Enhanced GenerativeAdversarial Networks for Hyperspectral Image Classification · *Match the GAN demo’s labelled samples and run settings to the reported kappa.*

- 🟡 [SCALAE](https://github.com/LendelTheGreat/SCALAE) -> Formatting the Landscape: Spatial conditional GAN for varying population in satellite imagery. Method to generate satellite imagery from custom 2D population maps · *Recover the reference image sample and generator snapshot used for FID.*

- 🟡 [Satellite-Image-Forgery-Detection-and-Localization](https://github.com/tailongnguyen/Satellite-Image-Forgery-Detection-and-Localization) · *Confirm the scikit-learn version and dependencies used for training.*

- 🟡 [STGAN](https://github.com/ermongroup/STGAN) -> PyTorch Implementation of STGAN for Cloud Removal in Satellite Images · *Select the final batch size and normalisation settings for the STGAN comparison.*

- 🟡 [ds-gan-spatiotemporal-evaluation](https://github.com/Cervest/ds-gan-spatiotemporal-evaluation) -> evaluating use of deep generative models in remote sensing applications · *Identify the generated samples and run configurations used for the averaged scores.*

- 🟡 [GAN-based method to generate high-resolution remote sensing for data augmentation and image classification](https://github.com/weihancug/GAN-based-HRRS-Sample-Generation-for-Image-Classification) · *Match the dataset partition and generated sample set to the Inception score calculation.*

- 🟡 [Remote-Sensing-Image-Generation](https://github.com/aashishrai3799/Remote-Sensing-Image-Generation) -> Generate RS Images using Generative Adversarial Networks (GAN) · *Confirm the RSI-CB partition used for the reported classification accuracy.*

- 🟡 [RoadDA](https://github.com/LANMNG/RoadDA) -> Stagewise Unsupervised Domain Adaptation with Adversarial Self-Training for Road Segmentation of Remote Sensing Images · *Identify the target road tiles retained for the adaptation evaluation.*

- 🟡 [PSGan-Family](https://github.com/zhysora/PSGan-Family) -> A Generative Adversarial Network for Remote Sensing Image Pan-Sharpening · *The scripts ask readers to construct the pansharpening dataset. Recover the exact image pairs.*

- 🟡 [Satellite Image Augmetation with GANs](https://github.com/Oarowolo11/11785-Project) -> Image Augmentation for Satellite Images · *The classifier comparison requires the precise real/synthetic sample mixture and validation partition for both GAN variants.*

- 🟡 [opt2sar-cyclegan](https://github.com/zzh811/opt2sar-cyclegan) -> Research on SAR image generation method based on non-homologous data · *Confirm the paired test scenes and quantitative optical-to-SAR comparison.*

- 🟡 [Shoreline_Extraction_GAN](https://github.com/mlundine/Shoreline_Extraction_GAN) -> Shoreline extraction via generative adversarial networks, prediction via LSTMs · *Reconstruct the shoreline reference transects and dates used for validation.*

- 🟡 [Landsat8-Sentinel2-Fusion](https://github.com/Rohit18/Landsat8-Sentinel2-Fusion) -> Translating Landsat 8 to Sentinel-2 using a GAN · *Recover the dates and spatial alignment of the held-out cross-sensor pairs.*

- 🟡 [Seg2Sat](https://github.com/RubenGres/Seg2Sat) -> Seg2Sat explores the potential of diffusion algorithms such as StableDiffusion and ControlNet to generate aerial images based on terrain segmentation data · *Fix the held-out masks, prompts and sampling parameters used for comparison.*

- 🟡 [SAR2Optical](https://github.com/MuhammedM294/SAR2Optical) -> Transcoding Sentinel-1 SAR to Sentinel-2 using cGAN · *Match the paired scene dates and held-out NIR references to the translation experiment.*

- 🟡 [Urban-Tree-Generator](https://github.com/adnan0819/Urban-Tree-Generator) -> Spatio-Temporal and Generative Deep Learning for Urban Tree Localization and Modeling [paper](https://link.springer.com/article/10.1007/s00371-022-02526-x) · *Recover the validation image assignment for the reported model.*

- 🟢 [EcoMapper](https://github.com/maltevb/ecomapper) -> Generative Modeling for Climate-Aware Satellite Imagery · *EcoMapper ControlNet validation.*

- 🟡 [WGAST](https://github.com/Sofianebouaziz1/WGAST) -> Weakly-Supervised Generative Network for Daily 10 m Land Surface Temperature Estimation via Spatio-Temporal Fusion · *Trace the validation reference set and quantitative evaluator for the generator configuration.*

- 🟡 [EarthSynth: Generating Informative Earth Observation with Diffusion Models](https://github.com/jaychempan/EarthSynth) · *Pin the diffusion base model and generation protocol.*

- 🟡 [SatDiFuser](https://github.com/yurujaja/SatDiFuser) -> Can Generative Geospatial Diffusion Models Excel as Discriminative Geospatial Foundation Models? · *Match the diffusion checkpoint and GEO-Bench task configuration to the result.*

- 🟢 [CTGAN](https://github.com/come880412/CTGAN) -> Cloud Transformer Generative Adversarial Network · *CTGAN Sen2_MTC reconstruction.*

 - 🟢 [SADER](https://github.com/zyfzs0/SADER) -> Structure-Aware Diffusion Framework with Deterministic Resampling for Multi-Temporal Remote Sensing Cloud Removal · *SADER Eastern Asia reconstruction.*

- 🟡 [noise2change](https://github.com/chiangliu/noise2change) -> Generating Any Changes in the Noise Domain · *Confirm the generated training pairs and independent change test set.*

- 🟢 [SAT-JEPA-DIFF](https://github.com/VU-AIML/SAT-JEPA-DIFF/) -> Bridging Self-Supervised Learning and Generative Diffusion for Satellite Image Forecasting. · *SAT-JEPA-DIFF reconstruction.*

- 🟡 [TerraDiT](https://github.com/mvrl/TerraDiT) -> code for papers: TerraDiT: Point-Conditioned Diffusion Transformer for Satellite Image Synthesis; TerraDiT-Ω: Unified Spatial Control for Satellite Image Synthesis with Any Geospatial Primitive · *Confirm access to the satellite DINOv3 weights used for REPA alignment during training.*

#
## Autoencoders, dimensionality reduction, image embeddings & similarity search

<p align="center">
  <img src="images/autoencoder.png" width="600">
  <br>
  <b>Example of using an autoencoder to create a low dimensional representation of hyperspectral data.</b>
</p>

Autoencoders are a type of neural network that aim to simplify the representation of input data by compressing it into a lower dimensional form. This is achieved through a two-step process of encoding and decoding, where the encoding step compresses the data into a lower dimensional representation, and the decoding step restores the data back to its original form. The goal of this process is to reduce the data's dimensionality, making it easier to store and process, while retaining the essential information. Dimensionality reduction, as the name suggests, refers to the process of reducing the number of dimensions in a dataset. This can be achieved through various techniques such as principal component analysis (PCA) or singular value decomposition (SVD). Autoencoders are one type of neural network that can be used for dimensionality reduction. In the field of computer vision, image embeddings are vector representations of images that capture the most important features of the image. These embeddings can then be used to perform similarity searches, where images are compared based on their features to find similar images. This process can be used in a variety of applications, such as image retrieval, where images are searched based on certain criteria like color, texture, or shape. It can also be used to identify duplicate images in a dataset. [Image source](https://www.mdpi.com/2072-4292/11/7/864)

- [Awesome-Geospatial-Embeddings](https://github.com/hfangcat/Awesome-Geospatial-Embeddings) -> A curated list of papers that focus on how to represent Earth data in embedding space

- [Towards Geospatial Embeddings — ISPRS 2026 Tutorial](https://github.com/konstantinklemmer/isprs26-embeddings-tutorial) -> hands-on notebooks for using SatCLIP and AlphaEarth embeddings and producing training-free MOSAIKS features

- 🟡 [LEt-SNE](https://github.com/meghshukla/LEt-SNE) -> Dimensionality Reduction and visualization technique that compensates for the curse of dimensionality · *Record the projection seed and train/test sample identities for the selected visualisation.*

- [Image-Similarity-Search](https://github.com/spaceml-org/Image-Similarity-Search) -> an app that helps perform super fast image retrieval on PyTorch models for better embedding space interpretability

- [Interactive-TSNE](https://github.com/spaceml-org/Interactive-TSNE) -> a tool that provides a way to visually view a PyTorch model's feature representation for better embedding space interpretability

- 🟡 [RoofNet](https://github.com/ultysim/RoofNet) -> identify roof age using historical satellite images to lower the customer acquisition cost for new solar installations. Uses a VAE: Variational Autoencoder · *Confirm the PyTorch version and dependencies used for training.*

- [Visual search over billions of aerial and satellite images](https://arxiv.org/abs/2002.02624)

- 🟡 [parallax](https://github.com/uber-research/parallax) -> Tool for interactive embeddings visualization · *Identify the exact image subset and embedding settings used for the published view.*

- 🟡 [Deep-Gapfill](https://github.com/remicres/Deep-Gapfill) -> Official implementation of Optical image gap filling using deep convolutional autoencoder from optical and radar images · *Recover the OTBTF training parameters and held-out acquisition dates for the exported model.*

- 🟡 [Mxnet repository for generating embeddings on satellite images](https://github.com/fisch92/Metric-embeddings-for-satellite-image-classification) -> Includes sampling of images, mining algorithms, different architectures, error functions, measures for evaluation. · *Reconstruct the imagery corpus and held-out similarity pairs.*

- 🟡 [CLIP-rsicd](https://github.com/arampacha/CLIP-rsicd) -> fine tuning CLIP on the [RSICD](https://github.com/201528014227051/RSICD_optimal) image captioning dataset, to enable querying large catalogues in natural language using 🤗 · *Match the particular text/image partition and evaluation procedure to each released model.*

- 🟡 [GRN-SNDL](https://github.com/jiankang1991/GRN-SNDL) -> model the relations between samples (or scenes) by making use of a graph structure which is fed into network learning · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [SauMoCo](https://github.com/jiankang1991/SauMoCo) -> Deep Unsupervised Embedding for Remotely Sensed Images Based on Spatially Augmented Momentum Contrast · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [TGRS_RiDe](https://github.com/jiankang1991/TGRS_RiDe) -> Rotation Invariant Deep Embedding for RemoteSensing Images · *Confirm the PyTorch version and dependencies used for training.*

- 🟢 [RaVAEn](https://github.com/spaceml-org/RaVAEn) -> RaVAEn is a lightweight, unsupervised approach for change detection in satellite data based on Variational Auto-Encoders (VAEs) with the specific purpose of on-board deployment · *RaVAEn small VAE.*

- 🟡 [Reverse image search using deep discrete feature extraction and locality-sensitive hashing](https://github.com/martenjostmann/deep-discrete-image-retrieval) · *Identify the gallery, query IDs and backend behind the reported retrieval comparison.*

- 🟡 [SNCA_CE](https://github.com/jiankang1991/SNCA_CE) -> Deep Metric Learning based on Scalable Neighborhood Components for Remote Sensing Scene Characterization · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [LandslideDetection-from-satellite-imagery](https://github.com/shulavkarki/LandslideDetection-from-satellite-imagery) -> Using Attention and Autoencoder boosted CNN · *Recover the test image assignments shared by the pretrained and attention experiments.*

- 🟡 [split-brain-remote-sensing](https://github.com/vladan-stojnic/split-brain-remote-sensing) -> Analysis of Color Space Quantization in Split-Brain Autoencoder for Remote Sensing Image Classification · *Confirm the Keras version and dependencies used for training.*

- [image-similarity-measures](https://github.com/up42/image-similarity-measures) -> Implementation of eight evaluation metrics to access the similarity between two images

- 🟡 [Large_Scale_GeoVisual_Search](https://github.com/sdhayalk/Large_Scale_GeoVisual_Search) -> ResNet architecture on UC Merced Land Use Dataset with hamming distance for similarity based search · *Match the query and database lists to the training snapshot used to generate the search index.*

- [geobacter](https://github.com/JakeForsey/geobacter) -> Generates useful feature embeddings for geospatial locations

- 🟡 [Satellite-Image-Segmentation](https://github.com/kunnalparihar/Satellite-Image-Segmentation) -> the KV-Net model uses this feature of autoencoders to reconnect the disconnected roads · *Identify the image and mask partitions used to compare both trainers.*

- [Satellite-Image-Enhancement](https://github.com/VNDhanush/Satellite-Image-Enhancement) -> Image enhancement using GAN's and autoencoders

- [Variational-Autoencoder-For-Satellite-Imagery](https://github.com/RayanAAY-ops/Variational-Autoencoder-For-Satellite-Imagery) -> a special VAE to squeeze N images into one single representation with colors segmentating the different objects

- [DINCAE](https://github.com/gher-ulg/DINCAE) -> Data-Interpolating Convolutional Auto-Encoder is a neural network to reconstruct missing data in satellite observations

- 🟡 [3D_SITS_Clustering](https://github.com/ekalinicheva/3D_SITS_Clustering) -> Unsupervised Satellite Image Time Series Clustering Using Object-Based Approaches and 3D Convolutional Autoencoder · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [sat_cnn](https://github.com/GDSL-UL/sat_cnn) -> Estimating Generalized Measures of Local Neighbourhood Context from Multispectral Satellite Images Using a Convolutional Neural Network. Uses a convolutional autoencoder (CAE) · *Identify the neighbourhood samples held out from fitting before comparing mean squared error.*

- 🟢 [you-are-here](https://github.com/ZhouMengjie/you-are-here) -> You Are Here: Geolocation by Embedding Maps and Images · *You Are Here Union Square top-1 route accuracy.*

- [Tensorflow similarity](https://github.com/tensorflow/similarity) -> offers state-of-the-art algorithms for metric learning and all the necessary components to research, train, evaluate, and serve similarity-based models

- 🟡 [Airbus_SDC_dup](https://github.com/WillieMaddox/Airbus_SDC_dup) -> Project focused on detecting duplicate regions of overlapping satellite imagery. Applied to Airbus ship detection dataset · *Confirm how duplicate ship images were excluded from validation.*

- 🟡 [scale-mae](https://github.com/bair-climate-initiative/scale-mae) -> Scale-MAE: A Scale-Aware Masked Autoencoder for Multiscale Geospatial Representation Learning · *Match the fMoW split files and fine-tuning settings to the reported checkpoint.*

- 🟡 [Cross-Scale-MAE](https://github.com/aicip/Cross-Scale-MAE) -> code for paper: Cross-Scale MAE: A Tale of Multiscale Exploitation in Remote Sensing · *Match the pretraining crop scales to the downstream evaluation split.*

- 🟡 [satclip](https://github.com/microsoft/satclip) -> A Global, General-Purpose Geographic Location Encoder from Microsoft · *Match the S2-100K checkpoint to the downstream geographic partition and scorer.*

- 🟡 [OSMGraphCLIP](https://github.com/d-michail/osmgraphclip) -> A CLIP-style contrastive model that learns global location representations from OpenStreetMap graphs and geographic coordinates · *Identify the held-out graph and imagery pairs for the embedding comparison.*

- [Astronaut Photography Localization & Iterative Coregistration](https://earthloc-and-earthmatch.github.io/)

- 🟡 [rs-cbir](https://github.com/amirafshari/rs-cbir) -> Satellite Image Vector Database and Multimodal Search using fine-tuned ResNet50 on AID dataset · *A classifier validation fraction does not establish the retrieval queries and gallery used for comparison.*

- [TorchSpatial](https://github.com/seai-lab/TorchSpatial) -> A Location Encoding Framework and Benchmark for Spatial Representation Learning

- [experimental-design-multichannel](https://github.com/sbb-gh/experimental-design-multichannel) -> Task-based image channel selection e.g. select most informative hyperspectral wavelengths and perform a task. [Paper](https://openreview.net/forum?id=MloaGA6WwX).

- 🟢 [PMAA](https://github.com/XavierJiezou/PMAA) -> A Progressive Multi-scale Attention Autoencoder Model for High-Performance Cloud Removal from Multi-temporal Satellite Imagery · *PMAA Sen2_MTC_New.*

- 🟡 [Temporal MOSAIKS](https://github.com/isaaccorley/temporal-mosaiks) -> Embed2Scale Challenge 4th Place Solution (Training Free!) · *Match the embedding submission to the challenge evaluation protocol.*

- 🟡 [RANGE](https://github.com/mvrl/RANGE) -> Retrieval Augmented Neural Fields for Multi-Resolution Geo-Embeddings · *Recreate the full checkout and validation fraction for the particular classifier comparison.*

- 🟢 [geoclap](https://github.com/mvrl/geoclap) -> Learning Tri-modal Embeddings for Zero-Shot Soundscape Mapping · *GeoCLAP SoundingEarth retrieval.*

- 🟡 [Predicting butterfly species presence from satellite data](https://github.com/vdplasthijs/PECL) -> Resnet-based model to predict species presence vectors from satellite images. The model uses PECL (Paired Embeddings Contrastive Loss) as contrastive regularisation. · *Match the observation records and negative samples to the evaluation subset.*

- [NeuCo-Bench](https://github.com/embed2scale/NeuCo-Bench) -> a benchmarking framework for evaluating compressed embeddings on downstream tasks. Originally developed to evaluate challenge submissions for the 2025 EARTHVISION Challenge at CVPR

- [GeoVibes](https://github.com/cr458/geovibes) -> toolkit for evaluating geospatial embeddings models through similarity search, combining FAISS vector indexing with DuckDB metadata to enable interactive map-based exploration

- [Tessera embeddings explorer](https://github.com/sk818/TEE)

- [pixelverse](https://github.com/developmentseed/pixelverse) -> Cloud native tooling to generate and store pixelwise geospatial foundation model embeddings.

- 🟡 [Looted Site Detection](https://github.com/microsoft/looted_site_detection) -> compares embeddings with CNNs, by Microsoft · *Reconstruct the full multi-year Planet mosaic inputs and site assignments used in the CNN evaluation.*

- [AI-for-Good-Tutorial-2026](https://github.com/embed2scale/AI-for-Good-Tutorial-2026) -> introduces embedding workflows for Earth Observation using TerraTorch and NeuCo-Bench

- 🟡 [GeoPool](https://github.com/isaaccorley/geopool) -> From Pixels to Patches — Pooling Strategies for Earth Embeddings · *Specify the spatial partition, pooling options and dependency versions behind the comparison.*

- 🟡 [TerraCodec](https://github.com/IBM/TerraCodec) -> a family of pretrained neural compression models for optical Sentinel-2 Earth Observation imagery · *Match the pretrained codec variant and compression setting to the evaluation scenes used for PSNR.*

- [RS-Embed](https://github.com/cybergis/rs-embed) -> A single line of code to get embeddings from Any Remote Sensing Foundation Model (RSFM) for Any Place and Any Time

- 🟡 [SatelliteBench](https://github.com/mitcriticaldatacolombia/SatelliteBench) -> a data fusion framework that combines satellite images and tabular data for dengue prediction and socioeconomic analysis · *Match the temporal alignment and held-out targets to a particular fusion result.*

- [deltabit](https://github.com/calebrob6/deltabit) -> An interactive change-detection workbench for satellite imagery using  AlphaEarth Foundations (AEF) embeddings, with blog post: [Compressing Earth Embeddings, pt. 3 – DeltaBit](https://geospatialml.com/posts/change-detection/)

- 🟡 [Beta-Earth](https://github.com/asterisk-labs/beta-earth) -> Embedding Sentinel-2 and Sentinel-1 with a Little Help of AlphaEarth. · *Match the IO-LULC probe and test tiles to the reported embedding accuracy.*

- 🟢 [alphaearth-cropland-maine](https://github.com/Black-Lights/alphaearth-cropland-maine) -> code for MSc thesis: Binary Cropland Classification from AlphaEarth Embeddings: A Geospatial Foundation Model Approach for Maine, USA · *Maine AlphaEarth cross-year transfer.*

- 🟡 [MIND](https://github.com/taylor-geospatial/mind) -> code for paper: MIND the Gap: A Geographic Implicit Neural Representation with Adjustable Spatial Scale · *Identify the benchmark subset used to compare the downloaded model.*

- 🟡 [surfaceWaterMappingGlobal](https://github.com/Rohit18/surfaceWaterMappingGlobal) -> code for paper: Extending Dynamic World Surface Water Mapping to Sentinel-1 with AlphaEarth Embeddings · *The width and seed ablations require rebuilding checkpoints from upstream rasters.*

- [CORSA-Major TOM on Terrascope](https://github.com/VITO-RS-CORSA/Terrascope-MajorTom) -> notebooks for accessing and using compressed CORSA representations of Sentinel-2 Major TOM patches for reconstruction, visualization, and downstream land-cover classification
- 🟡 [GeoSAE](https://github.com/EarthyScience/geosae) -> sparse autoencoders for interpreting Earth observation embeddings. · *Identify the original MajorTOM IDs or regional sample for the compared features.*

#
## Anomaly detection
Anomaly detection refers to the process of identifying unusual patterns or outliers in satellite or aerial images that do not conform to expected norms. This is crucial in applications such as environmental monitoring, defense surveillance, and urban planning. Machine learning algorithms, particularly unsupervised learning methods, are used to analyze vast amounts of remote sensing data efficiently. These algorithms learn the typical patterns and variations in the data, allowing them to flag anomalies such as unexpected land cover changes, illegal deforestation, or unusual maritime activities. The detection of these anomalies can provide valuable insights for timely decision-making and intervention in various fields.

- 🟢 [marine-anomaly-detection](https://github.com/lucamarini22/marine-anomaly-detection) -> Semantic segmentation of marine anomalies using semi-supervised learning (FixMatch for semantic segmentation) on Sentinel-2 multispectral images · *MARIDA anomaly segmentation.*

- 🟡 [TDD](https://github.com/Jingtao-Li-CVer/TDD) -> One-Step Detection Paradigm for Hyperspectral Anomaly Detection via Spectral Deviation Relationship Learning · *Match each inference config and patch stitching strategy to its pixel-level evaluation.*

- 🟡 [anomaly-detection-in-SAR-imagery](https://github.com/iamyadavabhishek/anomaly-detection-in-SAR-imagery) -> identify an unknown ship in docks using keras & retinanet · *Identify the SAR anomaly annotations and RetinaNet evaluation threshold.*

- 🔴 [pub-ffi-gan](https://github.com/awweide/pub-ffi-gan) -> Applying generative adversarial networks for anomaly detection in hyperspectral remote sensing imagery · *The authors explicitly state that the study dataset is unpublished.*

- [How Airbus Detects Anomalies in ISS Telemetry Data Using TFX](https://blog.tensorflow.org/2020/04/how-airbus-detects-anomalies-iss-telemetry-data-tfx.html) -> uses an autoencoder

- 🟡 [AgriSen-COG](https://github.com/tselea/agrisen-cog) -> a Multicountry, Multitemporal Large-Scale Sentinel-2 Benchmark Dataset for Crop Mapping: includes an anomaly detection preprocessing step · *Match the released weights to the country partitions and label encoding used for evaluation.*

- 🟢 [SITS-ExtremeEvents](https://github.com/hfangcat/SITS-ExtremeEvents) -> Leveraging Satellite Image Time Series for Accurate Extreme Event Detection · *SITS-Extreme-VAE on processed RaVAEn.*

- 🟡 [EBA Detector](https://github.com/WorldCereal/EBA_detector) -> code for paper: Embeddings-based Anomaly Detection for Cleaning Global Crop-Type Reference Datasets. Uses geospatial embeddings to identify anomalous or potentially mislabelled samples in crop-type and land-cover reference datasets. · *The exact reference embedding export and label mappings for the paper run still need matching.*

#
## Image retrieval

<p align="center">
  <img src="images/retrieval.png" width="550">
  <br>
  <b>Illustration of the remote sensing image retrieval process.</b>
</p>

Image retrieval is the task of retrieving images from a collection that are similar to a query image. Image retrieval plays a vital role in remote sensing by enabling the efficient and effective search for relevant images from large image archives, and by providing a way to quantify changes in the environment over time. [Image source](https://www.mdpi.com/2072-4292/12/2/219)

- 🟡 [Demo_AHCL_for_TGRS2022](https://github.com/weiweisong415/Demo_AHCL_for_TGRS2022) -> Asymmetric Hash Code Learning (AHCL) for remote sensing image retrieval · *Recover the WHU-RS split used for the demo comparison.*

- 🟡 [GaLR](https://github.com/xiaoyuan1996/GaLR) -> Remote Sensing Cross-Modal Text-Image Retrieval Based on Global and Local Information · *Confirm the fold definitions and graph settings used for retrieval.*

- [retrievalSystem](https://github.com/xiaoyuan1996/retrievalSystem) -> cross-modal image retrieval system

- 🟡 [AMFMN](https://github.com/xiaoyuan1996/AMFMN) -> Exploring a Fine-grained Multiscale Method for Cross-modal Remote Sensing Image Retrieval · *Confirm the RSITMD fold assignments used for retrieval scoring.*

- 🟡 [Active-Learning-for-Remote-Sensing-Image-Retrieval](https://github.com/flateon/Active-Learning-for-Remote-Sensing-Image-Retrieval) -> unofficial implementation of paper: A Novel Active Learning Method in Relevance Feedback for Content-Based Remote Sensing Image Retrieval · *Recover the initial labelled pool and acquisition sequence behind the accuracy curves.*

- 🟡 [CMIR-NET](https://github.com/ushasi/CMIR-NET-A-deep-learning-based-model-for-cross-modal-retrieval-in-remote-sensing) -> A deep learning based model for cross-modal retrieval in remote sensing · *Match pretraining and retrieval partitions to the exact query and gallery lists.*

- 🟡 [Deep-Hash-learning-for-Remote-Sensing-Image-Retrieval](https://github.com/smallsmallflypigtang/Deep-Hash-learning-for-Remote-Sensing-Image-Retrieval) -> Deep Hash Learning for Remote Sensing Image Retrieval · *Preserve the gallery/query IDs and dependencies for the selected UC Merced experiment.*

- 🟡 [MHCLN](https://github.com/MLEnthusiast/MHCLN) -> Deep Metric and Hash-Code Learning for Content-Based Retrieval of Remote Sensing Images · *Recreate the matching retrieval gallery, query selection and hash dimensions.*

- 🟡 [HydroViet_VOR](https://github.com/lannguyen0910/HydroViet_VOR) -> Object Retrieval in satellite images with Triplet Network · *Specify the query and gallery selection used for retrieval scoring.*

- 🟡 [Hoss-ReID](https://github.com/Alioth2000/Hoss-ReID) -> Cross-modal ship re-identification (optical + SAR): HOSS ReID dataset and TransOSS baseline method (ICCV 2025) · *Specify the ship identity assignments across training, query and gallery sets.*

- 🟡 [AMFMN](https://github.com/AICyberTeam/AMFMN) -> Exploring a Fine-Grained Multiscale Method for Cross-Modal Remote Sensing Image Retrieval · *Confirm the RSITMD fold assignments used for retrieval scoring.*

- 🟡 [remote-sensing-image-retrieval](https://github.com/IBM/remote-sensing-image-retrieval) -> Multi-Spectral Remote Sensing Image Retrieval using Geospatial Foundation Models (IBM Prithvi) · *Align the inference checkpoint and class prompts with the evaluation set.*

- 🟡 [Composed Image Retrieval for Remote Sensing](https://github.com/billpsomas/rscir) · *Confirm the retrieval queries and reference gallery used for evaluation.*

- 🟡 [CSMAE](https://github.com/jakhac/CSMAE) -> About · *Match the BigEarthNet-MM query and gallery lists to the retrieval result.*
Cross-Sensor Masked Autoencoder for Content Based Image Retrieval in Remote Sensing

#
## Image Captioning

<p align="center">
  <img src="images/captioned.png" width="600">
  <br>
  <b>Example captioned image.</b>
</p>

Image Captioning is the task of automatically generating a textual description of an image. In remote sensing, image captioning can be used to automatically generate captions for satellite or aerial images, which can be useful for a variety of purposes, such as image search and retrieval, data cataloging, and data dissemination. The generated captions can provide valuable information about the content of the images, including the location, the type of terrain or objects present, and the weather conditions, among others. This information can be used to quickly and easily understand the content of the images, without having to manually examine each image. [Image source](https://github.com/chan64/remote_sensing_image_captioning)

- [awesome-remote-image-captioning](https://github.com/iOPENCap/awesome-remote-image-captioning) -> a list of awesome remote sensing image captioning resources

- [awesome-vision-language-models-for-earth-observation](https://github.com/geoaigroup/awesome-vision-language-models-for-earth-observation)

- 🟡 [CapFormer](https://github.com/Junjue-Wang/CapFormer) -> Pure transformer for remote sensing image caption · *The executable demo needs the RSICD test list and caption metric settings for quantitative comparison.*

- 🟡 [remote_sensing_image_captioning](https://github.com/chan64/remote_sensing_image_captioning) -> Region Driven Remote Sensing Image Captioning · *Reconstruct the vocabulary preparation and compatible library versions before training.*

- 🟡 [Remote Sensing Image Captioning with Transformer and Multilabel Classification](https://github.com/hiteshK03/Remote-sensing-image-captioning-with-transformer-and-multilabel-classification) · *Map the packaged Karpathy IDs to the intended remote-sensing corpus before scoring.*

- 🟡 [Siamese-spatial-Graph-Convolution-Network](https://github.com/ushasi/Siamese-spatial-Graph-Convolution-Network) -> Siamese graph convolutional network for content based remote sensing image retrieval · *Recover the query and gallery partitions used for retrieval mAP.*

- 🟡 [MLAT](https://github.com/Chen-Yang-Liu/MLAT) -> Remote-Sensing Image Captioning Based on Multilayer Aggregated Transformer · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [WordSent](https://github.com/hw2hwei/WordSent) -> Word–Sentence Framework for Remote Sensing Image Captioning · *Match the image-caption partition and retrieval scoring protocol.*

- 🟡 [a-mask-guided-transformer-with-topic-token](https://github.com/Meditation0119/a-mask-guided-transformer-with-topic-token-for-remote-sensing-image-captioning) -> A Mask-Guided Transformer Network with Topic Token for Remote Sensing Image Captioning · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [Meta captioning](https://github.com/QiaoqiaoYang/MetaCaptioning) -> A meta learning based remote sensing image captioning framework · *The release flags the captioning configuration as forthcoming.*

- 🟡 [Transformer-for-image-captioning](https://github.com/RicRicci22/Transformer-for-image-captioning) -> a transformer for image captioning, trained on the UCM dataset · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [remote-sensing-image-caption](https://github.com/TalentBoy2333/remote-sensing-image-caption) -> image classification and image caption by PyTorch · *Identify the RSICD test captions, vocabulary and decoding settings used for BLEU.*

- 🟡 [CLIP-rsicd](https://github.com/arampacha/CLIP-rsicd) -> fine tuning CLIP on the [RSICD](https://github.com/201528014227051/RSICD_optimal) image captioning dataset, to enable querying large catalogues in natural language using 🤗. Also read [Why and How to Fine-tune CLIP](https://dienhoa.github.io/dhblog/posts/finetune_clip.html) · *Match the particular text/image partition and evaluation procedure to each released model.*

- 🟡 [Multispectral Image Caption Unification Using Diffusion and Cycle GAN Models](https://github.com/kursatkomurcu/Multispectral-Caption-Image-Unification-via-Diffusion-and-CycleGAN) · *Match the triplet sample and generated images to the captioning evaluation.*

#
## Visual Question Answering

Visual Question Answering (VQA) is the task of automatically answering a natural language question about an image. In remote sensing, VQA enables users to interact with the images and retrieve information using natural language questions. For example, a user could ask a VQA system questions such as "What is the type of land cover in this area?", "What is the dominant crop in this region?" or "What is the size of the city in this image?". The system would then analyze the image and generate an answer based on its understanding of the image content.

- 🟡 [lit4rsvqa](https://git.tu-berlin.de/rsim/lit4rsvqa) -> LiT-4-RSVQA: Lightweight Transformer-based Visual Question Answering in Remote Sensing · *Match the vision encoder initialisation to the target comparison.*

- 🟢 [EarthJev](https://github.com/CosmoIknosLab/EarthJev) -> answers typed land-cover questions about 12-band Sentinel-2 imagery with calibrated probabilities over the permitted options. Code for paper: EarthJev: Calibrated, Non-Generative Answers to Natural-Language Questions about Sentinel-2 Land Cover · *EarthJev CORINE question accuracy.*
- 🟡 [EarthJev (Dai et al.)](https://github.com/Da1daidaidai/EarthJev) -> visual question answering for ultra-high-resolution remote sensing imagery. [Paper](https://arxiv.org/abs/2611.10005). · *The five-question MME-RS demo is a subset. Confirm the full evaluation settings.*

#
## Mixed data learning
Mixed data learning is the process of learning from datasets that may contain an mix of images, textual and numeric data. Mixed data learning can help improve the accuracy of models by allowing them to learn from multiple sources at once and use more sophisticated methods to identify patterns and correlations.

- [Multi-Input Deep Neural Networks with PyTorch-Lightning - Combine Image and Tabular Data](https://rosenfelder.ai/multi-input-neural-network-pytorch/) -> excellent intro article using pytorch, not actually applied to satellite data but to real estate data, with [repo](https://github.com/MarkusRosen/pytorch_multi_input_example)

- [Joint Learning from Earth Observation and OpenStreetMap Data to Get Faster Better Semantic Maps](https://arxiv.org/abs/1705.06057) -> fusion based architectures and coarse-to-fine segmentation to include the OpenStreetMap layer into multispectral-based deep fully convolutional networks, arxiv paper

- [pyimagesearch article on mixed-data](https://www.pyimagesearch.com/2019/02/04/keras-multiple-inputs-and-mixed-data/)

- [pytorch-widedeep](https://github.com/jrzaurin/pytorch-widedeep) -> A flexible package for multimodal-deep-learning to combine tabular data with text and images using Wide and Deep models in Pytorch

- 🟡 [accidentRiskMap](https://github.com/songtaohe/accidentRiskMap) -> Inferring high-resolution traffic accident risk maps based on satellite imagery and GPS trajectories · *Match the training traces and held-out locations to the accident risk comparison.*

- [Sub-meter resolution canopy height map by Meta](https://research.facebook.com/blog/2023/4/every-tree-counts-large-scale-mapping-of-canopy-height-at-the-resolution-of-individual-trees/) -> Satellite Metadata combined with outputs from simple CNN to regress canopy height

- 🟡 [methane-emission-project](https://github.com/stlbnmaria/methane-emission-project) -> Classification CNNs was combined in an ensemble approach with traditional methods on tabular data · *The official submission score depends on competition evaluation.*

- 🟡 [AutoMergeNet](https://github.com/ADA-research/AutoMergeNet) -> a neural architecture search approach for automatic methane plume detection in TROPOMI images · *Match the search run and selected architecture to the reported comparison.*

- 🟡 [TabPFN-GSA](https://github.com/ruid7181/TabPFN-GSA) -> code for paper: Do foundation models work for geospatial tabular data? An investigation of TabPFN and a proposed enhancement based on geospatial sparse attention · *Record the downloaded model revision and spatial grid.*

#
## Few & zero shot learning
This is a class of techniques which attempt to make predictions for classes with few, one or even zero examples provided during training. In zero shot learning (ZSL) the model is assisted by the provision of auxiliary information which typically consists of descriptions/semantic attributes/word embeddings for both the seen and unseen classes at train time ([ref](https://learnopencv.com/zero-shot-learning-an-introduction/)). These approaches are particularly relevant to remote sensing, where there may be many examples of common classes, but few or even zero examples for other classes of interest.

- 🟡 [Aerial-SAM](https://github.com/geoaigroup/Aerial-SAM) -> Zero-Shot Refinement of Buildings’ Segmentation Models using SAM · *Confirm the evaluation image sample and prompts used for the SAM result.*

- 🟡 [FSODM](https://github.com/lixiang-ucas/FSODM) -> Few-shot Object Detection on Remote Sensing Images · *Identify the support examples and novel-class validation split.*

- [Few-Shot Classification of Aerial Scene Images via Meta-Learning](https://www.mdpi.com/2072-4292/13/1/108/htm) -> 2020 publication, a classification model that can quickly adapt to unseen categories using only a few labeled samples

- [Papers about Few-shot Learning / Meta-Learning on Remote Sensing](https://github.com/lx709/Few-shot-Learning-Meta-Learning-on-Remote-Sensing-Papers)

- 🟡 [SPNet](https://github.com/zoraup/SPNet) -> Siamese-Prototype Network for Few-Shot Remote Sensing Image Scene Classification · *Recover the class partitions and episode generation settings required by the training loop.*

- 🟡 [MDL4OW](https://github.com/sjliu68/MDL4OW) -> Few-Shot Hyperspectral Image Classification With Unknown Classes Using Multitask Deep Learning · *Identify the few-shot training draws used with the supplied unknown-class labels.*

- 🟢 [P-CNN](https://github.com/Ybowei/P-CNN) -> Prototype-CNN for Few-Shot Object Detection in Remote Sensing Images · *P-CNN first DIOR meta-learning split.*

- 🟡 [CIR-FSD-2022](https://github.com/Li-ZK/CIR-FSD-2022) -> Context Information Refinement for Few-Shot Object Detection in Remote Sensing Images · *The archived guide illustrates VOC. Confirm the DIOR base and novel class lists and few-shot draws.*

- 🟡 [IEEE_TNNLS_Gia-CFSL](https://github.com/YuxiangZhang-BIT/IEEE_TNNLS_Gia-CFSL) -> Graph Information Aggregation Cross-Domain Few-Shot Learning for Hyperspectral Image Classification · *Recover the few-shot support and query selections used for scoring.*

- 🟡 [TIP_2022_CMFSL](https://github.com/B-Xi/TIP_2022_CMFSL) -> Few-shot Learning with Class-Covariance Metric for Hyperspectral Image Classification · *Recover the few-shot support and query selections used for scoring.*

- 🟡 [sen12ms-human-few-shot-classifier](https://github.com/MarcCoru/sen12ms-human-few-shot-classifier) -> Humans are poor few-shot classifiers for Sentinel-2 land cover · *Identify the participant responses and trial selection used by the accuracy analysis.*

- 🟡 [S3Net](https://github.com/ZhaohuiXue/S3Net) -> S3Net: Spectral–Spatial Siamese Network for Few-Shot Hyperspectral Image Classification · *Confirm the acquisition pairs and reference masks used for scoring.*

- 🟡 [SiameseNet-for-few-shot-Hyperspectral-Classification](https://github.com/jjwwczy/jjwwczy-SiameseNet-for-few-shot-Hyperspectral-Classification) -> 3DCSN:SiameseNet-for-few-shot-Hyperspectral-Classification · *Identify the support and query pixels generated for each reported trial.*

- 🟡 [MESSL](https://github.com/OMEGAFSL/MESSL) -> Multiform Ensemble Self-Supervised Learning for Few-Shot Remote Sensing Scene Classification · *Match the pretraining checkpoint to the downstream evaluation sample and protocol.*

- 🟢 [SCCNet](https://github.com/linhanwang/SCCNet) -> Self-Correlation and Cross-Correlation Learning for Few-Shot Remote Sensing Image Semantic Segmentation · *SCCNet iSAID fold zero.*

- 🟡 [OEM-Fewshot-Challenge](https://github.com/cliffbb/OEM-Fewshot-Challenge) -> OpenEarthMap Land Cover Mapping Few-Shot Challenge · *Confirm which novel-class examples form the few-shot support set.*
Generalized Few-shot Semantic Segmentation

- 🟡 [meteor](https://github.com/MarcCoru/meteor) -> a small deep learning meta-model with a single output · *Reproduce the episode selection and query membership for the target accuracy.*

- 🟡 [SegLand](https://github.com/LiZhuoHong/SegLand) -> Generalized Few-Shot Meets Remote Sensing: Discovering Novel Classes in Land Cover Mapping via Hybrid Semantic Segmentation Framework. 1st place in the OpenEarthMap Land Cover Mapping Few-Shot Challenge · *Official contest scoring and the choice of probability fusion affect the final result.*

- 🟡 [MCFA-Pytorch](https://github.com/masuqiang/MCFA-Pytorch) -> Multi-level Cross-modal Feature Alignment via Contrastive Learning towards Zero-shot Classification of Remote Sensing Image Scenes [paper](https://arxiv.org/abs/2306.06066) · *Recover the class sample indices used across the contrastive learning trials.*

- [LoRA-DiffusionDet](https://github.com/HichTala/LoRA-DiffusionDet) -> applies Low-Rank Adaptation to DiffusionDet for cross-domain few-shot aerial object detection. Code for paper: Analyzing the Impact of Low-Rank Adaptation for Cross-Domain Few-Shot Object Detection in Aerial Images

#
## Self-supervised, unsupervised & contrastive learning
Self-supervised, unsupervised & contrastive learning are all methods of machine learning that use unlabeled data to train algorithms. Self-supervised learning uses labeled data to create an artificial supervisor, while unsupervised learning uses only the data itself to identify patterns and similarities. Contrastive learning uses pairs of data points to learn representations of data, usually for classification tasks. Note that self-supervised approaches are commonly used in the training of so-called Foundational models, since they enable learning from large quantities of unlablleded data, tyipcally time series.

- [Seasonal Contrast: Unsupervised Pre-Training from Uncurated Remote Sensing Data](https://devblog.pytorchlightning.ai/seasonal-contrast-transferable-visual-representations-for-remote-sensing-73a17863ed07) -> Seasonal Contrast (SeCo) is an effective pipeline to leverage unlabeled data for in-domain pre-training of remote sensing representations. Models trained with SeCo achieve better performance than their ImageNet pre-trained counterparts and state-of-the-art self-supervised learning methods on multiple downstream tasks. [paper](https://arxiv.org/abs/2103.16607) and 🟡 [repo](https://github.com/ElementAI/seasonal-contrast) *(Match the seasonal pretraining sample to the comparison split)*

- [Tile2Vec: Unsupervised representation learning for spatially distributed data](https://ermongroup.github.io/blog/tile2vec/)

- 🟡 [Contrastive Sensor Fusion](https://github.com/descarteslabs/contrastive_sensor_fusion) -> Code implementing Contrastive Sensor Fusion, an approach for unsupervised learning of multi-sensor representations targeted at remote sensing imagery · *Match the pretraining checkpoint to the downstream evaluation sample and protocol.*

- [hyperspectral-autoencoders](https://github.com/lloydwindrim/hyperspectral-autoencoders) -> Tools for training and using unsupervised autoencoders and supervised deep learning classifiers for hyperspectral data, built on tensorflow. Autoencoders are unsupervised neural networks that are useful for a range of applications such as unsupervised feature learning and dimensionality reduction.

- 🟡 [MARTA GANs: Unsupervised Representation Learning for Remote Sensing Image Classification](https://github.com/BUPTLdy/MARTA-GAN) · *Recover the exact GAN training schedule for the reported representation comparison.*

- [A generalizable and accessible approach to machine learning with global satellite imagery](https://www.nature.com/articles/s41467-021-24638-z) nature publication -> MOSAIKS is designed to solve an unlimited number of tasks at planet-scale quickly using feature vectors, 🔴 [with repo](https://github.com/Global-Policy-Lab/mosaiks-paper) *(The DHS inputs for supplementary Figure 16 require permission)*. Also see [mosaiks-api](https://github.com/calebrob6/mosaiks-api)

- 🟡 [contrastive-satellite](https://github.com/hakeemtfrank/contrastive-satellite) -> Using contrastive learning to create embeddings from optical EuroSAT Satellite-2 imagery · *Match the embedding checkpoint and held-out EuroSAT labels to the downstream comparison.*

- 🟡 [Self-Supervised Learning of Remote Sensing Scene Representations Using Contrastive Multiview Coding](https://github.com/vladan-stojnic/CMC-RSSR) · *Match the pretraining checkpoint to the downstream evaluation sample and protocol.*

- [Self-Supervised-Learner by spaceml-org](https://github.com/spaceml-org/Self-Supervised-Learner) -> train a classifier with fewer labeled examples needed using self-supervised learning, example applied to UC Merced land use dataset

- 🟡 [deepsentinel](https://github.com/Lkruitwagen/deepsentinel) -> a sentinel-1 and -2 self-supervised sensor fusion model for general purpose semantic embedding · *Establish access and the exact acquisition snapshot behind the data loader.*

- 🟡 [contrastive_SSL_ship_detection](https://github.com/alina2204/contrastive_SSL_ship_detection) -> Contrastive self supervised learning for ship detection in Sentinel 2 images · *Match the patch validation fraction and selected pretext checkpoint to the downstream run.*

- 🟡 [geography-aware-ssl](https://github.com/sustainlab-group/geography-aware-ssl) -> uses spatially aligned images over time to construct temporal positive pairs in contrastive learning and geo-location to design pre-text tasks · *Recreate the exact geographic cluster assignments behind the downstream transfer comparison.*

- [CNN-Supervised Classification](https://github.com/geojames/CNN-Supervised-Classification) -> Python code for self-supervised classification of remotely sensed imagery - part of the Deep Riverscapes project

- [clustimage](https://github.com/erdogant/clustimage) -> a python package for unsupervised clustering of images

- [LandSurfaceClustering](https://github.com/lhalloran/LandSurfaceClustering) -> Land surface classification using remote sensing data with unsupervised machine learning (k-means)

- [K-Means Clustering for Surface Segmentation of Satellite Images](https://medium.com/@maxfieldeland/k-means-clustering-for-surface-segmentation-of-satellite-images-ad1902791ebf)

- [Sentinel-2 satellite imagery for crop classification using unsupervised clustering](https://medium.com/devseed/sentinel-2-satellite-imagery-for-crop-classification-part-2-47db3745eb49) -> label groups of pixels based on temporal trends of their NDVI values

- 🟡 [TheColorOutOfSpace](https://github.com/stevinc/TheColorOutOfSpace) -> The color out of space: learning self-supervised representations for Earth Observation imagery, using the BigEarthNet dataset · *Match the reference annotations and evaluation split to the chosen model.*

- 🟡 [Semantic segmentation of SAR images using a self supervised technique](https://github.com/cattale93/pytorch_self_supervised_learning) · *Match the self-supervised checkpoint to the downstream split.*

- 🟢 [STEGO](https://github.com/mhamilton723/STEGO) -> Unsupervised Semantic Segmentation by Distilling Feature Correspondences, with [paper](https://arxiv.org/abs/2203.08414) · *STEGO Potsdam released-model evaluation.*

- 🟡 [Unsupervised Segmentation of Hyperspectral Remote Sensing Images with Superpixels](https://github.com/mpBarbato/Unsupervised-Segmentation-of-Hyperspectral-Remote-Sensing-Images-with-Superpixels) · *Identify the sampling and trial aggregation used for the adjusted Rand index.*

- 🟡 [SoundingEarth](https://github.com/khdlr/SoundingEarth) -> Self-supervised Audiovisual Representation Learning for Remote Sensing Data, uses the SoundingEarth [Dataset](https://zenodo.org/record/5600379#.Yom4W5PMK3I) · *Match the audio and satellite pairs to the downstream evaluation sample.*

- 🟡 [singleSceneSemSegTgrs2022](https://github.com/sudipansaha/singleSceneSemSegTgrs2022) -> Unsupervised Single-Scene Semantic Segmentation for Earth Observation · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [SSLRemoteSensing](https://github.com/flyakon/SSLRemoteSensing) -> Semantic Segmentation of Remote Sensing Images With Self-Supervised Multitask Representation Learning · *Match the pretraining checkpoint to the downstream evaluation sample and protocol.*

- 🟡 [CBT](https://github.com/VMarsocci/CBT) -> Continual Barlow Twins: continual self-supervised learning for remote sensing semantic segmentation · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [Unsupervised Satellite Image Classification based on Partial Adversarial Domain Adaptation](https://github.com/lwpyh/Unsupervised-Satellite-Image-Classfication-based-on-Partial-Domain-Adaptation) -> Code for course project · *Confirm the labelled sample and held-out scene IDs used to calculate accuracy.*

- 🟡 [T2FTS](https://github.com/wdzhao123/T2FTS) -> Teaching Teachers First and Then Student: Hierarchical Distillation to Improve Long-Tailed Object Recognition in Aerial Images · *Recover the selected settings and checkpoints for all three teachers before training the student.*

- 🟡 [SSLTransformerRS](https://github.com/HSG-AIML/SSLTransformerRS) -> Self-supervised Vision Transformers for Land-cover Segmentation and · *Pair the specific pretraining checkpoint with the correct linear or fine-tuning protocol.*
  Classification

- 🟡 [DINO-MM](https://github.com/zhu-xlab/DINO-MM) -> Self-supervised Vision Transformers for Joint SAR-optical Representation Learning · *Match the pretrained encoder and downstream task split to the quoted score.*

- 🟡 [SSL4EO-S12](https://github.com/zhu-xlab/SSL4EO-S12) -> a large-scale dataset for self-supervised learning in Earth observation · *Match the specific partition and downstream protocol to the pretrained checkpoint before comparing scores.*

- 🟡 [SSL4EO-Review](https://github.com/zhu-xlab/SSL4EO-Review) -> Self-supervised Learning in Remote Sensing: A Review · *Match the pretraining subset and downstream evaluation protocol to the comparison.*

- 🟡 [transfer_learning_cspt](https://github.com/ZhAnGToNG1/transfer_learning_cspt) -> Consecutive Pretraining: A Knowledge Transfer Learning Strategy with Relevant Unlabeled Data for Remote Sensing Domain · *Confirm whether the downstream comparison uses external test scoring.*

- 🟡 [OTL](https://github.com/qlilx/OTL) -> Clustering-Based Representation Learning through Output Translation and Its Application to Remote-Sensing Images · *Match the transfer checkpoint and the target labels to the reported result.*

- 🟡 [Push-and-Pull-Network](https://github.com/WindVChen/Push-and-Pull-Network) -> Contrastive Learning for Fine-grained Ship Classification in Remote Sensing Images · *Match the training settings and evaluation split to the selected comparison.*

- 🟡 [vissl_experiments](https://github.com/lewfish/ssl/tree/main/vissl_experiments) -> Self-supervised Learning using Facebook [VISSL](https://github.com/facebookresearch/vissl) on the RESISC-45 satellite imagery classification dataset · *The splits and checkpoints refer to project-specific S3 paths.*

- 🟡 [MS2A-Net](https://github.com/Kasra2020/MS2A-Net) -> MS 2 A-Net: Multi-scale spectral-spatial association network for hyperspectral image clustering · *Confirm which scene, labelled pixels and trial aggregation correspond to the reported clustering result.*

- 🟡 [UDA_for_RS](https://github.com/Levantespot/UDA_for_RS) -> Unsupervised Domain Adaptation for Remote Sensing Semantic Segmentation with Transformer · *Confirm which source and target annotation lists were used for the adaptation comparison.*

- 🟡 [pytorch-ssl-building_extract](https://github.com/Chendeyue/pytorch-ssl-building_extract) -> Research on Self-Supervised Building Information Extraction with High-Resolution Remote Sensing Images for Photovoltaic Potential Evaluation · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [self-rare-wildlife](https://github.com/xcvil/self-rare-wildlife) -> Self-Supervised Pretraining and Controlled Augmentation Improve Rare Wildlife Recognition in UAV Images · *Match the pretraining checkpoint to the downstream evaluation sample and protocol.*

- 🟡 [SatMAE](https://github.com/sustainlab-group/SatMAE) -> SatMAE: Pre-training Transformers for Temporal and Multi-Spectral Satellite Imagery · *Match the fMoW checkpoint and test-time augmentation choice to the paper score.*

- 🟡 [FireCLR-Wildfires](https://github.com/spaceml-org/FireCLR-Wildfires) -> Unsupervised Wildfire Change Detection based on Contrastive Learning · *Match the held-out fires and acquisition dates to the selected encoder.*

- 🟡 [FALSE](https://github.com/GeoX-Lab/FALSE) -> False Negative Samples Aware Contrastive Learning for Semantic Segmentation of High-Resolution Remote Sensing Image · *Identify the view split used for the distributed evaluation.*

- 🔴 [MATTER](https://github.com/periakiva/MATTER) -> Self-Supervised Material and Texture Representation Learning for Remote Sensing Tasks · *The release provides encoder modules and data downloads but omits the self-supervised training and OSCD scoring pipeline.*

- 🟡 [FGMAE](https://github.com/zhu-xlab/FGMAE) -> Feature guided masked Autoencoder for self-supervised learning in remote sensing · *Match the pretrained encoder and downstream task split to the quoted score.*

- 🟡 [GFM](https://github.com/mmendiet/GFM) -> Towards Geospatial Foundation Models via Continual Pretraining · *Recover the exact data snapshot and transfer checkpoint used by the accuracy evaluator.*

- 🟡 [SatViT](https://github.com/antofuller/SatViT) -> self-supervised training of multispectral optical and SAR vision transformers · *Identify the ascending-orbit subset and downstream evaluation protocol.*

- 🟡 [SITS-MoCo](https://github.com/YXu556/SITS-MoCo) -> Self-supervised pre-training for large-scale crop mapping using Sentinel-2 time series · *Reconstruct the Sentinel-2 time windows and downstream sample lists.*

- 🟡 [DINO-MC](https://github.com/WennyXY/DINO-MC) -> DINO-MC: Self-supervised Contrastive Learning for Remote Sensing Imagery with Multi-sized Local Crops · *Match the DINO pretraining crop settings to the reported downstream score.*

- 🟡 [official-CMID](https://github.com/NJU-LHRS/official-CMID) -> A Unified Self-Supervised Learning Framework for Remote Sensing Image Understanding [paper](https://arxiv.org/abs/2304.09670) · *Match the UCM training proportion and checkpoint to a particular result.*

- 🟡 [Domain-Adaptable-Self-Supervised-Representation-Learning-on-Remote-Sensing-Satellite-Imagery](https://github.com/muskaan712/Domain-Adaptable-Self-Supervised-Representation-Learning-on-Remote-Sensing-Satellite-Imagery) -> Domain Adaptable Self-supervised Representation Learning on Remote Sensing Satellite Imagery · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [PLRDiff](https://github.com/earth-insights/PLRDiff) -> Unsupervised Hyperspectral Pansharpening via Low-rank Diffusion Model (Information Fusion 2024) · *Match the synthetic degradation settings and reference scenes to the PSNR comparison.*

- 🟡 [RSOS_I2I](https://github.com/Sarmadfismael/RSOS_I2I) -> Unsupervised Domain Adaptation for the Semantic Segmentation of Remote Sensing Images via One-Shot Image-to-Image Translation · *Match the Potsdam translation outputs to the reference tiles for scoring.*

- [aws-smsl-geospatial-analysis-deforestation](https://github.com/aws-samples/aws-smsl-geospatial-analysis-deforestation) -> Detecting deforestation using unsupervised K-means clustering on Sentinel-2 satellite imagery and SageMaker Studio Lab(SMSL) [Sagemaker notebook](https://studiolab.sagemaker.aws/import/github.com/aws-samples/aws-smsl-geospatial-analysis-deforestation/blob/main/geospatial_analysis_deforestation.ipynb)

- 🟡 [dinov2-remote-sensing](https://github.com/chagmgang/dinov2-remote-sensing) -> Pytorch implementation and pretrained models for DINO v2 in remote sensing. · *Match the DINOv2 checkpoint and image preprocessing to the downstream comparison.*

- [K-Means GeoCentroids for DinoV2](https://github.com/aliaksandr960/dinov2_geocentroids_southamerica)

- 🟡 [UnigeoCLIP](https://github.com/gastruc/unigeoclip) -> a large-scale multimodal remote sensing dataset for semantically grounded foundation modeling. It contains approximately 2.5 million spatially aligned samples spanning optical imagery, SAR, elevation, canopy height, land-cover products, and geographic metadata, paired with semantically grounded captions generated through an agentic captioning framework. · *Match the separate scaling-geoloc implementation to the published data and encoder settings.*

- 🟡 [DINOSAR](https://github.com/kenanking/DINOSAR) -> DINO-style self-supervised SAR pretraining with content-aware multi-crop view construction on UniSAR-7M. Paper: DINOSAR: Large-Scale SAR Self-Supervised Pretraining with Content-Aware View Construction · *Match the aspect-angle split to the reported run.*

- 🟡 [ALISE](https://github.com/irisdum/alise) -> self-supervised encoder for irregular and unaligned ten-band Sentinel-2 image time series, distributed with ONNX inference support. Paper: Paving the way toward foundation model for irregular and unaligned satellite image time series · *Specify the pretraining checkpoint used across the downstream folds.*

- 🟢 [GeoSelect](https://github.com/gastruc/GeoSelect) -> code for paper: Less Is More: Semantic Curation of Earth Observation Data for Self-Supervised Learning. Uses embeddings to select diverse pretraining subsets and provides Major-TOM selection lists. · *GeoSelect Sentinel-1 transfer.*

#
## Weakly & semi-supervised learning

Weakly & semi-supervised learning are two methods of machine learning that use both labeled and unlabeled data for training. Weakly supervised learning uses weakly labeled data, which may be incomplete or inaccurate, while semi-supervised learning uses both labeled and unlabeled data. Weakly supervised learning is typically used in situations where labeled data is scarce and unlabeled data is abundant. Semi-supervised learning is typically used in situations where labeled data is abundant but also contains some noise or errors. Both techniques can be used to improve the accuracy of machine learning models by making use of additional data sources.

- 🟡 [MARE](https://github.com/VMarsocci/MARE) -> self-supervised Multi-Attention REsu-net for semantic segmentation in remote sensing · *Identify the exact downstream holdout and final evaluation checkpoint.*

- 🟡 [SSGF-for-HRRS-scene-classification](https://github.com/weihancug/SSGF-for-HRRS-scene-classification) -> A semi-supervised generative framework with deep learning features for high-resolution remote sensing image scene classification · *Confirm the scikit-learn version and dependencies used for training.*

- 🟡 [SFGAN](https://github.com/MLEnthusiast/SFGAN) -> Semantic-Fusion Gans for Semi-Supervised Satellite Image Classification · *Match the sampled images, classifier weights and generated batch count to the comparison.*

- 🟡 [SSDAN](https://github.com/alhichri/SSDAN) -> Multi-Source Semi-Supervised Domain Adaptation Network for Remote Sensing Scene Classification · *Map the downloaded domains and sample lists to the test loader for the chosen transfer direction.*

- 🟡 [HR-S2DML](https://github.com/jiankang1991/HR-S2DML) -> High-Rankness Regularized Semi-Supervised Deep Metric Learning for Remote Sensing Imagery · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [Semantic Segmentation of Satellite Images Using Point Supervision](https://github.com/KambachJannis/MasterThesis) · *Confirm the PyTorch version and dependencies used for training.*

- 🟢 [fcd](https://github.com/jnyborg/fcd) -> Fixed-Point GAN for Cloud Detection. A weakly-supervised approach, training with only image-level labels · *Fixed-point GAN Landsat-8 Biome.*

- 🟡 [weak-segmentation](https://github.com/LendelTheGreat/weak-segmentation) -> Weakly supervised semantic segmentation for aerial images in pytorch · *Confirm the weak label construction and full-label test partition.*

- 🟡 [TNNLS_2022_X-GPN](https://github.com/B-Xi/TNNLS_2022_X-GPN) -> Semisupervised Cross-scale Graph Prototypical Network for Hyperspectral Image Classification · *Recover the labelled pixel indices for the hyperspectral comparison.*

- 🟡 [weakly_supervised](https://github.com/LobellLab/weakly_supervised) -> Weakly Supervised Deep Learning for Segmentation of Remote Sensing Imagery. Demonstrates that segmentation can be performed using small datasets comprised of pixel or image labels · *Reconstruct the masking protocol and independent evaluation labels.*

- 🟡 [wan](https://github.com/engrjavediqbal/wan) -> Weakly-Supervised Domain Adaptation for Built-up Region Segmentation in Aerial and Satellite Imagery · *Confirm the Rwanda target sample used in the adaptation comparison.*

- 🟡 [sourcerer](https://github.com/benjaminmlucas/sourcerer) -> A Bayesian-inspired deep learning method for semi-supervised domain adaptation designed for land cover mapping from satellite image time series (SITS) · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [MSMatch](https://github.com/gomezzz/MSMatch) -> Semi-Supervised Multispectral Scene Classification with Few Labels. Includes code to work with both the RGB and the multispectral (MS) versions of EuroSAT dataset and the UC Merced Land Use (UCM) dataset · *Match the labelled EuroSAT subset and random seed to the reported run.*

- 🟡 [Flood Segmentation on Sentinel-1 SAR Imagery with Semi-Supervised Learning](https://github.com/sidgan/ETCI-2021-Competition-on-Flood-Detection) · *The official test result relies on the competition scorer.*

- [Semi-supervised learning in satellite image classification](https://medium.com/sentinel-hub/semi-supervised-learning-in-satellite-image-classification-e0874a76fc61) -> experimenting with MixMatch and the EuroSAT data set

- 🟡 [ScRoadExtractor](https://github.com/weiyao1996/ScRoadExtractor) -> Scribble-based Weakly Supervised Deep Learning for Road Surface Extraction from Remote Sensing Images · *Confirm the exact scribble annotations and split before reproducing training.*

- 🟡 [ICSS](https://github.com/alteia-ai/ICSS) -> Weakly-supervised continual learning for class-incremental segmentation · *Match the prepared labels and evaluation list to the selected training stage.*

- 🟡 [es-CP](https://github.com/majidseydgar/Res-CP) -> Semi-Supervised Hyperspectral Image Classification Using a Probabilistic Pseudo-Label Generation Framework · *Recover the initial labelled pixels and repeated-run protocol for the reported accuracy.*

- 🟡 [Flood_Mapping_SSL](https://github.com/YJ-He/Flood_Mapping_SSL) -> Enhancement of Urban Floodwater Mapping From Aerial Imagery With Dense Shadows via Semisupervised Learning · *Reconstruct the labelled and unlabelled training lists for the reported supervision level.*

- 🟡 [MS4D-Net-Building-Damage-Assessment](https://github.com/YJ-He/MS4D-Net-Building-Damage-Assessment) -> MS4D-Net: Multitask-Based Semi-Supervised Semantic Segmentation Framework with Perturbed Dual Mean Teachers for Building Damage Assessment from High-Resolution Remote Sensing Imagery · *Identify the building damage test split used after training.*

- 🟡 [SAHARA](https://github.com/giu-guarino/SAHARA) -> Heterogeneous Semi-Supervised Transfer Learning with Adversarial Adaptation and Dynamic Pseudo-Labeling · *Specify the split number and normalisation used for weighted F1.*

- 🟢 [VCNet](https://github.com/Tusaifei/VCNet) -> a weakly supervised end-to-end deep-learning network for large-scale HR land-cover mapping. Introduces the 0.5 m/pixel Tokyo Dataset. · *VCNet Chesapeake.*

- 🟡 [School Detection](https://github.com/zakarya-elmimouni/School_Detection) -> Label-Efficient School Detection from Aerial Imagery via Weakly Supervised Pretraining and Fine-Tuning. · *The manual outlier filtering and box preparation need a fixed retained-image list.*

#
## Active learning

Supervised deep learning techniques typically require a huge number of annotated/labelled examples to provide a training dataset. However labelling at scale take significant time, expertise and resources. Active learning techniques aim to reduce the total amount of annotation that needs to be performed by selecting the most useful images to label from a large pool of unlabelled images, thus reducing the time to generate useful training datasets. These processes may be referred to as [Human-in-the-Loop Machine Learning](https://medium.com/pytorch/https-medium-com-robert-munro-active-learning-with-pytorch-2f3ee8ebec)

- [Active learning for object detection in high-resolution satellite images](https://arxiv.org/abs/2101.02480)

- [AIDE V2 - Tools for detecting wildlife in aerial images using active learning](https://github.com/microsoft/aerial_wildlife_detection)

- [AstronomicAL](https://github.com/grant-m-s/AstronomicAL) -> An interactive dashboard for visualisation, integration and classification of data using Active Learning

- [Active-Labeler by spaceml-org](https://github.com/spaceml-org/Active-Labeler) -> a CLI Tool that facilitates labeling datasets with just a SINGLE line of code

- [Labelling platform for Mapping Africa active learning project](https://github.com/agroimpacts/labeller)

- 🔴 [ChangeDetectionProject](https://github.com/previtus/ChangeDetectionProject) -> Trying out Active Learning in with deep CNNs for Change detection on remote sensing data · *The guide says the original Swisstopo dataset is unavailable publicly.*

- 🟡 [ALS4GAN](https://github.com/immuno121/ALS4GAN) -> Active Learning for Improved Semi Supervised Semantic Segmentation in Satellite Images · *The training and automatic evaluation tools require the original starting labels and per-round acquisition sequence.*

- 🟡 [Active-Learning-for-Remote-Sensing-Image-Retrieval](https://github.com/flateon/Active-Learning-for-Remote-Sensing-Image-Retrieval) -> unofficial implementation of paper: A Novel Active Learning Method in Relevance Feedback for Content-Based Remote Sensing Image Retrieval · *Recover the initial labelled pool and acquisition sequence behind the accuracy curves.*

- 🟡 [DIAL](https://github.com/alteia-ai/DIAL) -> DIAL: Deep Interactive and Active Learning for Semantic Segmentation in Remote Sensing · *Match the prepared labels and evaluation list to the selected training stage.*

- 🟡 [whales](https://github.com/microsoft/whales) -> An active learning pipeline for identifying whales in high-resolution satellite imagery, by Microsoft · *Recover the survey sample and held-out animal annotations.*

- [AL4EO](https://github.com/Romain3Ch216/AL4EO) -> a QGIS plug-in to run Active Learning techniques on Earth observation data

- [AL4FM](https://github.com/mburges-cvl/ICCV_AL4FM) -> Active Learning Meets Foundation Models: a real-time, SAM-assisted annotation framework for object detection in remote sensing imagery

- 🔴 [ALFICC](https://github.com/mrp2106/ALFICC) -> Code and datasets for the Master's dissertation: Active Learning for Improved Landcover Classification. Uses active learning and Sentinel-2 data to map cashew orchards in Guinea-Bissau and Guinea. · *The initial classifier used proprietary RSeT training data.*

#
## Federated learning

Federated learning is an approach to distributed machine learning where a central processor coordinates the training of an individual model in each of its clients. It is a type of distributed ML which means that the data is distributed among different devices or locations and the model is trained on all of them. The central processor aggregates the model updates from all the clients and then sends the global model parameters back to the clients. This is done to protect the privacy of data, as the data remains on the local device and only the global model parameters are shared with the central processor. This technique can be used to train models with large datasets that cannot be stored in a single device, as well as to enable certain privacy-preserving applications.

- 🟡 [Federated-Learning-for-Remote-Sensing](https://github.com/anandcu3/Federated-Learning-for-Remote-Sensing) ->  implementation of three Federated Learning models · *Reconstruct the client partitions and evaluation aggregation used for federated learning.*

- 🟡 [Semantic-Segmentation-UNet-Federated](https://github.com/PratikGarai/Semantic-Segmentation-UNet-Federated) -> FedUKD: Federated UNet Model with Knowledge Distillation for Land Use Classification from Satellite and Street Views · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [MM-FL](https://git.tu-berlin.de/rsim/MM-FL) -> Learning Across Decentralized Multi-Modal Remote Sensing Archives with Federated Learning · *Confirm the per-client partition and evaluation protocol.*

- 🟡 [multi-modal-fl](https://git.tu-berlin.de/rsim/multi-modal-fl) -> A Multi-Modal Federated Learning Framework for Remote Sensing Image Classification · *The guide describes training arguments and the main entry point. Check the client assignments and scoring settings.*

#
## Adversarial ML

Efforts to detect falsified images & deepfakes

- 🟡 [UAE-RS](https://github.com/YonghaoXu/UAE-RS) -> dataset that provides black-box adversarial samples in the remote sensing field · *Dataset use is academic.*

- 🟡 [PSGAN](https://github.com/xuxiangsun/PSGAN) -> Perturbation Seeking Generative Adversarial Networks: A Defense Framework for Remote Sensing Image Scene Classification · *Confirm which backbone checkpoint supports the reported target evaluation.*

- 🟡 [SACNet](https://github.com/YonghaoXu/SACNet) -> Self-Attention Context Network: Addressing the Threat of Adversarial Attacks for Hyperspectral Image Classification · *The exact sampled training pixels or repeated-sampling protocol need confirmation.*

#
## Image registration

Image registration is the process of registering one or more images onto another (typically well georeferenced) image. Traditionally this is performed manually by identifying control points (tie-points) in the images, for example using QGIS. This section lists approaches which mostly aim to automate this manual process. There is some overlap with the data fusion section but the distinction I make is that image registration is performed as a prerequisite to downstream processes which will use the registered data as an input.

- [Wikipedia article on registration](https://en.wikipedia.org/wiki/Image_registration) -> register for change detection or [image stitching](https://mono.software/2018/03/14/Image-stitching/)

- [Phase correlation](https://en.wikipedia.org/wiki/Phase_correlation) is used to estimate the XY translation between two images with sub-pixel accuracy. Can be used for accurate registration of low resolution imagery onto high resolution imagery, or to register a [sub-image on a full image](https://www.mathworks.com/help/images/registering-an-image-using-normalized-cross-correlation.html) -> Unlike many spatial-domain algorithms, the phase correlation method is resilient to noise, occlusions, and other defects. With [additional pre-processing](https://scikit-image.org/docs/dev/auto_examples/registration/plot_register_rotation.html) image rotation and scale changes can also be calculated.

- [How to Co-Register Temporal Stacks of Satellite Images](https://medium.com/sentinel-hub/how-to-co-register-temporal-stacks-of-satellite-images-5167713b3e0b)

- [image-matching-models](https://github.com/gmberton/image-matching-models) ->  easily try 23 different image matching methods

- [ImageRegistration](https://github.com/jandremarais/ImageRegistration) -> Interview assignment for multimodal image registration using SIFT

- [imreg_dft](https://github.com/matejak/imreg_dft) -> Image registration using discrete Fourier transform. Given two images it can calculate the difference between scale, rotation and position of imaged features.

- [SubpixelAlignment](https://github.com/vldkhramtsov/SubpixelAlignment) -> Implementation of tiff image alignment through phase correlation for pixel- and subpixel-bias

- 🟡 [Siamese_ShiftNet](https://github.com/simon-donike/Siamese_ShiftNet) -> NN predicting spatial coregistration shift of remote sensing imagery. Adapted from HighRes-net · *Identify the displacement distribution and reference pairs used for error measurement.*

- [ImageCoregistration](https://github.com/ily-R/ImageCoregistration) -> Image registration with openCV using sift and RANSAC

- 🟡 [mapalignment](https://github.com/Lydorn/mapalignment) -> Aligning and Updating Cadaster Maps with Remote Sensing Images · *Match the alignment perturbations and overlap threshold to the IoU comparison.*

- 🟡 [CVPR21-Deep-Lucas-Kanade-Homography](https://github.com/placeforyiming/CVPR21-Deep-Lucas-Kanade-Homography) -> deep learning pipeline to accurately align challenging multimodality images. The method is based on traditional Lucas-Kanade algorithm with feature maps extracted by deep neural networks. · *Identify the matching pairs and geometric error threshold used for scoring.*

- [eolearn](https://eo-learn.readthedocs.io/en/latest/_modules/eolearn/coregistration/coregistration.html) implements phase correlation, feature matching and [ECC](https://learnopencv.com/image-alignment-ecc-in-opencv-c-python/)

- [Reprojecting the Perseverance landing footage onto satellite imagery](https://matthewearl.github.io/2021/03/06/mars2020-reproject/)

- Kornia provides [image registration](https://kornia.readthedocs.io/en/latest/applications/image_registration.html)

- 🟡 [LoFTR](https://github.com/zju3dv/LoFTR) -> Detector-Free Local Feature Matching with Transformers. Good performance matching satellite image pairs, tryout the web demo on your data · *Confirm equivalent preprocessing with the suggested MegaDepth replacement before comparing runs.*

- [image-to-db-registration](https://gitlab.orfeo-toolbox.org/remote_modules/image-to-db-registration) -> This remote module implements an algorithm for automated vector Database registration onto an Image. Implemented in the orfeo-toolbox

- 🟡 [MS_HLMO_registration](https://github.com/MrPingQi/MS_HLMO_registration) -> Multi-scale Histogram of Local Main Orientation for Remote Sensing Image Registration, with [paper](https://arxiv.org/abs/2204.00260) · *Identify the reference correspondences and outlier filtering settings used to score the matched images.*

- 🟡 [cnn-matching](https://github.com/lan-cz/cnn-matching) -> Deep learning algorithm for feature matching of cross modality remote sensing images · *Recover the reference matching pairs and error tolerance.*

- [Imatch-P](https://github.com/geoyee/Imatch-P) -> A demo using SuperGlue and SuperPoint to do the image matching task based PaddlePaddle

- 🟡 [NBR-Net](https://github.com/xuyingxiao/NBR-Net) -> A Non-rigid Bi-directional Registration Network for Multi-temporal Remote Sensing Images · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [MU-Net](https://github.com/woshiybc/Multi-Scale-Unsupervised-Framework-MSUF) -> A Multi-Scale Framework with Unsupervised Learning for Remote Sensing Image Registration · *The held-out transformations and aggregation of registration errors need clarification.*

- 🔴 [unsupervisedDeepHomographyRAL2018](https://github.com/tynguyen/unsupervisedDeepHomographyRAL2018) -> Unsupervised Deep Homography applied to aerial data · *Company privacy rules prevent release of the original aerial dataset.*

- 🟡 [registration_cnn_ntg](https://github.com/zhangliukun/registration_cnn_ntg) -> A Multispectral Image Registration Method Based on Unsupervised Learning · *Confirm the PyTorch version and dependencies used for training.*

- [remote-sensing-images-registration-dataset](https://github.com/liliangzhi110/remote-sensing-images-registration-dataset) -> at 0.23m, 3.75m & 30m resolution

- 🟡 [semantic-template-matching](https://github.com/liliangzhi110/semantictemplatematching) -> A deep learning semantic template matching framework for remote sensing image registration · *Recover the held-out template pairs and evaluation rule used in the comparison.*

- 🟡 [GMN-Generative-Matching-Network](https://github.com/ei1994/GMN-Generative-Matching-Network) -> Deep Generative Matching Network for Optical and SAR Image Registration · *Identify the paired image source and split used by the six-channel matching evaluator.*

- 🟡 [SOMatch](https://github.com/system123/SOMatch) -> A deep learning framework for matching of SAR and optical imagery · *Confirm the image pairs and geometric thresholds used by the matching evaluator.*

- [Interspectral image registration dataset](https://medium.com/dronehub/datasets-96fc4f9a92e5) -> including satellite and drone imagery

- 🟡 [RISG-image-matching](https://github.com/lan-cz/RISG-image-matching) -> A rotation invariant SuperGlue image matching algorithm · *Identify the matching pairs and geometric error threshold used for scoring.*

- 🟢 [DeepAerialMatching_pytorch](https://github.com/jaehyunnn/DeepAerialMatching_pytorch) -> A Two-Stream Symmetric Network with Bidirectional Ensemble for Aerial Image Matching · *DeepAerialMatching PCK evaluation.*

- 🟡 [DPCN](https://github.com/ZJU-Robotics-Lab/DPCN) -> Deep Phase Correlation for End-to-End Heterogeneous Sensor Measurements Matching · *Reconstruct the transformation distribution and held-out pair list used for quantitative validation.*

- 🟢 [FSRA](https://github.com/Dmmm1997/FSRA) -> A Transformer-Based Feature Segmentation and Region Alignment Method For UAV-View Geo-Localization · *FSRA University-1652 retrieval.*

- 🟡 [IHN](https://github.com/imdumpl78/IHN) -> Iterative Deep Homography Estimation · *Recover the evaluation pairs and geometric error threshold for the matching result.*

- 🟡 [OSMNet](https://github.com/zhanghan9718/OSMNet) -> Explore Better Network Framework for High-Resolution Optical and SAR Image Matching · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [L2_Siamese](https://github.com/TheKiteFlier/L2_Siamese) -> Registration of Multiresolution Remote Sensing Images Based on L2-Siamese Model · *Recover the random transformations and pair assignments used for the synthetic registration test.*

- 🟡 [Multi-Step-Deformable-Registration](https://github.com/mpapadomanolaki/Multi-Step-Deformable-Registration) -> Unsupervised Multi-Step Deformable Registration of Remote Sensing Imagery based on Deep Learning · *Identify the displacement distribution and reference pairs used for error measurement.*

- 🟡 [A deep learning approach to satellite image time series coregistration through alignment of road networks](https://github.com/afperezm/multi-temporal-coregistration) · *Check the input archive and fold assignments for the temporal experiment.*

- 🟡 [LoRetta](https://github.com/yusiwei77-star/LoRetta) -> code for paper: LoRetta: A Foundation Model and Extensive Dataset for Global-Scale Remote Sensing Dense Image Matching. A localization-and-registration foundation model that estimates affine overlap before refining dense correspondences. · *Confirm the input release and checkpoint used for the inference comparison.*

- 🟡 [EpiMask](https://github.com/rahuldeshmukh43/epimask) -> code for paper: EpiMask: Leveraging Epipolar Distance Based Masks in Cross-Attention for Satellite Image Matching · *Rebuild shards and match the original pair lists to the evaluation variant.*

#
## Terrain mapping, Disparity Estimation, Lidar, DEMs & NeRF

Measure surface contours & locate 3D points in space from 2D images. NeRF stands for Neural Radiance Fields and is the term used in deep learning communities to describe a model that generates views of complex 3D scenes based on a partial set of 2D images

- 🔴 [Sat3DGen](https://github.com/qianmingduowan/Sat3DGen) -> [ICLR 2026] Comprehensive Street-Level 3D Scene Generation from Single Satellite Image. Given a single satellite image, Sat3DGen generates a street-view-renderable NeRF-based 3D scene with strong geometry, enabling large-area meshing, multi-camera surround-view video, semantic-map-to-3D, and single-image DSM estimation. [Demo](https://huggingface.co/spaces/qian43/Sat3DGen) | [Code](https://github.com/qianmingduowan/Sat3DGen) · *The specified DINOv3 satellite weights require an access request.*

- [Wikipedia DEM article](https://en.wikipedia.org/wiki/Digital_elevation_model) and [phase correlation](https://en.wikipedia.org/wiki/Phase_correlation) article

- [Intro to depth from stereo](https://github.com/IntelRealSense/librealsense/blob/master/doc/depth-from-stereo.md)

- [S2P](https://github.com/centreborelli/s2p) -> S2P is a Python library and command line tool that implements a stereo pipeline which produces elevation models from images taken by high resolution optical satellites such as Pléiades, WorldView, QuickBird, Spot or Ikonos.

- [Predict the fate of glaciers](https://github.com/geohackweek/glacierhack_2018)

- 🟡 [monodepth - Unsupervised single image depth prediction with CNNs](https://github.com/mrharicot/monodepth) · *Select the paper partition, crop and depth scaling for a comparable test.*

- 🟡 [Stereo Matching by Training a Convolutional Neural Network to Compare Image Patches](https://github.com/jzbontar/mc-cnn) · *The KITTI test score depends on external submission.*

- [Terrain and hydrological analysis based on LiDAR-derived digital elevation models (DEM) - Python package](https://github.com/giswqs/lidar)

- [Phase correlation in scikit-image](https://scikit-image.org/docs/0.13.x/auto_examples/transform/plot_register_translation.html)

- 🟡 [3DCD](https://github.com/VMarsocci/3DCD) -> Inferring 3D change detection from bitemporal optical images · *Use the original implementation or reconcile the two definitions.*

- [Reconstructing 3D buildings from aerial LiDAR with Mask R-CNN](https://medium.com/geoai/reconstructing-3d-buildings-from-aerial-lidar-with-ai-details-6a81cb3079c0)

- 🔴 [ResDepth](https://github.com/stuckerc/ResDepth) -> A Deep Prior For 3D Reconstruction From High-resolution Satellite Images · *The authors cannot release the full imagery used for the results.*

- [overhead-geopose-challenge](https://www.drivendata.org/competitions/78/overhead-geopose-challenge/) -> competition to build computer vision algorithms that can effectively model the height and pose of ground objects for monocular satellite images taken from oblique angles. Blog post [MEET THE WINNERS OF THE OVERHEAD GEOPOSE CHALLENGE](https://www.drivendata.co/blog/overhead-geopose-challenge-winners/)

- [cars](https://github.com/CNES/cars) -> a dedicated and open source 3D tool to produce Digital Surface Models from satellite imaging by photogrammetry. This Multiview stereo pipeline is intended for massive DSM production with a robust and performant design

- 🟡 [ImageToDEM](https://github.com/Panagiotou/ImageToDEM) -> Generating Elevation Surface from a Single RGB Remotely Sensed Image Using a U-Net for generator and a PatchGAN for the discriminator · *Recreate the elevation reference tiles aligned to the input images.*

- 🟡 [IMELE](https://github.com/speed8928/IMELE) -> Building Height Estimation from Single-View Aerial Imagery · *Match the reference building heights and spatial holdout to the final model.*

- 🟢 [TSONet](https://github.com/SpectorSong/TSONet) -> PyTorch implementation of a two-stream ordinal network for estimating building heights from single-view, seven-band PhiSat-2 imagery, with an auxiliary footprint decoder. · *TSONet v1.3 height estimation.*

- 🟡 [ridges](https://github.com/mikeskaug/ridges) -> deep semantic segmentation model for identifying ridges in topography · *The held-out ridge masks and quantitative evaluation route remain unclear.*

- [planet_tools](https://github.com/disbr007/planet_tools) -> Selection of imagery from Planet API for creation of stereo elevation models

- 🟡 [SatelliteNeRF](https://github.com/Kai-46/SatelliteNeRF) -> PyTorch-based Neural Radiance Fields adapted to satellite domain · *Confirm the held-out camera views used to evaluate the JAX scene.*

- [SatelliteSfM](https://github.com/Kai-46/SatelliteSfM) -> A library for solving the satellite structure from motion problem

- 🟡 [SatelliteSurfaceReconstruction](https://github.com/SBCV/SatelliteSurfaceReconstruction) -> 3D Surface Reconstruction From Multi-Date Satellite Images, ISPRS, 2021 · *Identify the scene subset and reference elevation grid used by the separate evaluation workflow.*

- 🟡 [son2sat](https://github.com/giovgiac/son2sat) -> A neural network coded in TensorFlow 1 that produces satellite images from acoustic images · *Match the source observations to the paired target images used for validation.*

- 🟡 [aerial_mtl](https://github.com/marcelampc/aerial_mtl) -> PyTorch implementation for multi-task learning with aerial images to learn both semantics and height from aerial image datasets; fuses RGB & lidar · *Confirm the task weights and held-out labels used to score each output.*

- 🟡 [ReKlaSat-3D](https://github.com/MacOS/ReKlaSat-3D) -> 3D Reconstruction and Classification from Very High Resolution Satellite Imagery · *Identify the held-out reconstruction sites and reference geometry.*

- 🔴 [M3Net](https://github.com/lauraset/BuildingHeightModel) -> A deep learning method for building height estimation using high-resolution multi-view imagery over urban areas · *Copyright prevents release of the full image collection.*

- 🟡 [HMSM-Net](https://github.com/Sheng029/HMSM-Net) -> Hierarchical multi-scale matching network for disparity estimation of high-resolution satellite stereo images · *The test weights are supplied. Confirm the Track 2 disparity masks and metric aggregation used for scoring.*

- 🟡 [StereoMatchingRemoteSensing](https://github.com/Sheng029/StereoMatchingRemoteSensing) -> Dual-Scale Matching Network for Disparity Estimation of High-Resolution Remote Sensing Images · *Confirm which US3D pairs and valid pixels were included beyond the supplied JAX examples.*

- [satnerf](https://centreborelli.github.io/satnerf/) -> Learning Multi-View Satellite Photogrammetry With Transient Objects and Shadow Modeling Using RPC Cameras

- 🟡 [SatMVS](https://github.com/WHU-GPCV/SatMVS) -> Rational Polynomial Camera Model Warping for Deep Learning Based Satellite Multi-View Stereo Matching · *Match the original camera files and reference elevations for the error comparison.*

- 🔴 [ImpliCity](https://github.com/prs-eth/ImpliCity) -> reconstructs digital surface models (DSMs) from raw photogrammetric 3D point clouds and ortho-images with the help of an implicit neural 3D scene representation · *The release supplies a demo subset because the full commercial imagery cannot be shared.*

- [WHU-Stereo](https://github.com/Sheng029/WHU-Stereo) -> a large-scale dataset for stereo matching of high-resolution satellite imagery & several deep learning methods for stereo matching. Methods include StereoNet, Pyramid Stereo Matching Network & HMSM-Net

- [Photogrammetry-Guide](https://github.com/mikeroyal/Photogrammetry-Guide) -> A guide covering Photogrammetry including the applications, libraries and tools that will make you a better and more efficient Photogrammetry development

- 🟡 [DSM-to-DTM](https://github.com/mdmeadows/DSM-to-DTM) -> Exploring the use of machine learning to convert a Digital Surface Model (e.g. SRTM) to a Digital Terrain Model · *Match the reference terrain tiles and spatial folds used for flood-model RMSE.*

- 🟡 [GF-7_Stereo_Matching](https://github.com/Sheng029/GF-7_Stereo_Matching) -> Large Scene DSM Generation of Gaofen-7 Imagery Combined with Deep Learning · *The predictor expects locally supplied stereo images. Identify the study pairs and reference elevation data.*

- 🟡 [Mapping drainage ditches in forested landscapes using deep learning and aerial laser scanning](https://github.com/williamlidberg/Mapping-drainage-ditches-in-forested-landscapes-using-deep-learning-and-aerial-laser-scanning) · *Recreate the original terrain derivatives and labelled test areas before scoring.*

- [segment-lidar](https://github.com/Yarroudh/segment-lidar) -> Python package that projects aerial LiDAR point clouds into images, applies Segment Anything Model 3, and transfers instance labels back to LAS or LAZ points

#
## Thermal Infrared

Thermal infrared remote sensing is a technique used to detect and measure thermal radiation emitted from the Earth’s surface. This technique can be used to measure the temperature of the ground and any objects on it and can detect the presence of different materials. Thermal infrared remote sensing is used to assess land cover, detect land-use changes, and monitor urban heat islands, as well as to measure the temperature of the ground during nighttime or in areas of limited visibility.

- [Object_Classification_in_Thermal_Images](https://www.researchgate.net/publication/328400392_Object_Classification_in_Thermal_Images_using_Convolutional_Neural_Networks_for_Search_and_Rescue_Missions_with_Unmanned_Aerial_Systems) -> classification accuracy was improved by adding the object size as a feature directly within the CNN

- [Thermal imaging with satellites](https://chrieke.medium.com/thermal-imaging-with-satellites-34f381856dd1) blog post by Christoph Rieke

#
## SAR

SAR (synthetic aperture radar) is used to detect and measure the properties of objects and surfaces on the Earth's surface. SAR can be used to detect changes in terrain, features, and objects over time, as well as to measure the size, shape, and composition of objects and surfaces. SAR can also be used to measure moisture levels in soil and vegetation, or to detect and monitor changes in land use.

- [awesome-sar](https://github.com/RadarCODE/awesome-sar)

- [awesome-sar-deep-learning](https://github.com/neeraj3029/awesome-sar-deep-learning)

- 🟡 [MERLIN](https://gitlab.telecom-paris.fr/ring/MERLIN) -> self-supervised training of deep despeckling networks with MERLIN · *The notebook loads a user-selected COSAR image. Identify the exact scene and crop used for the published restoration.*

- [PySAR - InSAR (Interferometric Synthetic Aperture Radar) timeseries analysis in python](https://github.com/hfattahi/PySAR)

- 🟡 [Implementing an Ensemble Convolutional Neural Network on Sentinel-1 Synthetic Aperture Radar data and Sentinel-3 Radiometric data for the detecting of forest fires](https://github.com/aalling93/ECNN-on-SAR-data-and-Radiometry-data) · *Match the drive-based prediction inputs to the training scenes and radiometric observations.*

- 🟡 [s1_parking_occupancy](https://github.com/sdrdis/s1_parking_occupancy) -> PARKING OCCUPANCY ESTIMATION ON SENTINEL-1 IMAGES · *Match the parking reference observations to the acquisition dates used for occupancy scoring.*

- 🟡 [Experiments on Flood Segmentation on Sentinel-1 SAR Imagery with Cyclical Pseudo Labeling and Noisy Student Training](https://github.com/sidgan/ETCI-2021-Competition-on-Flood-Detection) · *The official test result relies on the competition scorer.*

- 🟡 [SpaceNet_SAR_Buildings_Solutions](https://github.com/SpaceNetChallenge/SpaceNet_SAR_Buildings_Solutions) -> The winning solutions for the SpaceNet 6 Challenge · *The winning test score needs competition scoring.*

- 🟡 [Mapping and monitoring of infrastructure in desert regions with Sentinel-1](https://github.com/ESA-PhiLab/infrastructure) · *Confirm the TensorFlow version and dependencies used for training.*

- [xView3](https://iuu.xview.us/) is a competition to detect dark vessels using computer vision and global SAR satellite imagery. 🟡 [First place solution](https://github.com/DIUx-xView/xView3_first_place) *(Local evaluation cannot establish the official hidden-test score)* and 🟡 [second place solution](https://github.com/DIUx-xView/xView3_second_place) *(The official competition test score requires external evaluation)*. Additional places up to fifth place are available at the [xView GitHub Organization page](https://github.com/DIUx-xView/)

- 🟡 [Winners of the STAC Overflow: Map Floodwater from Radar Imagery competition](https://github.com/drivendataorg/stac-overflow) · *Match the winning submission and survey weights to the official competition score.*

- 🟡 [deSpeckNet-TF-GEE](https://github.com/adugnag/deSpeckNet-TF-GEE) -> deSpeckNet: Generalizing Deep Learning Based SAR Image Despeckling · *Confirm the paired SAR observations reserved for despeckling evaluation.*

- 🟡 [cnn_sar_image_classification](https://github.com/diogosens/cnn_sar_image_classification) -> CNN for classifying SAR images of the Amazon Rainforest · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [s1_icetype_cnn](https://github.com/nansencenter/s1_icetype_cnn) -> Retrieve sea ice type from Sentinel-1 SAR with CNN · *Identify the reference ice labels and acquisitions used after denoising for the reported classifier.*

- 🟡 [MP-ResNet](https://github.com/ggsDing/SARSeg) -> Multi-path Residual Network for the Semantic segmentation of PolSAR Images' · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [TGRS_DisOptNet](https://github.com/jiankang1991/TGRS_DisOptNet) -> Distilling Semantic Knowledge from Optical Images for Weather-independent Building Segmentation · *Reconcile the stage-specific checkpoints with the SpaceNet baseline and scoring partition.*

- 🟡 [SAR_CD_DDNet](https://github.com/summitgao/SAR_CD_DDNet) -> PyTorch implementation of Change Detection in Synthetic Aperture Radar Images Using a Dual Domain Network · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [SAR_CD_MS_CapsNet](https://github.com/summitgao/SAR_CD_MS_CapsNet) -> Change Detection in SAR Images Based on Multiscale Capsule Network · *Recover the training sample indices used for the reported change map.*

- Toushka Waterbodies Segmentation from four different combinations of Sentinel-1 SAR imagery and Digital Elevation Model with Pytorch and U-net. -> 🟡 [code](https://github.com/MuhammedM294/waterseg) *(Identify the independent reference masks and temporal partition for the comparison)*

- 🟡 [sar_transformer](https://github.com/malshaV/sar_transformer) -> Transformer based SAR image despeckling, trained with synthetic imagery, with [paper](https://arxiv.org/abs/2201.09355) · *Verify the separate test sample used after validation loss selection.*

- [SSDD ship detection dataset](https://github.com/TianwenZhang0825/Official-SSDD)

- 🟡 [Semantic segmentation of SAR images using a self supervised technique](https://github.com/cattale93/pytorch_self_supervised_learning) · *Match the self-supervised checkpoint to the downstream split.*

- 🟡 [Ship Detection on Remote Sensing Synthetic Aperture Radar Data](https://github.com/JasonManesis/Ship-Detection-on-Remote-Sensing-Synthetic-Aperture-Radar-Data) -> based on the architectures of the Faster-RCNN and YOLOv5 networks · *Check the validation and test overlap before comparing YOLOv5 and Faster R-CNN.*

- 🟡 [Target Recognition in SAR](https://github.com/NateDiR/sar_target_recognition_deep_learning) -> Identify Military Vehicles in Satellite Imagery with TensorFlow, with [article](https://python.plainenglish.io/identifying-military-vehicles-in-satellite-imagery-with-tensorflow-96015634129d) · *Confirm the TensorFlow version and dependencies used for training.*

- 🟡 [DSN](https://github.com/Alien9427/DSN) -> Deep SAR-Net: Learning objects from signals · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [SAR_denoising](https://github.com/MathieuRita/SAR_denoising) -> project on application of FFDNet to SAR images · *The BSD68 example does not establish the SAR test images and noise model.*

- 🟡 [cnninsar](https://github.com/subhayanmukherjee/cnninsar) -> CNN-Based InSAR Denoising and Coherence Metric · *Confirm the Keras version and dependencies used for training.*

- 🟡 [sar](https://github.com/GeomaticsAndRS/sar) -> Despeckling Synthetic Aperture Radar Images using a Deep Residual CNN · *Confirm the TensorFlow version and dependencies used for training.*

- [GCBANet](https://github.com/TianwenZhang0825/GCBANet) -> A Global Context Boundary-Aware Network for SAR Ship Instance Segmentation

- 🟡 [SAR_CD_GKSNet](https://github.com/summitgao/SAR_CD_GKSNet) -> Change Detection from Synthetic Aperture Radar Images via Graph-Based Knowledge Supplement Network · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [pixel-wise-segmentation-of-sar](https://github.com/flyingshan/pixel-wise-segmentation-of-sar-imagery-using-encoder-decoder-network-and-fully-connected-crf) -> Pixel-Wise Segmentation of SAR Imagery Using Encoder-Decoder Network and Fully-Connected CRF · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [SAR_Ship_detection_CFAR](https://github.com/Rc-W024/SAR_Ship_detection_CFAR) -> An improved two-parameter CFAR algorithm based on Rayleigh distribution and Mathematical Morphology for SAR ship detection · *Identify the reference target coordinates and detection thresholds used for the SAR comparison.*

- [sar_snow_melt_timing](https://github.com/egagli/sar_snow_melt_timing) -> notebooks and tools to identify snowmelt timing using timeseries analysis of backscatter of Sentinel-1 C-band SAR

- [Denoising radar satellite images using deep learning in Python](https://medium.com/@petebch/denoising-radar-satellite-images-using-deep-learning-in-python-946daad31022) -> Medium article on [deepdespeckling](https://github.com/hi-paris/deepdespeckling)

- 🟡 [random-wetlands](https://github.com/ekcomputer/random-wetlands) -> Random forest classification for wetland vegetation from synthetic aperture radar dataset · *Recover the training sample, erosion settings and held-out labels behind the reported Kappa.*

- 🟡 [AGSDNet](https://github.com/RTSIR/AGSDNet) -> AGSDNet: Attention and Gradient-Based SAR Denoising Network · *Match the added noise realisation and clean references to the supplied synthetic checkpoint.*

- 🟢 [LFG-Net](https://github.com/Evarray/LFG-Net) -> LFG-Net: Low-Level Feature Guided Network for Precise Ship Instance Segmentation in SAR Images · *LFG-Net HRSID ship masks.*

- [sar_sift](https://github.com/yishiliuhuasheng/sar_sift) -> Image registration algorithm

- [SAR-Despeckling](https://github.com/ImageRestorationToolbox/SAR-Despeckling) -> toolbox

- 🟢 [cogsima2022](https://github.com/galatolofederico/cogsima2022) -> Enhancing land subsidence awareness via InSAR data and Deep Transformers · *InSAR land-subsidence comparison.*

- 🟡 [PolSARFormer](https://github.com/aj1365/PolSARFormer) -> Local Window Attention Transformer for Polarimetric SAR Image Classification · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [DC4Flood](https://github.com/Kasra2020/DC4Flood) -> A deep clustering framework for rapid flood detection using Sentinel-1 SAR imagery · *Identify the original SAR pairs and reference flood masks used to score the clusters.*

- [Sentinel1-Flood-Finder](https://github.com/cordmaur/Sentinel1-Flood-Finder) -> Flood Finder Package from Sentinel 1 Imagery

- 🟡 [bayes-forest-structure](https://github.com/prs-eth/bayes-forest-structure) -> Country-wide Retrieval of Forest Structure From Optical and SAR Satellite Imagery With Bayesian Deep Learning · *Align the national reference observations with the exact training and validation rasters.*

- [ai4g-flood](https://github.com/microsoft/ai4g-flood) -> Toolkit for using Microsoft AI for Good team's flood detection model with SAR imagery

- 🔴 [SAM3SAR: Ship Segmentation in SAR with SAM3‑UNet](https://github.com/edwardarchaeology/SAR_Segmentation_with_SAM3_UNET) · *The documented SAM3 backbone download required individual approval.*

- 🟡 [SARMSSD](https://github.com/buyukkanber/SARMSSD) -> Impact of Data Enhancement Methods on Ship Detection Using YOLO11 in SAR Imagery · *Match the checkpoint and reference annotations to the reported score.*

#
## NDVI - vegetation index

Normalized Difference Vegetation Index (NDVI) is an index used to measure the amount of healthy vegetation in a given area. It is calculated by taking the difference between the near-infrared (NIR) and red (red) bands of a satellite image, and dividing by the sum of the two bands. NDVI can be used to identify areas of healthy vegetation and to assess the health of vegetation in a given area. `ndvi = np.true_divide((ir - r), (ir + r))`

- [Example notebook local](http://nbviewer.jupyter.org/github/HyperionAnalytics/PyDataNYC2014/blob/master/ndvi_calculation.ipynb)

- [Landsat data in cloud optimised (COG) format analysed for NDVI](https://github.com/pangeo-data/pangeo-example-notebooks/blob/master/landsat8-cog-ndvi.ipynb) with [medium article here](https://medium.com/pangeo/cloud-native-geoprocessing-of-earth-observation-satellite-data-with-pangeo-997692d91ca2).

- 🟡 [Identifying Buildings in Satellite Images with Machine Learning and Quilt](https://github.com/jyamaoka/LandUse) -> NDVI & edge detection via gaussian blur as features, fed to TPOT for training with labels from OpenStreetMap, modelled as a two class problem, “Buildings” and “Nature” · *Confirm the scikit-learn version and dependencies used for training.*

- [Seeing Through the Clouds - Predicting Vegetation Indices Using SAR](https://medium.com/descarteslabs-team/seeing-through-the-clouds-34a24f84b599)

- 🟡 [NDVI-Net](https://github.com/HaoZhang1018/NDVI-Net) -> NDVI-Net: A fusion network for generating high-resolution normalized difference vegetation index in remote sensing · *Recover the degradation settings and paired reference scenes for fusion scoring.*

- [Awesome-Vegetation-Index](https://github.com/px39n/Awesome-Vegetation-Index)

- [Remote-Sensing-Indices-Derivation-Tool](https://github.com/rander38/Remote-Sensing-Indices-Derivation-Tool) -> Calculate spectral remote sensing indices from satellite imagery

- [Crop Stage Detection](https://github.com/nasaharvest/crop-stage-detection) -> A crop-agnostic model for estimating growth stage from an NDVI time series, with optional Sentinel-2 and Landsat data retrieval through Google Earth Engine

#
## General image quality

Image quality describes the degree of accuracy with which an image can represent the original object. Image quality is typically measured by the amount of detail, sharpness, and contrast that an image contains. Factors that contribute to image quality include the resolution, format, and compression of the image.

- 🟡 [lvrnet](https://github.com/Achleshwar/lvrnet) -> Lightweight Image Restoration for Aerial Images under Low Visibility · *The held-out image selection for PSNR and SSIM needs clarification.*

- 🟡 [jitter-compensation](https://github.com/caiya55/jitter-compensation) -> Remote Sensing Image Jitter Detection and Compensation Using CNN · *Identify the displacement distribution and reference pairs used for error measurement.*

- [DeblurGANv2](https://github.com/VITA-Group/DeblurGANv2) -> Deblurring (Orders-of-Magnitude) Faster and Better

- 🟡 [image-quality-assessment](https://github.com/idealo/image-quality-assessment) -> CNN to predict the aesthetic and technical quality of images · *Identify the reference quality labels and test image partition.*

- 🟡 [DOTA-C](https://github.com/hehaodong530/DOTA-C) -> evaluating the robustness of object detection models to 19 types of image quality degradation · *Match the corruption settings and source detector checkpoint to the reported robustness comparison.*

- [piq](https://github.com/photosynthesis-team/piq) -> a collection of measures and metrics for image quality assessment

- 🟡 [FFA-Net](https://github.com/zhilin007/FFA-Net) -> Feature Fusion Attention Network for Single Image Dehazing · *The exact paired reference set and averaging protocol for indoor PSNR and SSIM need confirmation.*

- 🟡 [DeepCalib](https://github.com/alexvbogdan/DeepCalib) -> A Deep Learning Approach for Automatic Intrinsic Calibration of Wide Field-of-View Cameras · *Pin the SUN360 subset and test cameras before comparing calibration errors.*

- [PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity) -> LPIPS is a perceptual metric which aims to overcome the limitations of traditional metrics such as PSNR & SSIM, to better represent the features the human eye picks up on

- 🟡 [Optical-RemoteSensing-Image-Resolution](https://github.com/wenjiaXu/Optical-RemoteSensing-Image-Resolution) -> Deep Memory Connected Neural Network for Optical Remote Sensing Image Restoration. Two applications: Gaussian image denoising and single image super-resolution · *Confirm the held-out low-resolution and reference image pairs for reconstruction scoring.*

- [Hyperspectral-Deblurring-and-Destriping](https://github.com/ImageRestorationToolbox/Hyperspectral-Deblurring-and-Destriping)

- [HyDe](https://github.com/Helmholtz-AI-Energy/HyDe) -> Hyperspectral Denoising algorithm toolbox in Python

- 🟡 [HLF-DIP](https://github.com/Keiv4n/HLF-DIP) -> Unsupervised Hyperspectral Denoising Based on Deep Image Prior and Least Favorable Distribution · *The notebook names the noisy input. Confirm the optimisation seed and iteration used for the published reconstruction.*

- 🟡 [RQUNetVAE](https://github.com/trile83/RQUNetVAE) -> Riesz-Quincunx-UNet Variational Auto-Encoder for Satellite Image Denoising · *Match the source flight areas and split assignments to the segmentation comparison.*

- 🟡 [deep-hs-prior](https://github.com/acecreamu/deep-hs-prior) -> Deep Hyperspectral Prior: Denoising, Inpainting, Super-Resolution · *Match the notebook’s noise realisation and stopping iteration to the reported denoising score.*

- [iquaflow](https://github.com/satellogic/iquaflow) -> from Satellogic, an image quality framework that aims at providing a set of tools to assess image quality by using the performance of AI models trained on the images as a proxy.

#
## Synthetic data

Training data can be hard to acquire, particularly for rare events such as change detection after disasters, or imagery of rare classes of objects. In these situations, generating synthetic training data might be the only option. This has become quite sophisticated, with 3D models being use with open source games engines such as [Unreal](https://www.unrealengine.com/en-US/).

- 🟡 [The Synthinel-1 dataset: a collection of high resolution synthetic overhead imagery for building segmentation](https://github.com/timqqt/Synthinel) · *Match the synthetic sampling mix to the real-city evaluation split and training recipe.*

- [RarePlanes](https://registry.opendata.aws/rareplanes/) -> incorporates both real and synthetically generated satellite imagery including aircraft. Read the [arxiv paper](https://arxiv.org/abs/2006.02963) and checkout 🟡 [this repo](https://github.com/jdc08161063/RarePlanes) *(Confirm the mix of real and synthetic training imagery for the detector)*. Note the dataset is available through the AWS Open-Data Program for free download

- Read [this article from NVIDIA](https://developer.nvidia.com/blog/preparing-models-for-object-detection-with-real-and-synthetic-data-and-tao-toolkit/) which discusses fine tuning a model pre-trained on synthetic data (Rareplanes) with 10% real data, then pruning the model to reduce its size, before quantizing the model to improve inference speed

- [BlenderGIS](https://github.com/domlysz/BlenderGIS) could be used for synthetic data generation

- [bifrost.ai](https://www.bifrost.ai/) -> simulated data service with geospatial output data formats

- [rendered.ai](https://rendered.ai/) -> The Platform as a Service for Creating Synthetic Data

- 🟡 [synthetic_xview_airplanes](https://github.com/yangxu351/synthetic_xview_airplanes) -> creation of airplanes synthetic dataset using ArcGIS CityEngine · *Recover the CityEngine scene settings and synthetic sampling mix for the xView comparison.*

- [Import OpenStreetMap data into Unreal Engine 4](https://github.com/ue4plugins/StreetMap)

- 🟡 [deepfake-satellite-images](https://github.com/RijulGupta-DM/deepfake-satellite-images) -> dataset that includes over 1M images of synthetic aerial images · *Match the referenced ViT training recipe and generated image split to the reported accuracy.*

- 🟡 [synthetic-disaster](https://github.com/JakeForsey/synthetic-disaster) -> Generate synthetic satellite images of natural disasters using deep neural networks · *Confirm the mixture of generated and real disaster scenes used in evaluation.*

- 🟡 [STPLS3D](https://github.com/meidachen/STPLS3D) -> A Large-Scale Synthetic and Real Aerial Photogrammetry 3D Point Cloud Dataset · *The documented test score requires submission to an external evaluation service.*

- [LESS](https://github.com/jianboqi/lessrt) -> LargE-Scale remote sensing data and image Simulation framework over heterogeneous 3D scenes

- [Synthesizing Robustness: Dataset Size Requirements and Geographic Insights](https://avanetten.medium.com/synthesizing-robustness-dataset-size-requirements-and-geographic-insights-a687192e8004) -> Medium article, concludes that synthetic data is most beneficial to the rarest object classes and that extracting utility from synthetic data often takes significant effort and creativity

- 🟡 [rs_img_synth](https://github.com/gbaier/rs_img_synth) -> Synthesizing Optical and SAR Imagery From Land Cover Maps and Auxiliary Raster Data · *Confirm the PyTorch version and dependencies used for training.*

- 🟡 [OnlyPlanes](https://github.com/naivelogic/OnlyPlanes) -> dataset and pretrained models for the paper: OnlyPlanes - Incrementally Tuning Synthetic Training Datasets for Satellite Object Detection · *Match the inference detections to the labelled aircraft test scenes.*

- [Using Stable Diffusion to Improve Image Segmentation Models](https://medium.com/edge-analytics/using-stable-diffusion-to-improve-image-segmentation-models-1e99c25acbf) -> Augmenting Data with Stable Diffusion

- 🟡 [synthetic-satellite-imagery](https://github.com/ms-synthetic-satellite-image/synthetic-satellite-imagery) -> Label-conditional Synthetic Satellite Imagery - generating synthetic satellite images and conducting downstream experiments · *Identify the synthetic-to-real training ratio and test sample used for the comparison.*

- 🟡 [Adapting Vehicle Detectors for Aerial Imagery to Unseen Domains with Weak Supervision](https://github.com/humansensinglab/AGenDA) -> Leverage synthetic data generated by Stable Diffusion to enhance cross-domain object detection in aerial imagery. · *Reconstruct the source and target assignments across adaptation stages.*

- [VectorSynth](https://github.com/mvrl/VectorSynth) -> a suite of models for synthesizing satellite images with global style and text-driven layout control

# 
## Explainable Ai (XAI)
Explainable AI (XAI) is a field of artificial intelligence that focuses on developing methods and techniques to make the decision-making process of AI systems more transparent and understandable to humans. XAI aims to provide insights into how AI models arrive at their predictions or decisions, allowing users to trust and interpret the results effectively. This is particularly important in remote sensing applications where understanding the rationale behind AI-driven insights can be crucial for decision-making in areas such as environmental monitoring, disaster response, and land use planning.

- 🟡 [Mehak_Transformer_LULC_XAI](https://github.com/Ci2Lab/Mehak_Transformer_LULC_XAI) -> Transformer-based Land Use and Land Cover Classification with Explainability using Satellite Imagery · *Establish the split generator state used for the comparison with PatternNet.*

- 🟢 [XAI4EO](https://github.com/adelabbs/XAI4EO) -> Towards Explainable AI4EO: an explainable DL approach for crop type mapping using SITS · *TimeMatch DTW attribution.*

- 🟡 [XAI4SAR-PGIL](https://github.com/Alien9427/XAI4SAR-PGIL) -> Physically Explainable CNN for SAR Image Classification · *Confirm the PyTorch version and dependencies used for training.*

- [Pytorch Lightning UQ Box](https://github.com/lightning-uq-box/lightning-uq-box) -> a tool that enables experimentation with a variety of Uncertainty Quantification (UQ) techniques for neural networks

- 🟡 [Intrinsic Explainability of Multimodal Learning for Crop Yield Prediction](https://github.com/hibanajjar998/intrinsic_xai_mml) · *Confirm the model checkpoint and input time series used for the published attribution plots.*

- 🟡 [Explainable GeoAI](https://github.com/ASUcicilab/explainable-geoai) -> Performance assessment of deep learning model visualization techniques to understand AI learning processes with geospatial data · *Confirm the PyTorch version and dependencies used for training.*

- [AlphaEarth-Interpretability-Experiments](https://github.com/FelipeBenavidesMz/AlphaEarth-Interpretability-Experiments) -> Binary classification experiments to interpret Google AlphaEarth Foundation embeddings across ESA WorldCover land cover classes. Part of the study "What on Earth is AlphaEarth?"

- 🟡 [txyXAI](https://github.com/DeepExtremes/txyXAI) -> tools for training, visualising and explaining temporal, spatial and spatiotemporal Earth-observation models. Paper: Explainable Earth Surface Forecasting under Extreme Events · *Identify the group allocation and model checkpoint behind the explanation maps.*

- 🔴 [PiCo](https://github.com/yihshe/PiCo) -> probes geo-foundation models using physical concept vectors learned from simulated multispectral forest observations. Code for paper: PiCo: Physics-Informed Concept Probing for Geo-Foundation Models · *Meta approval is required to regenerate DINOv3 satellite embeddings.*

- [SSI](https://github.com/AtheavenMa/Spectral-Spatial-Interpretation) -> explains model predictions with spatially localized spectral-channel attributions using Shapley values. Code for paper: Spectral-Spatial Interpretation

  #
## Large vision & language models (LLMs & LVMs)

- [awesome-remote-sensing-vision-language-models](https://github.com/lzw-lzw/awesome-remote-sensing-vision-language-models)

- [Awesome-Remote-Sensing-Multimodal-Large-Language-Model](https://github.com/ZhanYang-nwpu/Awesome-Remote-Sensing-Multimodal-Large-Language-Model)

- 🟢 [ChangeCLIP](https://github.com/dyzy41/ChangeCLIP) -> ChangeCLIP: Remote sensing change detection with multimodal vision-language representation learning · *ChangeCLIP SYSU-CD.*

- 🟡 [SkyEyeGPT](https://github.com/ZhanYang-nwpu/SkyEyeGPT) -> SkyEyeGPT: Unifying Remote Sensing Vision-Language Tasks via Instruction Tuning with Large Language Model · *The checkpoint uses MiniGPT-v2. Match its inference settings and scoring protocol to the reported task.*

- 🟢 [RemoteCLIP](https://github.com/ChenDelong1999/RemoteCLIP) -> A Vision Language Foundation Model for Remote Sensing · *RemoteCLIP ViT-B-32 RSITMD retrieval evaluation.*

- 🟡 [GeoChat](https://github.com/mbzuai-oryx/GeoChat) -> Grounded Large Vision-Language Model for Remote Sensing · *Confirm the question set and scoring protocol used with the released model.*

- 🔴 [EarthGPT](https://github.com/wivizhang/EarthGPT) -> A Universal Multi-modal Large Language Model for Multi-sensor Image Comprehension in Remote Sensing Domain · *The release links MMRS-1M but lacks the model training and evaluation implementation.*

- 🟡 [H2RSVLM](https://github.com/opendatalab/H2RSVLM) -> Towards Helpful and Honest Remote Sensing Large Vision Language Model · *Match the vision-language checkpoint and benchmark prompt settings to the score.*

- 🟡 [LHRS-Bot](https://github.com/NJU-LHRS/LHRS-Bot) -> Empowering Remote Sensing with VGI-Enhanced Large Multimodal Language Model · *Match the vision-language checkpoint and benchmark prompt settings to the score.*

- [Awesome-VLGFM](https://github.com/zytx121/Awesome-VLGFM) -> Towards Vision-Language Geo-Foundation Models: A Survey

- 🟡 [Llama3-MS-CLIP](https://github.com/IBM/MS-CLIP) -> Multispectral Vision-Language Learning for Earth Observation, from IBM · *Align the inference checkpoint and class prompts with the evaluation set.*

- 🟡 [DOFA-CLIP](https://github.com/xiong-zhitong/DOFA-CLIP) -> Multimodal Vision–Language Foundation Models for Earth Observation · *Match the pretraining snapshot and downstream test prompts to the comparison.*

- 🟡 [SegEarth-OV-3](https://github.com/earth-insights/SegEarth-OV-3) -> Exploring SAM 3 for Open-Vocabulary Semantic Segmentation in Remote Sensing Images · *Pin the checkpoint version, runtime and dataset-specific class mapping before reproducing the evaluation.*

- 🟡 [ForestChat](https://github.com/JamesBrockUoB/ForestChat) -> Adapting Vision-Language Models for Interactive Forest Change Analysis. · *Identify the actual caption version and evaluation list.*

- 🟡 [MTRefSeg](https://github.com/LiBingyu01/MTRefSeg) -> MTRefSeg-R1 is a bi-temporal vision-language segmentation framework where the model receives two temporal images (T1, T2) plus a natural-language instruction and predicts the changed region. Built on the SegEarth-R1 codebase, it extends instruction-following change referring segmentation to remote-sensing, aerial, and normal-scene views. · *Match the stage-specific training lists to the final referring segmentation test.*
- 🟡 [GeoVLM-R1 Toolkit](https://github.com/IBM/GeoVLM-R1-Toolkit) -> training and evaluation toolkit for Earth observation reasoning with task-aware GRPO (CC BY-NC 4.0). [Paper](https://arxiv.org/abs/2509.25026). · *Confirm the geospatial question set and answer normalisation for scoring.*

#
## AI agents

- 🟡 [RSI4EO](https://github.com/Yokoya-Lab-UTokyo/RSI4EO) -> project for paper: The Last Remote Sensing Model Built by Humans? Casting Any Earth Observation Task as Recursive Self-Improvement. Uses coding agents with task harnesses and sealed verifiers to build and recursively improve models across Earth observation tasks · *Match the evaluator inputs and model revision to the reported self-improvement run.*

- 🟢 [Change-Agent](https://github.com/Chen-Yang-Liu/Change-Agent) -> Towards Interactive Comprehensive Remote Sensing Change Interpretation and Analysis · *LEVIR-MCI change segmentation.*

- [Remote-Sensing-ChatGPT](https://github.com/HaonanGuo/Remote-Sensing-ChatGPT) -> an open source tool for solving remote sensing tasks with ChatGPT in an interactive way.

- [labs-gpt-stac](https://github.com/developmentseed/labs-gpt-stac) -> connect ChatGPT to a STAC API backend

- [Awesome EO Agent Benchmarks](https://github.com/AlexEco1/awesome-eo-agent-benchmarks) -> a curated list of benchmarks that test LLM agents on Earth observation tasks, checked against their sources, with venue, task count, and code and data availability for each

#
## Foundational models

- [Awesome Remote Sensing Foundation Models](https://github.com/Jack-bo1220/Awesome-Remote-Sensing-Foundation-Models)

- 🔴 [Vyom benchmark results (v1.1)](https://github.com/sphitih-ai/sphitih-ai-vyom-205m-benchmarks-) -> corrected evaluation of multi-sensor Earth observation encoders for smallholder agriculture. The original v1.0 results were retracted; model weights are not public. · *Scores are published, but proprietary model weights prevent an independent inference run.*

- [Clay Foundation Model](https://github.com/Clay-foundation/model) -> an open source AI model and interface for Earth.

- [TerraTorch](https://github.com/terrastackai/terratorch) -> a Python toolkit for fine-tuning Geospatial Foundation Models from IBM, based on PyTorch Lightning and TorchGeo

- 🟡 [EarthPT](https://github.com/aspiaspace/earthPT) -> A time series foundation model for Earth Observation · *Reconstruct the pretraining time window and held-out sequence sample.*

- 🟡 [SpectralGPT](https://github.com/danfenghong/IEEE_TPAMI_SpectralGPT) -> Spectral remote sensing foundation model, with finetuning on classification, segmentation, and change detection tasks · *Match the pretrained checkpoint, band selection and downstream invocation to the target table.*

- 🟡 [SeaMo](https://github.com/danfenghong/Information_Fusion_SeaMo) -> A Season-Aware Multimodal Foundation Model for Remote Sensing · *Match the converted checkpoint and seasonal inputs to the downstream scoring split.*

- 🟡 [DOFA-pytorch](https://github.com/zhu-xlab/DOFA) -> Dynamic One-For-All (DOFA) multimodal foundation models for Earth vision reference implementation · *The five pretraining datasets lack a complete preparation guide.*

- 🟢 [Prithvi foundation model](https://github.com/NASA-IMPACT/hls-foundation-os) -> also see the 🟢 [Baseline Model for Segmentation](https://github.com/ClarkCGA/multi-temporal-crop-classification-baseline) *(Multi-temporal crop CNN baseline)* · *Prithvi-100M fine-tuning on Sen1Floods11.*

- 🟡 [prithvi-pytorch](https://github.com/isaaccorley/prithvi-pytorch) -> makes Prithvi usable from Pytorch Lightning · *Recover the precise saved-model scoring procedure for the benchmark split.*

- [geo-bench](https://github.com/ServiceNow/geo-bench) -> a General Earth Observation benchmark for evaluating the performances of large pre-trained models on geospatial data

- 🟡 [USat](https://github.com/stanfordmlgroup/USat) -> A Unified Self-Supervised Encoder for Multi-Sensor Satellite Imagery · *Reconstruct the experiment invocation from code.*

- 🟡 [hydro-foundation-model](https://github.com/isaaccorley/hydro-foundation-model) -> A Foundation Model for Water in Satellite Imagery · *Match the held-out evaluation configuration to the pretrained encoder.*

- 🟡 [RSBuilding](https://github.com/Meize0729/RSBuilding) -> Towards General Remote Sensing Image Building Extraction and Change Detection with Foundation Model · *Reconcile individual dataset releases and sampling proportions for the multisource run.*

- [Text2Seg](https://github.com/Douglas2Code/Text2Seg) ->  a pipeline that combined multiple Vision Foundation Models (SAM, CLIP, GroundingDINO) to perform semantic segmentation.

- 🟡 [Remote-Sensing-RVSA](https://github.com/ViTAE-Transformer/Remote-Sensing-RVSA) -> Advancing Plain Vision Transformer Towards Remote Sensing Foundation Model · *Match the downstream configuration and pretrained backbone to the reported result.*

- [FoMo-Bench](https://github.com/RolnickLab/FoMo-Bench) -> a multi-modal, multi-scale and multi-task Forest Monitoring Benchmark for remote sensing foundation models

- 🟡 [MTP](https://github.com/ViTAE-Transformer/MTP) -> Advancing Remote Sensing Foundation Model via Multi-Task Pretraining · *The official AP depends on the external test service.*

- [DiffusionSat](https://www.samarkhanna.com/DiffusionSat/) -> A Generative Foundation Model For Satellite Imagery

- [granite-geospatial-biomass](https://github.com/ibm-granite/granite-geospatial-biomass) -> A geospatial model for Above Ground Biomass from IBM

- 🟡 [RSP](https://github.com/ViTAE-Transformer/RSP) -> An Empirical Study of Remote Sensing Pretraining · *Match the pretrained backbone and target detector settings before official test submission.*

- [geo-bench](https://github.com/ServiceNow/geo-bench) -> GEO-Bench is a General Earth Observation benchmark for evaluating the performances of large pre-trained models on geospatial data. Read the full [paper](https://arxiv.org/abs/2306.03831)

- 🟡 [RS5M](https://github.com/om-ai-lab/RS5M) -> RS5M and GeoRSCLIP: A Large Scale Vision-Language Dataset and A Vision-Language Foundation Model for Remote Sensing · *Match the RS5M checkpoint to the downstream prompt and scoring configuration.*

- 🟡 [Galileo](https://github.com/nasaharvest/galileo) -> Learning Global and Local Features in Pretrained Remote Sensing Models, from Nasa Harvest · *The PASTIS evaluation setup is incomplete.*

- 🟡 [AnySat](https://github.com/gastruc/AnySat) -> One Earth Observation Model for Many Resolutions, Scales, and Modalities · *The guide omits steps for assembling the five GeoPlex datasets.*

- 🟡 [UniverSat](https://github.com/gastruc/UniverSat) -> a resolution- and modality-agnostic transformer trained across diverse Earth observation sensors, spatial resolutions and temporal inputs · *Confirm the prepared multimodal input layout and the checkpoint corresponding to the reported protocol.*

- [SMARTIES](https://gsumbul.github.io/SMARTIES/) -> Spectrum-Aware Multi-Sensor Auto-Encoder for Remote Sensing Images

- 🟢 [Terramind](https://github.com/IBM/terramind) -> an any-to-any generative foundation model for Earth Observation, built by IBM and ESA. · *Base model fine-tuning on Sen1Floods11.*

- 🟡 [alphaearth-foundations](https://github.com/Brayden-Zhang/alphaearth-foundations) -> A PyTorch implementation of the AlphaEarth geospatial foundation model from Google DeepMind. · *The author used one fortieth of the Landsat subset. Identify the exact sampled records.*

- 🟡 [THOR](https://github.com/FM4CS/THOR) -> Transformer based foundation model for Heterogeneous Observation and Resolution · *Identify the precise sensor subset and backbone checkpoint for each evaluation.*

- [planaura](https://github.com/NRCan/planaura) -> Canadian Geospatial Foundation Models

- 🟡 [LandSegmenter](https://github.com/zhu-xlab/LandSegmenter) -> Towards a Flexible Foundation Model for Land Use and Land Cover Mapping · *Match the segmentation test tiles and class mapping to the reported metric.*

- [GeoLink_NeurIPS2025](https://github.com/bailubin/GeoLink_NeurIPS2025) -> GeoLink is a multimodal framework that empowers remote sensing foundation models by integrating OpenStreetMap (OSM) data in both pretraining stage and downstream tasks

- [Wildfire Forecasting](https://asucicilab.github.io/wildfire-forecasting/) -> Adapting Video Foundation Models for Spatiotemporal Wildfire Forecasting via Cross-Modal Progressive Fine-Tuning

- 🟡 [Remote Sensing Foundation Model for the Netherlands](https://github.com/PaulVermeeren/Remote-sensing-foundation-model-for-the-Netherlands) · *Match the pretraining checkpoint and decoder to the downstream validation sample.*

- 🟡 [EarthShift](https://github.com/kerner-lab/earthshift) -> Benchmarking the robustness of geospatial foundation models (GFMs) to realistic distribution shifts in Earth Observation · *Match that revision, shift pair and encoder weights before interpreting current pipeline accuracy.*

- 🟡 [Floro](https://github.com/jorlrodriguezg/floro) -> A Multimodal Geospatial Foundation Model for Ecological Remote Sensing Across Sensors and Scales, from Sentinel 2 to UAV. · *Match the selected sensor bands and frozen encoder version to the benchmark run.*

- 🟡 [TerraMind vs. THOR](https://github.com/KenzoBou/Terramind-vs-Thor-ESA-PhiLab) -> code for paper: TerraMind vs. THOR: A Comparative Analysis of ESA’s Geospatial Foundation Models · *Match the archived experiment rows and YAML settings to the exact training code revision.*

- 🔴 [FairRSFM](https://github.com/aminurhossain/FairRSFM) -> code for paper: FairRSFM: A Biome-Aware Benchmark and Debiasing Framework for Remote Sensing Foundation Models · *The release marks the benchmark metadata and dataset as forthcoming.*

- 🟡 [TimeSenCLIP](https://github.com/pallavijain-pj/TimeSenCLIP) -> lightweight vision-language model aligning single-pixel, 12-month, 10-band Sentinel-2 time series with ground-image embeddings for zero-shot land-cover, crop-type, and ecosystem classification. Paper: TimeSenCLIP: A time series vision-language model for remote sensing · *Identify the folds and averaging rule used for the reported F1.*

- 🟡 [GeoFM Semantic Structure](https://github.com/JamesEBall/geofm-semantic-structure) -> reproduction code and reference results evaluating whether frozen Clay and Prithvi representations learn semantic relationships that transfer to unseen land-feature categories. Paper: Do Geospatial Foundation Models Learn Semantic Structure from Imagery Alone? · *Match the cached model embeddings and probe settings to the benchmark row.*

- 🟢 [GFM Shortcut Learning](https://github.com/alishibli97/gfm-shortcut-learning) -> evaluates TerraMind, Prithvi, DOFA and DINOv3 embeddings for shortcut learning in cross-disaster building-damage assessment. Paper: Shortcut Learning in Geospatial Foundation Model Embeddings for Cross-Disaster Damage Assessment · *BRIGHT shortcut audit with Prithvi.*
- 🟡 [Pasiphae v2](https://github.com/jurriandoornbos/pasiv2) -> pretrained encoder for RGB and multispectral UAV imagery. · *Match the MSUAV500k checkpoint to the new UAV evaluation set.*

----
- *Logo created with* [*Brandmark*](https://app.brandmark.io/v3/)
