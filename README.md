
---

# Adaptive Gaussian Expansion for On-the-Fly Category Discovery (ICLR-2026)

![teaser](assets/AGE.jpg)

## Abstract

On-the-Fly Category Discovery (OCD) aims to address the limitations of transductive learning and closed-set prediction in category discovery tasks by enabling real-time classification of potential future categories using prior knowledge. Existing OCD approaches typically rely on hash-based encodings that map features into low-dimensional hash spaces and directly classify test samples using these encodings. Despite efforts to mitigate the sensitivity of hash functions during testing, these methods still suffer from severe overestimation of the number of categories. In this work, we thoroughly analyze the practical limitations of current OCD methods and formally identify a performance lower bound for the task. Based on this insight, we reformulate OCD into two sub-tasks: Open-Set Recognition and an *Fully Novel OCD* setting. For all samples, we employ a soft class thresholding strategy to directly detect known classes, which significantly enhances the deployment feasibility of OCD to downstream tasks. For outlier samples, we propose Adaptive Gaussian Expansion (AGE), a dynamic category discovery method that models the Probability Density Functions (PDF) of different classes to uncover potential novel categories in real time. Extensive experiments across multiple datasets demonstrate that our method achieves state-of-the-art performance.

---

## 🔧 Installation

Make sure the following packages are installed:

| **Package**     | **Version** |
| :-------------- | :---------- |
| `python`        | `3.10`      |
| `torch`         | `1.11.0`    |
| `torchvision`   | `0.12.0`    |
| `torchaudio`    | `0.11.0`    |
| `tensorboard`   | `2.12.1`    |
| `opencv-python` | `4.9.0.80`  |

---

## ⚙️ Configuration

Update `config.py` to set:

* `ROOT`: project root directory
* `DATA_ROOT`: dataset storage directory

---

## 📂 Datasets

We evaluate AGE across various fine-grained and general object recognition datasets:

* [CUB-200](https://www.vision.caltech.edu/datasets/cub_200_2011/)
* [Stanford Cars](https://www.kaggle.com/datasets/jessicali9530/stanford-cars-dataset)
* [FGVC Aircraft](https://www.kaggle.com/code/metamath/fgvc-aircraft)
* [Herbarium 2019](https://www.kaggle.com/competitions/herbarium-2019-fgvc6/data)
* [iNaturalist 2017](https://github.com/visipedia/inat_comp/tree/master/2017)
* [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html)
* [ImageNet-100](https://www.image-net.org/)

> 📌 Dataset splits follow the protocols used in [GCD](https://github.com/sgvaze/generalized-category-discovery), [OCD](https://github.com/PRIS-CV/On-the-fly-Category-Discovery) and [PHE](https://github.com/HaiyangZheng/PHE).

---

## 💾 Checkpoints

Pretrained checkpoints will be released soon!

---

## 🚀 Training

To train the model using AGE:

```bash
python main.py
```

You may customize the training by modifying the `args` inside `main.py`

---

## 🎨 t-SNE Visualization

Below are the t-SNE visualizations of our features:

<p float="left">
  <img src="assets/tsne_ground_truth.gif" width="45%" alt="Ground Truth" />
  <img src="assets/tsne_prediction.gif" width="45%" alt="AGE Predictions" />
</p>

* **Left:** Ground truth labels.  
* **Right:** Predictions by AGE.  

## ✏️ Citation

If you find our paper and code useful in your research, please consider giving a star and citation:

```BibTeX
@inproceedings{
li2026adaptive,
title={Adaptive Gaussian Expansion for On-the-fly Category Discovery},
author={Chunming Li and Shidong Wang and Haofeng Zhang},
booktitle={ICLR},
year={2026}
}
```

## 🙏 Acknowledgements

Our implementation builds upon:

* [OCD (On-the-Fly Category Discovery)](https://github.com/PRIS-CV/On-the-fly-Category-Discovery)
* [PHE (Progressive Hierarchical Expansion)](https://github.com/HaiyangZheng/PHE)

We thank the authors of these repositories for their valuable open-source contributions.

---
