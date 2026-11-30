
# Hierarchical Model for image classification
This repository provides a Python library for training and evaluating hierarchical CNN for image classification. It includes implementations of flat CNN models and branch CNN (BCNN) architectures that leverage hierarchical structures.

## 📂 Content 

**Library modules**: 
* `samples_setup.py`: Defines and customizes the PyTorch `Dataset` and `HierDataset` classes for loading and processing images for training.
* `model_setup.py`: Defines and customizes the PyTorch `Model` for training and running inference on flat CNN models using DenseNet121 or ResNet50 architectures.
* `bcnn_setup.py`: Defines and customizes the PyTorch `BCNN_Model` for training and running inference on branch convolutional neural networks based on VGG16, ResNet50 or DenseNet121 architectures.
* `extra_functions.py`: Contains utility functions for environment set-up and post-processing routines.  

**Data analysis**:

For both datasets (Plankton-WHOI and Zooplankton-MNR):
* `summarize_data.ipynb`: Explores and visualizes the dataset.
* `train_baseline.py`:  Trains a baseline CNN with final-node class labels. 
* `train_bcnn.py`:  Trains a BCNN with 2 or 3 levels. 
* `get_baseline_results.ipynb`: Examines results from flat CNN models.
* `get_bcnn_results.ipynb`: Examines results from BCNN models.

For Zooplankton-MNR dataset:
* `pre_process_data.ipynb`: Pre-processes samples by cropping mosaics into individual images and saving them in the corresponding directories.
* `tune_bcnn.py`: Hyperparameter tuning for the BCNN. Runs a grid search saves the best configuration, and retrains two models with the best hyperparameters: an evaluation model, and a production model intended for deployment.
* `dataset_overview.ipynb`: Builds the dataset overview figure (hierarchy tree, number of images per level-3 class, and share of each class's images per lake) using the same classes and 3-level hierarchy as `train_bcnn.py`.
* `bcnn_results_figures.ipynb`: Produces the final figures for the model selected by `tune_bcnn.py` (per-level metrics table, accuracy per level with 95% confidence intervals, F1 per class, confusion matrices, and the level up to which each class is correctly classified).
* `Inference.ipynb`: Shows how to load a trained BCNN and classify new images, enforcing hierarchical consistency across levels (example image: `bosmina_example.jpg`).
* `dashboard/`: Interactive Streamlit app for exploring the class distribution of the dataset across the hierarchy. Run it with `streamlit run app.py` from the `dashboard/` directory; it requires `streamlit`, `plotly` and `pandas`.

## 🔧 Installation and setup

1. If working on cluster or module system load python in your environment
```
module load python
```
2. Install `InformedML-CV` by : 
```
pip install git+https://github.com/sofiar/InformedML-CV.git
```
3. Install `hierclassifier` by : 
```
pip install git+https://github.com/sofiar/HierNet.git
```
4. Install the dependencies:
   * Core library and training scripts: `torch`, `torchvision`, `numpy`, `Pillow`
   * Analysis notebooks: `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib` (used in `pre_process_data.ipynb`)
   * Dashboard: `streamlit`, `plotly`, `pandas`

   ```
   pip install torch torchvision numpy pillow pandas matplotlib seaborn scikit-learn joblib streamlit plotly
   ```
   Note that `InformedML-CV` (step 2) provides the `modular` package used by `model_setup.py` and `bcnn_setup.py` for the training engine.

5. Download the pre-trained weights: the backbone networks (VGG16, ResNet50 and DenseNet121) are initialized with weights pre-trained on [ImageNet](https://www.image-net.org/), as provided by `torchvision`. The library loads them from local files in a `pre_trained_weights/` directory, which is not tracked in this repository:
   * `densenet121-a639ec97.pth`
   * `resnet50-0676ba61.pth`
   * `vgg16-397923af.pth`

   These are the standard `torchvision` ImageNet checkpoints and can be downloaded, for example, with:
   ```
   mkdir -p pre_trained_weights
   wget -P pre_trained_weights https://download.pytorch.org/models/densenet121-a639ec97.pth
   wget -P pre_trained_weights https://download.pytorch.org/models/resnet50-0676ba61.pth
   wget -P pre_trained_weights https://download.pytorch.org/models/vgg16-397923af.pth
   ```


## 🤗 Deployed model

The production BCNN model for the Zooplankton-MNR dataset (DenseNet121 backbone, 3 levels, trained with the best hyperparameters found by `tune_bcnn.py`) is deployed as an interactive app on Hugging Face. You can upload a zooplankton image and get the predicted class at each level of the hierarchy.

* **App (Hugging Face Space):** [https://huggingface.co/spaces/sofiaruizsuarez/Hierarchical-ZoopClassifier](LINK_TO_SPACE)
* **Model weights (Hugging Face Hub):** [https://huggingface.co/spaces/sofiaruizsuarez/Hierarchical-ZoopClassifier/tree/main/Weights](LINK_TO_MODEL)


## 📊 Datasets
The hierarchical classification methods implemented in this library were applied to the following datasets:

### a. Zooplankton-MNR
The dataset used here was provided by the Ministry of Natural Resources and Forestry (Ontario, Canada) and it contains pre-labeled images of freshwater zooplankton collected using FlowCam devices. The hierarchical models were constructed following the hierarchy structure outlined below:

<p align="center">
<img width="480" height="270" alt="ZooplanktonChart" src="https://github.com/user-attachments/assets/f21945a8-4cce-44a9-9fc3-6ff8b0b4ab8d" />
</p>



### b. Plankton-WHOI
This dataset was built from a subset of the original dataset [WHOI-Plankton dataset (2006 to 2014)](https://darchive.mblwhoilibrary.org/collections/aad045e7-1fcf-5650-82ee-c62bd604d225). It contains marine plankton images. The hierarchical models were constructed following the hierarchy structure outlined below: 

<p align="center">
<img width="480" height="270" alt="Flow chart" src="https://github.com/user-attachments/assets/9b633f49-46eb-4e3d-aff7-598aa8cb225e" />
</p>


## 📄 References
Zhu, X., & Bain, M. (2017). B-CNN: Branch Convolutional Neural Network for Hierarchical Classification. ArXiv, abs/1709.09890.


