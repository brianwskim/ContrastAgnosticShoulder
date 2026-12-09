# ContrastAgnosticShoulder (CAS)

> **Citation:** If you use this model or workflow in your research, please cite 2 publications:<br>
> Kim et al. (_n.d._). _Under Review_. doi:TBC<br>
> Isensee et al. (2021). [doi:10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z)

<div align="center">

| Region of Interest (ROI) | Class |
| :--- | :---: |
| Supraspinatus (*SSP*) | 1 |
| Subscapularis (*SSC*) | 2 |
| Infraspinatus (*ISP*) | 3 |
| Teres Minor (*TMin*) | 4 |
| Deltoid (*Delt*) | 5 |
| Teres Major (*TMaj*) | 6 |
| Scapula (*Scap*) | 7 |
| Clavicle (*Clav*) | 8 |
| Humerus (*Hum*) | 9 |
| Triceps Brachii (*Tri*) | 10 |
| Upper Trapezius (*UT*) | 11 |
| Biceps Brachii + Coracobrachialis (*Bi*) | 12 |

</div>

---
## 0. Preface
This is a streamlined guide for using the contrast-agnostic shoulder segmentation model for MRI and CT datasets. If you wish to view the dataset preparation script or bash scripts used in the study, refer to the [ContrastAgnosticShoulder](./ContrastAgnosticShoulder/) folder within this repo.


## 1. Installation

### 1.1. Downloads

1. [3D Slicer](https://download.slicer.org/) and/or [ITK-SNAP](http://www.itksnap.org/pmwiki/pmwiki.php?n=Downloads.SNAP4), to view and check NIfTI images and segmentations.
2. [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install) (or [Anaconda](https://www.anaconda.com/download)), to manage the Python environment.
3. [PyTorch](https://pytorch.org/get-started/locally/), set up for your hardware: CUDA 13.4 (if available) for an NVIDIA GPU, Version 2.5.0 is installed in step 1.2.
4. [dcm2niix](https://github.com/rordenlab/dcm2niix), to convert DICOM series to compressed NIfTI (`.nii.gz`). It is installed from [conda-forge](https://anaconda.org/conda-forge/dcm2niix) in step 1.2.

### 1.2. Environment setup

Open Terminal (macOS/Linux) or Anaconda PowerShell Prompt (Windows) and run each command in order:

```bash
conda activate
conda create -n cas python=3.11.8
conda activate cas
conda install -c conda-forge dcm2niix
pip install nnunetv2
pip install blosc2
pip install SimpleITK==2.2.1
pip install torch==2.5.0
pip install acvl_utils==0.2.3
pip install numpy==1.26.4
pip install huggingface_hub
```

> [!NOTE]
> Run `pip install torch==2.5.0` even if you installed PyTorch earlier. Newer versions of PyTorch do not work with this setup.
> For an NVIDIA GPU on Windows or Linux, use `pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu124` instead.

---

## 2. Dataset Preparation

1. **Convert DICOM to NIfTI.** Run `dcm2niix` with gzip compression (`-z y`). The DICOM folder always comes last without any argument flag:

   ```bash
   dcm2niix -z y -o <OUTPUT_DIR> <DICOM_DIR>
   ```

2. **Inspect images.** Open the converted `.nii.gz` volumes in 3D Slicer or ITK-SNAP to check orientation and image quality, and to choose the series to segment.

3. **Format filenames.** Add `_0000` before the file extension of every input scan (e.g., `subject01_0000.nii.gz`), and put all of them in one input folder.

4. **Clean the folder.** Delete hidden system files (such as `.DS_Store` or `._subject01_0000.nii.gz` on macOS) from the input folder before running inference.
   - Without this, nnUNetv2_predict gets confused
   - To show hidden files, press `Cmd + Shift + .` in macOS Finder. In Windows File Explorer, choose **View → Show → Hidden items**.
   - Or delete them from the command line on macOS/Linux:

     ```bash
     find /path/to/input_dir -maxdepth 1 -type f -name ".*" -delete
     ```

---

## 3. Inference

### 3.1. Download the pre-trained model ([brianwskim/cas_v1.0](https://huggingface.co/brianwskim/cas_v1.0))

1. Start Python inside the active `cas` environment:

   ```bash
   python
   ```

2. Download the model files into a folder called `cas_v1.0`:

   ```python
   from huggingface_hub import snapshot_download

   snapshot_download(repo_id="brianwskim/cas_v1.0", local_dir="cas_v1.0")
   ```
> [!NOTE]
> You can change the local_dir where you want to save the models folder. This
> will be the MODEL_DIR you specify later to run inference.

3. Exit Python before running the prediction commands:

   ```python
   exit()
   ```

The `cas_v1.0` folder now contains `plans.json`, `dataset.json` and `fold_all/checkpoint_final.pth`.

### 3.2. Run nnU-Net prediction

| Argument | Description | Example |
| :--- | :--- | :--- |
| `INPUT_DIR` | Folder containing the `_0000.nii.gz` input images | `Downloads/test/images` |
| `OUTPUT_DIR` | Folder where the predicted label maps will be saved | `Downloads/test/labels` |
| `MODEL_DIR` | Path to the downloaded `cas_v1.0` model folder | `cas_v1.0` |

Run the command that matches your hardware, replacing `INPUT_DIR`, `OUTPUT_DIR` and `MODEL_DIR` with your paths:

- **NVIDIA GPU**

  ```bash
  nnUNetv2_predict_from_modelfolder -f all -i <INPUT_DIR> -o <OUTPUT_DIR> -m <MODEL_DIR>
  ```

- **Apple Silicon**

  ```bash
  nnUNetv2_predict_from_modelfolder -f all -device mps -i <INPUT_DIR> -o <OUTPUT_DIR> -m <MODEL_DIR>
  ```

- **CPU only**

  ```bash
  nnUNetv2_predict_from_modelfolder -f all -device cpu -i <INPUT_DIR> -o <OUTPUT_DIR> -m <MODEL_DIR>
  ```

If you run into out-of-memory (OOM) errors, try add -npp 1 *or* -nps 1. This will be significantly slower, but it will make the model usable.

> [!IMPORTANT]
> Always inspect the predicted segmentations overlaid on the original scans in 3D Slicer or ITK-SNAP to check anatomical accuracy before any quantitative analysis.
