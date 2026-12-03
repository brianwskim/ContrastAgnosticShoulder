# ContrastAgnosticShoulder (CAS)

> **Citation:** If using this model, please cite: [10.1016/j.jse.2024.12.033](https://doi.org/10.1016/j.jse.2024.12.033)

The **Contrast-Agnostic Shoulder (CAS)** model automates the segmentation of 12 regions of interest (ROIs) across multiple MRI contrasts (with or without fat suppression) and CT. As of December 2026, supported modalities include **T1w, PDw, intermediate-weighted, T2w, chemical shift-encoded MRI** (e.g., Dixon, mDixon, IDEAL), and **CT** (soft or bone tissue windowing).

<div align="center">

| ROI | Class |
| :--- | :---: |
| Supraspinatus, *SSP* | 1 |
| Subscapularis, *SSC* | 2 |
| Infraspinatus, *ISP* | 3 |
| Teres Minor, *TMin* | 4 |
| Deltoid, *Delt* | 5 |
| Teres Major, *TMaj* | 6 |
| Scapula, *Scap* | 7 |
| Clavicle, *Clav* | 8 |
| Humerus, *Hum* | 9 |
| Triceps Brachii, *Tri* | 10 |
| Upper Trapezius, *UT* | 11 |
| Biceps Brachii + Coracobrachialis, *Bi* | 12 |

</div>

* **Supported OS:** Linux, Windows, and macOS *(dedicated NVIDIA GPU recommended for optimal performance)*
* **Contact:** Brian Kim ([brian.kim@sydney.edu.au](mailto:brian.kim@sydney.edu.au))

> [!IMPORTANT]
> Depending on your field-of-view (FOV), some tissues may be absent from the scan, though all labels will appear in 3D Slicer as `Segment_{class}`. Always perform visual verification of all segmentation outputs.

## Installation

### Pre-CAS
1. Download **3D Slicer** for your operating system
2. Download **Miniconda**
3. Download **PyTorch** *(choose Stable, Pip, and CUDA 12.6 if available)*
4. Download **dcm2niix**
5. Prepare for DICOM-to-NIfTI conversion:
   <ol type="a">
     <li>It is important to convert the DICOM series to a compressed NIfTI format (<code>.nii.gz</code>) to follow file structure conventions and allow CAS to work properly.</li>
     <li>I recommend installing <code>dcm2niix</code> via Terminal/PowerShell:
       <ol type="i">
         <li><strong>Linux:</strong> <code>curl -fLO https://github.com/rordenlab/dcm2niix/releases/latest/download/dcm2niix_lnx.zip</code></li>
         <li><strong>macOS:</strong> <code>curl -fLO https://github.com/rordenlab/dcm2niix/releases/latest/download/macos_dcm2niix.pkg</code></li>
         <li><strong>Windows:</strong> <code>curl -fLO https://github.com/rordenlab/dcm2niix/releases/latest/download/dcm2niix_win.zip</code></li>
       </ol>
     </li>
   </ol>

### Set Up Miniconda Environment
Open Terminal or PowerShell and run each command sequentially:
```bash
conda activate
conda create -n cas python=3.11.8
conda activate cas
pip install nnunetv2
pip install blosc2
pip install SimpleITK==2.2.1
pip install torch==2.5.0  # repeat this even if you installed torch earlier
pip install acvl_utils==0.2.6
pip install numpy==1.26.4
pip install pandas==2.3.3
pip install huggingface_hub
```
Note: Yes, there is a cleaner solution with requirements.txt. This is the minimally viable product I have released.

### Dataset Preparation
1. Download your images from PACS (typically exported as a `DICOM` folder)
2. Convert DICOM to NIfTI in Terminal/PowerShell:
   ```bash
   dcm2niix -z y -o {path/to/output/folder} {path/to/DICOM/folder}
   ```
   <ol type="a">
     <li>The final argument is positional, so do not prefix it with a <code>-{letter}</code> flag—always place the DICOM folder path at the very end.</li>
   </ol>
3. Identify which `.nii.gz` file corresponds to the image you wish to segment
   <ol type="a">
     <li>You can inspect the <code>.nii.gz</code> files in 3D Slicer.</li>
   </ol>
4. Append `_0000` to the filename of each image you wish to segment *(e.g., `subject01_0000.nii.gz`)*
5. Move all images to be segmented into a single input folder
   <ol type="a">
     <li>Check for and delete any hidden files from the folder:
       <ol type="i">
         <li><strong>macOS:</strong> <code>CMD + Shift + .</code></li>
         <li><strong>Windows:</strong> <code>Ctrl + H</code></li>
         <li><strong>Terminal alternative:</strong>
           <pre><code class="language-bash">find . -maxdepth 1 -name ".*" ! -name "." ! -name ".." -type f -delete</code></pre>
         </li>
       </ol>
     </li>
   </ol>

## Run Inference via nnUNetv2

1. Download the model from Hugging Face in Python:
   ```bash
   python
   ```
   You may change local_dir to any folder where you would like to save the model
   ```python
   from huggingface_hub import snapshot_download

   snapshot_download(
       repo_id="brianwskim/cas_v1.0",
       local_dir="cas_v1.0",
   )
   ```

3. Open Terminal/PowerShell and run:
      <ol type="a">
         <li><strong>NVIDIA GPU:</strong> <code>nnUNetv2_predict_from_modelfolder -f all -i "path/to/images" -o "path/to/output" -m "path/to/models/folder"</code></li>
         <li><strong>MacOS integrated GPU:</strong> <code>nnUNetv2_predict_from_modelfolder -device mps -f all -i "path/to/images" -o "path/to/output" -m "path/to/models/folder"</code></li>
         <li><strong>CPU only:</strong> <code>nnUNetv2_predict_from_modelfolder -device cpu -f all -i "path/to/images" -o "path/to/output" -m "path/to/models/folder"</code></li>
       </ol>
   - `-i`: folder of input images, named `*_0000.nii.gz`
   - `-o`: folder where segmentations are saved
   - `-m`: model folder containing `plans.json`, `dataset.json` and `fold_all/`
  
   For example, if you have images in a folder called "test/images" in Downloads, want to save it in a folder called "test/labels" and you saved the CAS model in the default location:
   ```bash
   nnUNetv2_predict_from_modelfolder -f all -i "Downloads/test/images" -o "Downloads/test/labels" -m "cas_v1.0"
   ```
   Note: On MacOS, you would add "-device mps" as an argument
