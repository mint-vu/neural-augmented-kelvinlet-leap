## Data Generation

The original .vtk files are available here: <a href="https://drive.google.com/drive/folders/1AR8Pf4ljsa1i3ofeaynaXOoncZOSWmKY?usp=drive_link">VTK files (Google Drive folder)</a>

Running the command below generates `.pth` files from the original `.vtk` files and saves the resulting x and y tensors in "./x_files" and ".y_files" directories respectively:

```bash
python clean_data_all.py
```

* The generated files require ~205Gbs of memory.

## Train to predict Kelvinlets displacements
The command below will normalize the data and train a model on cut meshes to predict Kelvinlets displacements. The code supports multiple GPUs. 

```bash
CUDA_VISIBLE_DEVICES=<gpu ids> python -m torch.distributed.launch --nproc_per_node=<num of gpus> train.py
```

Example on 4 GPUs:
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --nproc_per_node=4 train.py
```

## Train with Kelvinlents Regularization on cut meshes
`python train_reg_cut.py` trains a model with FEM solutions and Kelvinlets regularization for single-point interactions. It requires access to cut meshes, FEM solution files and graph distances. 

