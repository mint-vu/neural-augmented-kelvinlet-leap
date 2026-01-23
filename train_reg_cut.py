import torch
from torch import nn
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader
import numpy as np
from collections import defaultdict
from tqdm import tqdm
import argparse
import os
from KelvinletPhysics import *
from data_generator import *
from train_utils import feature_transform_regularizer, deformation_capture_mean
import pyvista as pv
from data_preprocessing import preprocess
from pointnet import PointNetfeat

def calculate_stats(data_ids=list(range(1,15))):
    path_to_fem = "./SingleInteractionPts/Pereira, Kyvia - SingleInteractionPts/"
    all_fem_paths = sorted(os.listdir(path_to_fem))
    data_ids = data_ids
    cnt = 0

    all_fem_filtered_paths = []
    for f in all_fem_paths:
        idx = int(f.split("_")[-2].replace("mesh", ""))
        if idx in data_ids:
            all_fem_filtered_paths.append(f)

    # all_fem_meshes = [pv.read(os.path.join(path_to_fem, d)) for d in all_fem_filtered_paths[:2]]
    all_x = []
    all_y = []
    for fem_path in tqdm(all_fem_filtered_paths):
        try:
            mesh = pv.read(os.path.join(path_to_fem, fem_path))
        except Exception:
            print(f"Error in file: {fem_path}")
            cnt += 1
            continue
    # for mesh in all_fem_meshes:
        fem_mesh = mesh.point_data
        x = torch.cat([torch.tensor(fem_mesh['Coordinates']), # Nx3
                        torch.tensor(fem_mesh['DeletedVertices']).unsqueeze(-1), 
                        torch.tensor(fem_mesh['Input Displacement'])], dim=1)
        y = torch.tensor(fem_mesh['Output Displacement'])
        all_x.append(x)
        all_y.append(y)

    x = torch.stack(all_x, dim=0)
    y = torch.stack(all_y, dim=0)
    print(cnt)
    print(x.shape)
    print(y.shape)
    y[(x[..., 3].bool())] = 0.0

    device = "cuda"
    x_no_del = torch.cat([x[..., 0:3], x[..., 4:]], dim=-1)
    x_mean = x_no_del.view(-1, x_no_del.shape[-1]).mean(dim=0)
    x_std = x_no_del.view(-1, x_no_del.shape[-1]).std(dim=0)
    y_mean = y.view(-1, y.shape[-1]).mean(dim=0)
    y_std = y.view(-1, y.shape[-1]).std(dim=0)

    return x_mean, x_std, y_mean, y_std

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, path_to_meshes, path_to_graph_dists, mesh_nodes, path_to_deleted, path_to_fem,  batch_size, device, data_ids):
        self.path_to_meshes = path_to_meshes
        self.path_to_graph_dists = path_to_graph_dists
        self.mesh_nodes = mesh_nodes
        self.batch_size = batch_size
        self.device = device
        self.path_to_deleted = path_to_deleted
        self.path_to_fem = path_to_fem

        # load all meshes
        all_meshes_paths = sorted(
            f for f in os.listdir(self.path_to_meshes)
            if f.startswith("surf_mesh") and f.endswith(".vtk")
        )


        self.all_meshes = [pv.read(os.path.join(self.path_to_meshes, m)) for m in all_meshes_paths]


        # load deleted vertices
        all_deleted_verts_paths = sorted(
            f for f in os.listdir(self.path_to_deleted)
            # if f.startswith("mesh_del_") and f.endswith(".vtk")
            if f.startswith("mesh") and f.endswith(".vtk")
        )

        self.all_deleted_verts = [pv.read(os.path.join(self.path_to_deleted, d)).point_data['Deleted Vertices'] for d in all_deleted_verts_paths]

        # load graph distances
        all_graph_dist_paths = sorted(os.listdir(self.path_to_graph_dists))

        self.all_graph_dists = [np.load(os.path.join(self.path_to_graph_dists, d)) for d in all_graph_dist_paths]

        # load FEM files
        all_fem_paths = sorted(os.listdir(self.path_to_fem))

        all_fem_filtered_paths = []
        self.all_fem_indices = []
        for f in all_fem_paths:
            idx = int(f.split("_")[-2].replace("mesh", ""))
            if idx in data_ids:
                all_fem_filtered_paths.append(f)
                self.all_fem_indices.append(idx)

        self.all_fem_meshes = []
        for d in all_fem_filtered_paths:
            full_path = os.path.join(self.path_to_fem, d)
            if os.path.getsize(full_path) > 0:
                fem = pv.read(full_path)
                self.all_fem_meshes.append(fem)
            else:
                continue


        self.kp = KelvinletPhysics(mesh_nodes.cpu().numpy(), mode=0)  # return displacement
        self.N = mesh_nodes.shape[0]

    def __len__(self):
        return len(self.all_fem_meshes)
    
    def __getitem__(self, index):
        fem_mesh = self.all_fem_meshes[index].point_data
        x = torch.cat([torch.tensor(fem_mesh['Coordinates']),
                       torch.tensor(fem_mesh['Input Displacement']),
                       torch.tensor(fem_mesh['DeletedVertices']).unsqueeze(-1)
                       ], dim=1)
        y = torch.tensor(fem_mesh['Output Displacement'], requires_grad=False)
        
        
        idx = self.all_fem_indices[index]
        surface_mesh = self.all_meshes[idx]
        graph_dist = torch.from_numpy(self.all_graph_dists[idx]).to(self.device, dtype=torch.float32)
        if idx == 0:
            deleted_verts_int = np.zeros(13085)
        else:
            deleted_verts_int = self.all_deleted_verts[idx]
    

        generator = MeshDisplacementGenerator(
            surface_mesh.point_data['coordinates'],
            surface_mesh.point_data['Normals'],
            surface_mesh.point_data['Map M to N'],
            displacement_range=(-0.02, 0.07),  # in meters (-2cm to 7cm)
            max_cone_angle=np.pi/4,  # 45 degrees cone,
            boundary1 = surface_mesh.point_data['boundary1'],
            boundary2 = surface_mesh.point_data['boundary2'],
            boundary3 = surface_mesh.point_data['boundary3'],
            boundary4 = surface_mesh.point_data['boundary4'],
            boundary5 = surface_mesh.point_data['boundary5'],
            deleted_vertices = deleted_verts_int,
        ) 

        deleted_verts = deleted_verts_int.astype(bool)
        # y[torch.tensor(fem_mesh['DeletedVertices'].astype(bool))] = 0.0

        # Generate displacement batch
        x_test, flags_test = generator.generate_batch(self.batch_size)
        x_test = torch.tensor(x_test, device=self.device, dtype=torch.float32)
        flags_test = torch.tensor(flags_test, device=self.device, dtype=torch.float32).unsqueeze(-1)

        pred_2 = [
            self.kp.getSolution(
                self.mesh_nodes[flags_test[b].squeeze(-1) > 0].cpu().numpy(),  # Fix mask shape
                x_test[b, flags_test[b].squeeze(-1) > 0].cpu().numpy(),    # Fix mask shape
                graph_dist = graph_dist[:, flags_test[b].squeeze(-1) > 0].cpu().numpy(),
            ) 
            for b in range(self.batch_size)
        ] 

        y_pred2 = torch.from_numpy(np.array(pred_2[0])).to(self.device, dtype=torch.float32)

        coords_expanded = self.mesh_nodes.unsqueeze(0).expand(self.batch_size, -1, -1)

        # Prepare x_test
        if idx != 0:
            x_test = torch.cat([coords_expanded.squeeze(0), x_test.squeeze(0), torch.from_numpy(deleted_verts_int).to(self.device, dtype=torch.float32).unsqueeze(-1)], dim=-1)
        else:
            x_test = torch.cat([coords_expanded.squeeze(0), x_test.squeeze(0)], dim=-1)

        return x, y, x_test, y_pred2, flags_test, deleted_verts

def train_test(save_name, device, num_epochs=511, lr=5e-4, weight_decay=5e-5, opt='adam', milestones=[150, 300, 400], gamma=0.1, batch_size=16):

    # Enable multi-GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_gpus = torch.cuda.device_count()
    # print(f"Using {num_gpus} GPUs")

    assert batch_size % num_gpus == 0, "Batch size must be divisible by number of GPUs"

    # Preprocess and get the datasets and scaler parameters
    # train_dataset, test_dataset, x_mean, x_std, y_mean, y_std = preprocess(device=device)
    # x_mean, x_std, y_mean, y_std = [t.to(device, dtype=torch.float32) for t in (x_mean, x_std, y_mean, y_std)]

    x_mean, x_std, y_mean, y_std = calculate_stats(data_ids=[1])
    x_mean, x_std, y_mean, y_std = x_mean.to(device, dtype=torch.float32), x_std.to(device, dtype=torch.float32), y_mean.to(device, dtype=torch.float32), y_std.to(device, dtype=torch.float32)

    # x_mean, x_std = torch.load('x_stats_cut_reg.pth')['mean'].to(device, dtype=torch.float32), torch.load('x_stats_cut_reg.pth')['std'].to(device, dtype=torch.float32)
    # y_mean, y_std = torch.load('y_stats_cut_reg.pth')['mean'].to(device, dtype=torch.float32), torch.load('y_stats_cut_reg.pth')['std'].to(device, dtype=torch.float32)
    
    # Load mesh data
    mesh_nodes = torch.from_numpy(np.load('./Meshes/coords.npy')).to(device, dtype=torch.float32)

    train_dataset = CustomDataset(path_to_meshes="./Meshes/",
                                  path_to_graph_dists='./GraphDistances/',
                                  mesh_nodes=mesh_nodes,
                                  path_to_deleted="./New_Meshes",
                                  path_to_fem="./SingleInteractionPts/Pereira, Kyvia - SingleInteractionPts/",
                                  batch_size=1, device=device, data_ids=[1])
    
    
    test_dataset = CustomDataset(path_to_meshes="./Meshes/",
                                path_to_graph_dists='./GraphDistances/',
                                mesh_nodes=mesh_nodes,
                                path_to_deleted="./New_Meshes",
                                path_to_fem="./SingleInteractionPts/Pereira, Kyvia - SingleInteractionPts/",
                                batch_size=1, device=device, data_ids=[4])

    # Initialize model and wrap with DataParallel
    model = PointNetfeat()
    model.to(device)

    # Loss criterion
    criterion = nn.MSELoss()

    # Optimizer setup
    optimizer_cls = Adam if opt == 'adam' else SGD
    optimizer = optimizer_cls(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=gamma)

    # Track metrics
    epochMetrics = defaultdict(list)

    # Data loaders
    loader_train = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    loader_test = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # for i in range(4):
    #     max_val = 0.0
    #     for x, y, _, _, _, _ in loader_train:
    #         max_y = y.abs().max() 
    #         if max_y > max_val:
    #             max_val = max_y
    #     print(max_val)

    
    # Training loop
    for epoch in tqdm(range(num_epochs), desc="Training Progress"):
        model.train()
        phase = 'train'
        log_def_mean = []

        for x, y, x_test, y_pred2, flags_test, deleted_verts  in loader_train:
            x, y = x.to(device, dtype=torch.float32), y.to(device, dtype=torch.float32)
            # print(y.abs().max())
            x_test, y_pred2 = x_test.to(device, dtype=torch.float32), y_pred2.to(device, dtype=torch.float32)

            # x_test = (x_test - x_mean[:10]) / x_std[:10]
            x_test[..., :6] = (x_test[..., :6] - x_mean) / x_std

            # Forward pass
            yhat_pred2, _ = model(x_test)
            y_pred2 = (y_pred2 - y_mean) / y_std

            # Process original batch
            x[..., :6] = (x[..., :6] - x_mean) / x_std  # Normalize x
            y = (y - y_mean) / y_std  # Normalize y
            y_pred1, trans_feat = model(x)

            # Compute losses
            loss1 = criterion(y_pred1, y)# + 0.01 * feature_transform_regularizer(trans_feat, device=device)
            loss2 = criterion(yhat_pred2, y_pred2)
            loss = loss1 + loss2

            # print(f"loss FEM: {loss1}, loss KL: {loss2}")

            # Backpropagation and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Metrics calculation
            y_inv = y * y_std + y_mean
            y_pred_inv = y_pred1 * y_std + y_mean
            log_def_mean.append(deformation_capture_mean(y_pred_inv, y_inv))

        # Aggregate training metrics
        epochMetrics[f'{phase}_def_avg'].append(np.mean(log_def_mean))

        # Evaluation phase
        model.eval()
        phase = 'test'
        log_def_mean = []

        with torch.no_grad():
            for x, y, x_test, y_pred2, flags_test, deleted_verts in loader_test:
                x, y = x.to(device, dtype=torch.float32), y.to(device, dtype=torch.float32)
                x[..., :6] = (x[..., :6] - x_mean) / x_std
                y = (y - y_mean) / y_std

                y_pred, trans_feat = model(x)
                y_inv = y * y_std + y_mean
                y_pred_inv = y_pred * y_std + y_mean
                log_def_mean.append(deformation_capture_mean(y_pred_inv, y_inv))
        
        # Aggregate test metrics
        epochMetrics[f'{phase}_def_avg'].append(np.mean(log_def_mean))

        scheduler.step()

        print(f"Epoch {epoch}:, Loss: {loss.item()}")

        if epoch % 10 == 0:
            print(f"Epoch {epoch}:")
            print(f"  Train Def. Avg: {epochMetrics['train_def_avg'][-1]:.4f}")
            print(f"  Test Def. Avg:  {epochMetrics['test_def_avg'][-1]:.4f}")

    # Save model and optimizer state
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, save_name)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_name", type=str, default="saved_model_reg_cut.pth")
    parser.add_argument("--device", type=str, default="cuda")
    
    args = parser.parse_args()
    train_test(args.save_name, args.device)
