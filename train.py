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
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler

from train_utils import (
    deformation_capture_mean,
    deformation_capture_max,
    deformation_capture_median,
    feature_transform_regularizer,
)
from data_preprocessing import preprocess, custom_preprocess
from pointnet import PointNetfeat


def train_test(save_name, device, local_rank, num_epochs=100,
               lr=1e-4, weight_decay=5e-5, opt='adam', milestones=[30, 60, 80], gamma=0.1, batch_size=16,
               x_data_name='x_set.pth', y_data_name='y_set.pth'):

    # Preprocess and get the datasets and scaler parameters
    # train_dataset, test_dataset, x_mean, x_std, y_mean, y_std = preprocess(device=device, x_data_name=x_data_name, y_data_name = y_data_name)
    train_dataset, test_dataset, x_mean, x_std, y_mean, y_std = custom_preprocess()
    x_mean, x_std, y_mean, y_std = [t.to(device).float() for t in (x_mean, x_std, y_mean, y_std)]
    
    # Initialize model
    model = PointNetfeat().to(device)

    model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    
    # Loss criterion
    criterion = nn.MSELoss()

    # Optimizer setup
    optimizer_cls = Adam if opt == 'adam' else SGD
    optimizer = optimizer_cls(model.parameters(), lr=lr,weight_decay = 5e-5)
    scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=gamma)

    # Track metrics
    epochMetrics = defaultdict(list)

    # Data loaders
    ## loader_train = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    ## distributed data
    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    loader_train = DataLoader(train_dataset, batch_size=batch_size, pin_memory=True, num_workers=4, sampler=train_sampler)

    loader_test = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Training loop
    for epoch in range(num_epochs):
        train_sampler.set_epoch(epoch)
        model.train()
        phase = 'train'
        
        log_def_mean, log_def_max, log_def_med = [], [], []

        # Training batch
        for x, y in tqdm(loader_train):
            x, y = x.to(device).float(), y.to(device).float()
            x = (x - x_mean) / x_std  # Normalize x
            y = (y - y_mean) / y_std  # Normalize y

            y_pred, trans_feat = model(x.float())
            
            # Add regularization and compute total loss
            loss = criterion(y_pred, y) + 0.01 * feature_transform_regularizer(trans_feat, device=device)
            
            y_inv = y * y_std + y_mean  # Inverse transform y
            y_pred_inv = y_pred * y_std + y_mean  # Inverse transform y_pred
            
            # Backpropagation and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if dist.get_rank() == 0:
                log_def_mean.append(deformation_capture_mean(y_pred_inv, y_inv))

        if dist.get_rank() == 0:
            # Aggregate metrics for training phase
            epochMetrics[f'{phase}_def_avg'].append(np.mean(log_def_mean))


        # Testing loop
        if dist.get_rank() == 0:
            model.eval()
            phase = 'test'

            log_def_mean, log_def_max, log_def_med = [], [], []

            with torch.no_grad():
                for x, y in loader_test:
                    x, y = x.to(device).float(), y.to(device).float()
                    x = (x - x_mean) / x_std  # Normalize x
                    y = (y - y_mean) / y_std  # Normalize y

                    y_pred, trans_feat = model(x.float())
                    # Compute metrics
                    y_inv = y * y_std + y_mean  # Inverse transform y
                    y_pred_inv = y_pred * y_std + y_mean  # Inverse transform y_pred

                    log_def_mean.append(deformation_capture_mean(y_pred_inv, y_inv))
            
            # Aggregate metrics for testing phase
            epochMetrics[f'{phase}_def_avg'].append(np.mean(log_def_mean))

        scheduler.step()

        if epoch % 10 == 0:
            if dist.get_rank() == 0:
                print(f"Def Avg. acc [train]: {epochMetrics['train_def_avg'][-1]:.2f}")
                print(f"Def Avg. acc [test]: {epochMetrics['test_def_avg'][-1]:.2f}")

                # Save model and optimizer state
                torch.save({
                    'model_state_dict': model.module.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                }, save_name)

                print("Model saved")

    torch.distributed.barrier()

    # # Save model and optimizer state
    # torch.save({
    #     'model_state_dict': model.state_dict(),
    #     'optimizer_state_dict': optimizer.state_dict(),
    # }, save_name)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_name", type=str, default = "saved_model_tmp.pth")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--x_data_name", type=str, default="x_set.pth")
    parser.add_argument("--y_data_name", type=str, default="y_set.pth")
    
    parser.add_argument('--local_rank', '--local-rank', type=int, required=True)
    args = parser.parse_args()

    torch.cuda.set_device(args.local_rank)
    torch.distributed.init_process_group(backend='nccl', init_method='env://')

    train_test(args.save_name, args.device, local_rank=args.local_rank, x_data_name = args.x_data_name, y_data_name = args.y_data_name)
