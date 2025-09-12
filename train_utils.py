import torch
import torch.nn as nn


def cuda2numpy(Tensor, device):
    return Tensor.detach().cpu().numpy()

def df2cuda(df):
    return torch.from_numpy(np.array(df)).to(device)

def deformation_capture_mean(predicted, ground_truth):
    # Calculate the error vectors
    error_vectors = predicted - ground_truth
    
    # Calculate the magnitude of each error vector
    error_magnitudes = torch.norm(error_vectors, dim=1)
    
    # Calculate the average magnitude of error
    d_error = torch.mean(error_magnitudes)
    
    # Calculate the magnitudes of the measured displacements
    measured_magnitudes = torch.norm(ground_truth, dim=1)
    
    # Calculate the average magnitude of measured displacement
    d_meas = torch.mean(measured_magnitudes)
    
    # Calculate the percentage of correction/capture
    percentage_correction = 100 * (1 - (d_error / d_meas))
    
    return percentage_correction.item()

def deformation_capture_max(predicted, ground_truth):
    # Calculate the error vectors
    error_vectors = predicted - ground_truth
    
    # Calculate the magnitude of each error vector
    error_magnitudes = torch.norm(error_vectors, dim=1)
    
    # Calculate the average magnitude of error
    d_error = torch.mean(error_magnitudes)
    
    # Calculate the magnitudes of the measured displacements
    measured_magnitudes = torch.norm(ground_truth, dim=1)
    
    # Calculate the average magnitude of measured displacement
    d_meas = torch.max(measured_magnitudes)
    # Calculate the percentage of correction/capture

    percentage_correction = 100 * (1 - (d_error / d_meas))
    return percentage_correction.item()
    
def deformation_capture_median(predicted, ground_truth):
    # Calculate the error vectors
    error_vectors = predicted - ground_truth
    
    # Calculate the magnitude of each error vector
    error_magnitudes = torch.norm(error_vectors, dim=1)
    
    # Calculate the average magnitude of error
    d_error = torch.mean(error_magnitudes)
    
    # Calculate the magnitudes of the measured displacements
    measured_magnitudes = torch.norm(ground_truth, dim=1)
    
    # Calculate the average magnitude of measured displacement
    d_meas = torch.median(measured_magnitudes)
    
    # Calculate the percentage of correction/capture
    percentage_correction = 100 * (1 - (d_error / d_meas))
    return percentage_correction.item()

def standard_scaler_transform(x,mean=None,std=None):
    scaled_x = (x - mean) / (std + 1e-8)
    return scaled_x

def invers_scale_transform(x,mean,std):
    inverse_scaled = x*std + mean
    return inverse_scaled

def feature_transform_regularizer(trans, device):
    d = trans.size()[1]
    batchsize = trans.size()[0]
    I = torch.eye(d)[None, :, :].to(device)
    loss = torch.mean(torch.norm(torch.bmm(trans, trans.transpose(2,1)) - I, dim=(1,2)))
    return loss