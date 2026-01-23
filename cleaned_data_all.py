import os
import shutil
import random
import vtk
from vtk.util.numpy_support import vtk_to_numpy
import numpy as np
import torch
import os, glob
import numpy as np
import torch
import vtk
from vtk.util.numpy_support import vtk_to_numpy
from torch_geometric.data import Data


# Function to print all arrays in the given vtkDataSet
def print_arrays(data):
    # Print point data arrays
    point_data = data.GetPointData()
    print("Point Data Arrays:")
    for i in range(point_data.GetNumberOfArrays()):
        array = point_data.GetArray(i)
        if array:
            print(f"Array {i}: {array.GetName()}")

    # Print cell data arrays
    cell_data = data.GetCellData()
    print("\nCell Data Arrays:")
    for i in range(cell_data.GetNumberOfArrays()):
        array = cell_data.GetArray(i)
        if array:
            print(f"Array {i}: {array.GetName()}")

    # Print field data arrays
    field_data = data.GetFieldData()
    print("\nField Data Arrays:")
    for i in range(field_data.GetNumberOfArrays()):
        array = field_data.GetArray(i)
        if array:
            print(f"Array {i}: {array.GetName()}")
            print(array.shape)


def read_unstructured_grid(filename: str):
    """
    Robustly read legacy .vtk UnstructuredGrid.
    Falls back to GenericDataObjectReader if needed.
    """
    # Prefer the specific reader for legacy UnstructuredGrid
    reader = vtk.vtkUnstructuredGridReader()
    reader.SetFileName(filename)
    reader.Update()
    out = reader.GetOutput()
    if out is not None and out.GetNumberOfPoints() > 0:
        return out

    # Fallback: generic reader
    gen = vtk.vtkGenericDataObjectReader()
    gen.SetFileName(filename)
    gen.Update()
    data_obj = gen.GetOutput()
    if data_obj is None or data_obj.GetPointData() is None:
        raise RuntimeError(f"Unreadable or empty VTK: {filename}")
    return data_obj  # may be polydata/etc., but still has point data


# read_unstructured_grid(filename)

def extract_point_arrays_and_coords(vtk_obj, array_names):
    """
    Returns:
      coords: (N,3) float64 numpy array of XYZ
      arrays: dict {name: np.ndarray of shape (N, C_i)} (missing -> None)
      n_pts:  int number of points
    """
    # --- coords
    if vtk_obj.GetPoints() is None:
        raise RuntimeError("VTK object has no points.")
    coords_vtk = vtk_obj.GetPoints().GetData()  # vtkDataArray
    coords = vtk_to_numpy(coords_vtk)           # (N,3)

    # --- point arrays
    pd = vtk_obj.GetPointData()
    arrays = {}
    for name in array_names:
        arr = pd.GetArray(name)
        arrays[name] = vtk_to_numpy(arr) if arr is not None else None

    return coords, arrays, coords.shape[0]

def make_features(coords, arrays, names_for_x, include_coords_in_x=True, dtype=np.float32):
    """
    Build feature matrix x and target y from dict of arrays + coords.

    Args:
      coords: (N,3)
      arrays: dict with keys found in names_for_x + 'Output displacement' (target)
      names_for_x: list of array names to include in x (e.g., 
                   ['Initial displacement','Tool displacement','Tool flag'])
      include_coords_in_x: if True, prepend coords to x
      dtype: output dtype

    Returns:
      x: (N, D) np.ndarray
      y: (N, C_y) np.ndarray (uses 'Output displacement' by default)
    """
    # Build X
    feats = []
    if include_coords_in_x:
        feats.append(coords)

    for nm in names_for_x:
        arr = arrays.get(nm, None)
        if arr is None:
            raise KeyError(f"Required feature array '{nm}' missing.")
        # Ensure 2D shape (N, C)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        feats.append(arr)

    x = np.concatenate(feats, axis=1).astype(dtype)

    # Build Y = Output displacement
    # y_arr = arrays.get('Output displacement', None)
    y_arr = arrays.get('Kelvinlets Displacement', None)
    if y_arr is None:
        # raise KeyError("Target array 'Output displacement' missing.")
        raise KeyError("Target array 'Kelvinlets Displacement' missing.")
    if y_arr.ndim == 1:
        y_arr = y_arr.reshape(-1, 1)
    y = y_arr.astype(dtype)

    return x, y


def parse_ab_from_name(fname: str):
    # expecting "sol_a_b.vtk"
    base = os.path.basename(fname)
    if not base.startswith("sol_") or not base.endswith(".vtk"):
        return None
    core = base[:-4]  # remove .vtk
    parts = core.split("_")
    if len(parts) != 3:
        return None
    try:
        a = int(parts[1])
        b = int(parts[2])
        return a, b
    except ValueError:
        return None


def load_vtk_dir(
    vtk_dir: str,
    array_names_for_x,
    include_coords_in_x=True,
    return_pyg=False,
    extract_meta = False,
    vtk_files = None,
):
    """
    Scans `vtk_dir` for *.vtk, builds (x,y) or PyG Data list and metadata.

    Returns:
      list_x, list_y (if return_pyg=False)  OR  list_data (if return_pyg=True)
      metadata: list of dicts with {"a":..., "b":..., "file": ...}
    """
    if vtk_files is None:
        files = sorted(glob.glob(os.path.join(vtk_dir, "*.vtk")))
        if not files:
            raise SystemExit(f"No .vtk files in {vtk_dir}")
    else:
        files = vtk_files

    out_x, out_y, out_data, metas = [], [], [], []
    for fn in files:
        if extract_meta:
            ab = parse_ab_from_name(fn)
            meta = {"file": os.path.basename(fn)}
            if ab is not None:
                meta["a"], meta["b"] = ab

            meta_t = {"a": meta.get("a", None), "b": meta.get("b", None), "file": meta["file"]}
            metas.append(meta_t)

        vtk_obj = read_unstructured_grid(fn)
        # coords, arrays, n = extract_point_arrays_and_coords(vtk_obj,
        #     array_names=set(array_names_for_x) | {"Output displacement"})

        coords, arrays, n = extract_point_arrays_and_coords(vtk_obj,
            array_names=set(array_names_for_x) | {"Kelvinlets Displacement"})

        x_np, y_np = make_features(coords, arrays, array_names_for_x, include_coords_in_x)
        # meta_t = {"a": meta.get("a", None), "b": meta.get("b", None), "file": meta["file"]}

        if return_pyg:
            data = to_pyg(coords, x_np, y_np, meta=meta_t)
            out_data.append(data)
        else:
            out_x.append(torch.from_numpy(x_np))
            out_y.append(torch.from_numpy(y_np))

        # metas.append(meta_t)

    if return_pyg:
        return out_data, metas
    
    if extract_meta:
        out_x, out_y, metas
    else:
        return out_x, out_y


def to_pyg(coords, x, y, meta=None):

    pos = torch.from_numpy(coords.astype(np.float32))
    x_t = torch.from_numpy(x)
    y_t = torch.from_numpy(y)
    data = Data(x=x_t, y=y_t, pos=pos)
    if meta is not None:
        # store (a,b) or any dict of metadata on the object
        for k, v in meta.items():
            setattr(data, k, v)
    return data


# Choose what goes into X (besides coords)
array_names_for_x = [
    # "Initial displacement",
    # "Tool displacement",
    # "Tool flag",
    # "Output displacement",
    # "Fixed boundary flag"
    # "Deleted Elements",# will be reshaped to (N,1) if 1D
    # add others if you like, e.g. "Deleted Elements"
    "Deleted Vertices",
    # "Kelvinlets Displacement",
    "Tool Flag",
    "Input Tool Displacement",
]

# (A) Plain tensors:
# list_x, list_y, metadata = load_vtk_dir(
#     vtk_dir,
#     array_names_for_x=array_names_for_x,
#     include_coords_in_x=True,    # if False, coords only in PyG's pos (when return_pyg=True)
#     return_pyg=False,
#     extract_meta=False,
# )

x_folder = './x_files'
y_folder = './y_files'

if os.path.isdir(x_folder):
    print(f"Path {x_folder} Exists")
else:
    print(f"Path {x_folder} doesn't exists, creating...")
    os.mkdir(x_folder)

if os.path.isdir(y_folder):
    print(f"Path {y_folder} Exists")
else:
    print(f"Path {y_folder} doesn't exists, creating...")
    os.mkdir(y_folder)


percentage = 0.1
# for s in range(1,4):
for s in [3]:
    for i in range(11):
        all_files = []
        if (s == 2 and i == 0):
            continue
        if i == 5:
            print(f"/home/public/LEAP_Cut/dataset/set{s}/Solutions{i}")
            continue
        file_path = f"/home/public/LEAP_Cut/dataset/set{s}/Solutions{i}"
        files = os.listdir(file_path)
        # subset = files[:int(len(files) * percentage)]
        # subset = files[:1]
        subset = files
        for f in subset:
            if not f.endswith(".vtk"):
                print(f"File {f} is not a .vtk file, skipped.")
                continue
            else:
                filename = os.path.join(file_path,f)
                all_files.append(filename)
        
        list_x, list_y = load_vtk_dir(
            vtk_dir = '',
            array_names_for_x=array_names_for_x,
            include_coords_in_x=True,    # if False, coords only in PyG's pos (when return_pyg=True)
            return_pyg=False,
            extract_meta=False,
            vtk_files=all_files,
        )

        # print(len(list_x))
        # print(len(list_y))

        # print(len(all_files))

        for j, x in enumerate(list_x):
            torch.save(x, f'x_files/x_set{s}_sol{i}_{j}.pth')

        for j, y in enumerate(list_y):
            torch.save(y, f'y_files/y_set{s}_sol{i}_{j}.pth')

        print(f"Saved {len(all_files)} files from Set {s} Solutions {i}")