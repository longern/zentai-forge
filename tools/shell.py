"""Build a closed fabric surface around GNM Body v4_0's neutral template.
No weights or identity components are read. Requires numpy, scipy, vtk.
Run from repo root. Coordinates in centimetres, Y up, Z toward front.
"""

import sys
import numpy as np
from scipy.ndimage import gaussian_filter, binary_fill_holes
from scipy.sparse import coo_matrix, csgraph
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk, numpy_to_vtkIdTypeArray


def polydata(vertices, faces):
    source = vtk.vtkPolyData()
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(vertices, deep=True))
    cells = vtk.vtkCellArray()
    cells.SetCells(
        len(faces),
        numpy_to_vtkIdTypeArray(
            np.c_[np.full(len(faces), 3), faces].astype(np.int64).ravel(), deep=True
        ),
    )
    source.SetPoints(points)
    source.SetPolys(cells)
    return source


def garment(path, *, atlas=False):
    with np.load(path, allow_pickle=False) as data:
        p = data["template_vertex_positions"].astype(float) * 100
        f = data["triangles"]
        skin = (
            data["vertex_groups"][list(data["vertex_group_names"]).index("skin")] > 0.5
        )
    tri = f[skin[f].all(axis=1)]
    # Bring the arms in slightly, keeping the hands clear of the hips.
    x, y, z = p.T
    t = np.clip((abs(x) - 15.1 + (y - 136) * 0.09) / 10, 0, 1)
    angle = -np.radians(16) * t * t * (3 - 2 * t)
    u, w = abs(x) - 17.6, y - 137.1
    p[:, 0] = np.sign(x) * (17.6 + u * np.cos(angle) - w * np.sin(angle))
    p[:, 1] = 137.1 + w * np.cos(angle) + u * np.sin(angle)
    # Voxelize only the outer component. Close small creases, mouth, toes,
    # ears and nostrils underneath the suit. Preserve separate gloved fingers.
    source = polydata(p, tri)
    bounds = (-60, -3, -19)
    step = 0.2
    dims = (600, 885, 205)
    stencil = vtk.vtkPolyDataToImageStencil()
    stencil.SetInputData(source)
    stencil.SetOutputOrigin(*bounds)
    stencil.SetOutputSpacing(step, step, step)
    stencil.SetOutputWholeExtent(0, dims[0] - 1, 0, dims[1] - 1, 0, dims[2] - 1)
    stencil.Update()
    volume = vtk.vtkImageStencilToImage()
    volume.SetInputConnection(stencil.GetOutputPort())
    volume.SetInsideValue(255)
    volume.SetOutsideValue(0)
    volume.SetOutputScalarTypeToUnsignedChar()
    volume.Update()
    img = volume.GetOutput()
    data = vtk_to_numpy(img.GetPointData().GetScalars()).reshape(*dims[::-1])
    for i in range(742, 885):
        data[:, i, :] = binary_fill_holes(data[:, i, :]) * 255
    # A smooth mask on the hood, a continuous toe box and no small creases
    # at the seat and crotch. Vary blur with height.
    data[:] = gaussian_filter(data, 0.88)
    for low, high, sigma, x0, x1 in [
        (0, 64, 3, 140, 460),
        # Only reproduce the original narrow filter window for UV indexing.
        # The garment needs >4 sigma padding to avoid reflected hip ridges.
        (368, 459, 4.5, 200, 400) if atlas else (368, 459, 4.5, 165, 435),
        (732, 885, 3.1, 210, 390),
        (515, 682, 2.1, 196, 404),
    ]:
        part = data[:, low:high, x0:x1]
        smooth = gaussian_filter(part, sigma)
        t = np.minimum(
            1, np.minimum(np.arange(high - low), np.arange(high - low)[::-1]) / 16
        )
        part[:] = part + (smooth * 1.075 - part) * t[:, None]
    img.Modified()
    contour = vtk.vtkFlyingEdges3D()
    contour.SetInputData(img)
    contour.SetValue(0, 117.5)
    contour.ComputeNormalsOff()
    contour.Update()
    connected = vtk.vtkPolyDataConnectivityFilter()
    connected.SetInputConnection(contour.GetOutputPort())
    connected.SetExtractionModeToLargestRegion()
    clean = vtk.vtkCleanPolyData()
    clean.SetInputConnection(connected.GetOutputPort())
    clean.Update()
    dec = vtk.vtkQuadricDecimation()
    dec.SetInputConnection(clean.GetOutputPort())
    dec.SetTargetReduction(1 - 47000 / clean.GetOutput().GetNumberOfCells())
    dec.Update()
    out = dec.GetOutput()
    v = vtk_to_numpy(out.GetPoints().GetData()).astype(float)
    f = vtk_to_numpy(out.GetPolys().GetData()).reshape(-1, 4)[:, 1:].copy()
    adj = coo_matrix(
        (np.ones(f.size), (f.ravel(), np.roll(f, 1, axis=1).ravel())),
        shape=(len(v), len(v)),
    ).tocsr()
    print(
        "body",
        len(v),
        len(f),
        "Euler",
        len(v) - len(f) / 2,
        "boundary",
        (adj - adj.T).nnz,
        "max",
        adj.max(),
        "components",
        csgraph.connected_components(adj)[0],
    )
    adj = adj.multiply(1 / adj.sum(axis=1))
    for a in [0.46, -0.48] * 5 + [0.34]:
        v += a * (adj @ v - v)
    v[:, 1] -= v[:, 1].min()
    print("range", v.min(axis=0), v.max(axis=0))
    return v, f


def register_hips(atlas, faces, surface, triangles):
    """Sample the padded surface on the published ZF-Atlas-3 topology.

    Decimating the corrected volume directly changes vertex IDs and UV cuts
    globally. Only project the lateral hip bands affected by the filter, in
    bind space, and leave the other body parts exactly as they were.
    """
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(polydata(surface, triangles))
    locator.BuildLocator()
    fitted = atlas.copy()
    x, y, _ = atlas.T
    band = (abs(x) > 15) & (abs(x) < 27) & (y > 68) & (y < 92)
    cell, sub, distance = vtk.reference(0), vtk.reference(0), vtk.reference(0.0)
    for i in np.flatnonzero(band):
        locator.FindClosestPoint(atlas[i], fitted[i], cell, sub, distance)

    def normals(points):
        a, b, c = points[faces].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    if np.any((normals(atlas) * normals(fitted)).sum(axis=1) <= 0):
        raise ValueError("Hip registration inverted a triangle")
    return fitted


if __name__ == "__main__":
    atlas, f = garment(sys.argv[1], atlas=True)
    v = register_hips(atlas, f, *garment(sys.argv[1]))
    np.savez(sys.argv[2], v=v, f=f, atlas=atlas)
