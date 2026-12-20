"""Read a local NIfTI volume and prepare a display copy on the project's MNI grid."""
import gzip
import io
import math
import zlib

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from task03_1.s4_qc import nifti_to_sitk


MAX_BYTES = 256 * 1024 * 1024


def read_volume(payload):
    if payload.startswith(b"\x1f\x8b"):
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(payload)) as stream:
                payload = stream.read(MAX_BYTES + 1)
        except (OSError, EOFError, zlib.error) as exc:
            raise ValueError("無法解壓縮 MRI，請確認檔案完整。") from exc
    if len(payload) > MAX_BYTES:
        raise ValueError("解壓縮後的影像需小於 256 MB。")

    header_class = {b"n+1\x00": nib.Nifti1Header, b"n+2\x00": nib.Nifti2Header}
    kind = header_class.get(payload[4:8]) or header_class.get(payload[344:348])
    if kind is None:
        raise ValueError("請選擇 NIfTI 格式的 .nii 或 .nii.gz 檔案。")
    stream = io.BytesIO(payload)
    header = kind.from_fileobj(stream)
    shape = header.get_data_shape()
    if len(shape) < 3 or min(shape[:3]) < 2 or any(n != 1 for n in shape[3:]):
        raise ValueError("請選擇單一 3D 腦部 MRI。")
    dtype = header.get_data_dtype()
    if dtype.kind not in "iuf" or math.prod(shape) > 64 * 1024**2:
        raise ValueError("請使用單通道的 3D 灰階影像，最多 6,710 萬個體素。")
    offset = header.get_data_offset()
    if offset < kind.sizeof_hdr + 4 or offset + math.prod(shape) * dtype.itemsize > len(payload):
        raise ValueError("影像資料不完整，請檢查 NIfTI 檔案。")
    code = int(header["sform_code"]) or int(header["qform_code"])
    if code == 0:
        raise ValueError("檔案缺少空間座標，無法確認影像方向。")
    affine = header.get_best_affine()
    units = header.get_xyzt_units()[0]
    affine[:3] *= {"meter": 1000, "micron": 0.001}.get(units, 1)
    if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-6:
        raise ValueError("影像座標無效。")
    volume = header.data_from_fileobj(stream).reshape(shape[:3]).astype(np.float32)
    if not np.isfinite(volume).all() or volume.min() == volume.max():
        raise ValueError("影像缺少有效的灰階資料。")
    return volume, affine, code


def register_affine(fixed, moving):
    transform = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.AffineTransform(3), sitk.CenteredTransformInitializerFilter.GEOMETRY
    )
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=48)
    method.SetMetricSamplingStrategy(method.REGULAR)
    method.SetMetricSamplingPercentage(0.2, seed=42)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetShrinkFactorsPerLevel([4, 2, 1])
    method.SetSmoothingSigmasPerLevel([3, 1, 0])
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=0.005, numberOfIterations=80)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetInitialTransform(transform, inPlace=True)
    method.Execute(fixed, moving)
    matrix = np.asarray(transform.GetMatrix()).reshape(3, 3)
    if not np.isfinite(method.GetMetricValue()) or np.linalg.det(matrix) <= 0:
        raise ValueError("無法對齊影像，請改用已配準的 MRI。")
    return transform


def prepare_mri(payload, reference, grid, brain):
    volume, affine, code = read_volume(payload)
    if code == 4 and volume.shape == grid.shape and np.allclose(affine, grid.affine, atol=1e-4):
        aligned = volume
        message = "已載入標準空間影像。"
    else:
        fixed = nifti_to_sitk(reference, grid.affine)
        moving = nifti_to_sitk(volume, affine)
        if code == 4:
            transform = sitk.Transform(3, sitk.sitkIdentity)
            message = "已依影像的標準空間座標對齊。"
        else:
            transform = register_affine(fixed, moving)
            message = "已初步配準至標準腦圖，請核對解剖位置。"
        resampled = sitk.Resample(moving, fixed, transform, sitk.sitkLinear, 0.0)
        aligned = sitk.GetArrayFromImage(resampled).transpose(2, 1, 0)

    low, high = np.percentile(aligned[brain], [0.5, 99.9])
    if high <= low:
        raise ValueError("標準腦圖範圍內缺少可辨識影像，請檢查配準。")
    if aligned.min() >= 0 and 128 <= aligned.max() <= 255:
        display = aligned
    else:
        display = np.clip((aligned - low) * (255 / (high - low)), 0, 255)
    return display.astype(np.uint8), message
