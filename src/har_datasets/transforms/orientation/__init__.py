"""Orientation: signals that do not depend on it, and rotating and aligning devices.

* :mod:`.invariant`: orientation-free accelerometer signals (``vertical_horizontal``, ``add_tilt``)
* :mod:`.rotation`: turning every sensor of a device together (``rotate``), checking them (``gyro_agreement``)
* :mod:`.alignment`: estimating the rotations that align devices (``align`` -> ``Alignment``)

**Invariant signals.** Devices are worn in different orientations across datasets (and slip during recordings).
Projecting acceleration onto the estimated gravity direction (:func:`vertical_horizontal`) gives components that
do not depend on how the device is rotated about it; :func:`add_tilt` gives the device's pitch and roll.

**Rotating devices.** A device (one placement) can carry several tri-axial sensors: accelerometer, gyroscope,
magnetometer, and signals derived from them (``acc_body``, ``acc_lp``, jerk ``dx/dy/dz``). They share one body, so
wearing the device differently rotates every one of them by the same rotation ``R``: each measured vector ``v``
becomes ``R v``. :func:`rotate` does exactly that, for every vector of a placement at once, so the sensors stay
consistent with each other. Only proper rotations (determinant +1) are allowed: a mirror (one axis flipped) is
not a way of wearing a device, and the gyroscope would then disagree with the accelerometer and magnetometer
about which way the device turns (angular velocity is an axial vector). :func:`gyro_agreement` measures that
agreement on real data.

**Aligning devices.** :func:`align` estimates, for each session, subject or dataset, the rotation that brings its
devices into a reference frame: the frame most of the target's own groups share, or another dataset's. It
compares moments that turn with the device (the direction of gravity, the covariances of the accelerometer and
gyroscope and their cross-covariance) over the 24 rotations that map axes onto axes (multiples of 90 degrees),
then refines the best few over every rotation. The result is an :class:`Alignment`: rotations as data, applied
with :meth:`Alignment.apply` to a dataset or to windows. Labels are read only on the reference (training) side: the
target's rotations come from all its samples.
"""

from har_datasets.core.channels import VECTOR_AXES
from har_datasets.transforms.orientation.alignment import (
    Alignment,
    Samples,
    SessionLayout,
    Signature,
    align,
    distance,
    estimate_rotation,
    signatures,
)
from har_datasets.transforms.orientation.invariant import add_tilt, vertical_horizontal
from har_datasets.transforms.orientation.rotation import (
    FRAME_MODALITIES,
    By,
    Rotations,
    as_rotation,
    cube_rotations,
    device_vectors,
    gyro_agreement,
    in_device_frame,
    rotate,
    rotation_angle,
)

__all__ = [
    "FRAME_MODALITIES",
    "VECTOR_AXES",
    "Alignment",
    "By",
    "Rotations",
    "Samples",
    "SessionLayout",
    "Signature",
    "add_tilt",
    "align",
    "as_rotation",
    "cube_rotations",
    "device_vectors",
    "distance",
    "estimate_rotation",
    "gyro_agreement",
    "in_device_frame",
    "rotate",
    "rotation_angle",
    "signatures",
    "vertical_horizontal",
]
