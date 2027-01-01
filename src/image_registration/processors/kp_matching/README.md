# kp_matching

## Overview

Keypoint-matching image registration built on [ImageKeypoint](https://github.com/ry-yoshida-dev/ImageKeypoint).

## Components

| Component | Description |
| --------- | ----------- |
| [`registrator.py`](./registrator.py) | Keypoint-matching registrator |
| [`parameter.py`](./parameter.py) | Keypoint-matching registration parameters |

## Examples

```python
from image_keypoint import DetectionMethod, DetectionMethodConfig, MatchingParameters

from image_registration import (
    KPMatchingRegistrationParameters,
    RegistrationMethod,
)

registration_params = KPMatchingRegistrationParameters(
    kp_detection_parameters=DetectionMethodConfig(
        DetectionMethod.ORB, {"scale_factor": 0.25}
    ),
    kp_matching_parameters=MatchingParameters(
        descriptor_kind=DetectionMethod.ORB.descriptor_kind
    ),
)
registrator = RegistrationMethod.KP_MATCHING.build_registrator(
    source_image=frame,
    registration_params=registration_params,
)
```
