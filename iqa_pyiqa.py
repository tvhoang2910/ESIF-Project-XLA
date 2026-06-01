from functools import lru_cache

import pyiqa


@lru_cache(maxsize=None)
def get_metric(metric_name: str, device: str):
    return pyiqa.create_metric(metric_name, device=device)


def calc_metric(metric_name: str, img_ref, img_test, device):
    metric = get_metric(metric_name, str(device))
    return metric(img_test, img_ref)
