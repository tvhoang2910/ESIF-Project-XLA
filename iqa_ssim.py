from iqa_pyiqa import calc_metric


def calc_ssim(img_ref, img_test, device):
    return calc_metric("ssim", img_ref, img_test, device)
