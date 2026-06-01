from iqa_pyiqa import calc_metric

def calc_psnr(img_ref, img_test, device):
    return calc_metric("psnry", img_ref, img_test, device)

