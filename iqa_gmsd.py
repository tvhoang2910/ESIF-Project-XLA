from iqa_pyiqa import calc_metric

def calc_gmsd(img_ref, img_test, device):
    return calc_metric("gmsd", img_ref, img_test, device)

