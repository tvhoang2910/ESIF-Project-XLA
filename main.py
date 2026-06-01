import numpy as np
import cv2
import argparse
import matplotlib.pyplot as plt
import torch
import csv
import esif
import nedi
import iqa_epi
import iqa_psnr
import iqa_ssim
import iqa_gmsd
import os
import shutil


def match_target_shape(image, target_shape):
    target_h, target_w = target_shape
    h, w = image.shape[:2]

    if (h, w) == (target_h, target_w):
        return image

    if h >= target_h and w >= target_w:
        return image[:target_h, :target_w]

    return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def prepare_benchmark_image(image, target_shape):
    image = match_target_shape(image, target_shape)

    if image.dtype != np.uint8:
        image = np.rint(np.clip(image, 0, 255)).astype(np.uint8)

    return image


def nedi_predict_color_2x(bgr_img, m=4):
    channels = [nedi.EDI_predict(channel, m, 2) for channel in cv2.split(bgr_img)]
    return cv2.merge(channels)


def print_metric_scores(title, scores):
    lines = [f"===== {title} ====="]
    for method, value in scores.items():
        lines.append(f"{method}: {value}")
    print("\n".join(lines))


def compute_file_metric(metric_name, metric_fn, img_ref_path, img_test_path, device):
    try:
        return float(metric_fn(img_ref_path, img_test_path, device).item())
    except Exception as exc:
        raise RuntimeError(f"Failed to compute {metric_name} for '{img_test_path}': {exc}") from exc


def compute_array_metric(metric_name, metric_fn, img_ref, img_test, method_name):
    try:
        return float(metric_fn(img_ref, img_test))
    except Exception as exc:
        raise RuntimeError(f"Failed to compute {metric_name} for method '{method_name}': {exc}") from exc


def write_metrics_csv(csv_path, rows, include_gmsd=False):
    fieldnames = ["method", "psnr", "ssim", "epi"]
    if include_gmsd:
        fieldnames.append("gmsd")

    parent_dir = os.path.dirname(csv_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            csv_row = {key: row.get(key, "") for key in fieldnames}
            writer.writerow(csv_row)


def to_display_image(image, is_color):
    if is_color:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def main():
    parser = argparse.ArgumentParser(description="ESIF")
    parser.add_argument("input", help="input image path")
    parser.add_argument("output", help="output directory for visualizations")
    parser.add_argument("--k", type=float, default=0.8, help="edge sensitivity")
    parser.add_argument("--color", action="store_true", help="read input as color and benchmark on RGB images")
    parser.add_argument(
        "--rgb-mode",
        choices=["channel", "luminance"],
        default="channel",
        help="ESIF color mode: independent RGB channels or luminance-guided weights",
    )
    parser.add_argument("--no-nedi", action="store_true", help="skip NEDI benchmark to reduce runtime")
    parser.add_argument("--csv", help="path to save metrics CSV (default: output_dir/metrics.csv)")
    args = parser.parse_args()

    # ===== SET UP =====
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Device: {device}")

    # ===== INPUT =====
    read_flag = cv2.IMREAD_COLOR if args.color else cv2.IMREAD_GRAYSCALE
    img = cv2.imread(args.input, read_flag)
    if img is None:
        raise FileNotFoundError(f"Can not find image: {args.input}")
    h, w = img.shape[:2]
    print(img.shape)

    # ===== PREPROCESS =====
    img_blur = cv2.GaussianBlur(img, (5, 5), sigmaX=1, sigmaY=1, borderType=cv2.BORDER_REFLECT)
    img_lr = img_blur[::2, ::2]

    # ===== INTERPOLATION =====
    nearest = prepare_benchmark_image(cv2.resize(img_lr, (w, h), interpolation=cv2.INTER_NEAREST), (h, w))
    bilinear = prepare_benchmark_image(cv2.resize(img_lr, (w, h), interpolation=cv2.INTER_LINEAR), (h, w))
    bicubic = prepare_benchmark_image(cv2.resize(img_lr, (w, h), interpolation=cv2.INTER_CUBIC), (h, w))

    if args.color:
        esif_img = prepare_benchmark_image(esif.esif_upscale_color_2x(img_lr, k=args.k, mode=args.rgb_mode), (h, w))
    else:
        esif_img = prepare_benchmark_image(esif.esif_upscale_2x(img_lr, k=args.k), (h, w))

    methods = {
        "nearest": nearest,
        "bilinear": bilinear,
        "bicubic": bicubic,
        "esif": esif_img,
    }

    if not args.no_nedi:
        if args.color:
            nedi_img = prepare_benchmark_image(nedi_predict_color_2x(img_lr, m=4), (h, w))
        else:
            nedi_img = prepare_benchmark_image(nedi.EDI_predict(img_lr, 4, 2), (h, w))
        methods["nedi"] = nedi_img

    # ===== SAVE RESULT =====
    save_dir = "results"
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    os.makedirs(save_dir)

    for method_name, image in methods.items():
        cv2.imwrite(os.path.join(save_dir, f"{method_name}.png"), image)

    print(f"Saved images to folder: {save_dir}")

    # ===== IQA EVAL =====
    metric_rows = []
    for method_name, image in methods.items():
        image_path = os.path.join(save_dir, f"{method_name}.png")
        metric_rows.append({
            "method": method_name,
            "psnr": compute_file_metric("PSNR", iqa_psnr.calc_psnr, args.input, image_path, device),
            "ssim": compute_file_metric("SSIM", iqa_ssim.calc_ssim, args.input, image_path, device),
            "epi": compute_array_metric("EPI", iqa_epi.calc_epi, img, image, method_name),
        })

    display_names = {
        "nearest": "Nearest",
        "bilinear": "Bilinear",
        "bicubic": "Bicubic",
        "esif": "ESIF",
        "nedi": "NEDI",
    }

    psnr_scores = {display_names[row["method"]]: row["psnr"] for row in metric_rows}
    ssim_scores = {display_names[row["method"]]: row["ssim"] for row in metric_rows}
    epi_scores = {display_names[row["method"]]: row["epi"] for row in metric_rows}

    # === PSNR ===
    print_metric_scores("PSNR↑", psnr_scores)
    print_metric_scores("SSIM↑", ssim_scores)
    print_metric_scores("EPI↑", epi_scores)

    os.makedirs(args.output, exist_ok=True)
    csv_path = args.csv if args.csv else os.path.join(args.output, "metrics.csv")
    write_metrics_csv(csv_path, metric_rows)
    print(f"Saved metrics CSV to: {csv_path}")

    # === GMSD ===
    # gmsd1 = iqa_gmsd.calc_gmsd(args.input, "results/nearest.png", device)
    # gmsd2 = iqa_gmsd.calc_gmsd(args.input, "results/bilinear.png", device)
    # gmsd3 = iqa_gmsd.calc_gmsd(args.input, "results/bicubic.png", device)
    # gmsd4 = iqa_gmsd.calc_gmsd(args.input, "results/esif.png", device)
    # gmsd5 = iqa_gmsd.calc_gmsd(args.input, "results/nedi.png", device)
    # print(
    #     f"===== GMSD⬇️  =====\nNearest: {gmsd1.item()}\nBilinear: {gmsd2.item()}\nBicubic: {gmsd3.item()}\nESIF: {gmsd4.item()}\nNEDI: {gmsd5.item()}")

    # ===== VISUALIZATION =====
    images = [img, esif_img]
    labels = ["Origin", "ESIF"]
    if "nedi" in methods:
        images.append(methods["nedi"])
        labels.append("NEDI")

    num_images = len(images)
    fig, axes = plt.subplots(1, num_images, figsize=(3 * num_images, 4))

    for ax, im, label in zip(axes, images, labels):
        ax.imshow(to_display_image(im, args.color), cmap=None if args.color else "gray")
        ax.set_title(label, fontsize=16)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(args.output, "hkt.png"), dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
