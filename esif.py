import numpy as np
import cv2
import matplotlib.pyplot as plt

EPSILON = 1e-8


def esif_mu(a, b, c, d, k: float = 1.0) -> float:
    if k < 0:
        raise ValueError("k must be non-negative")

    a = float(a)
    b = float(b)
    c = float(c)
    d = float(d)

    diff1 = (a - b) ** 2
    diff2 = (c - d) ** 2

    numerator = k * diff2 + 1.0
    denominator = k * (diff1 + diff2) + 2.0

    mu = numerator / (denominator + EPSILON)
    return float(np.clip(mu, 0.0, 1.0))


def esif_1d(a, b, c, d, k: float = 1.0) -> float:
    mu = esif_mu(a, b, c, d, k)
    return mu * float(b) + (1.0 - mu) * float(c)


def _finalize_grayscale_output(out):
    return np.rint(np.clip(out, 0, 255)).astype(np.uint8)


def _finalize_color_output(out):
    return np.rint(np.clip(out, 0, 255)).astype(np.uint8)


def esif_upscale_2x(image, k=1.0) -> np.ndarray:
    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError("esif_upscale_2x expects a 2D grayscale image")

    H, W = img.shape

    H2, W2 = 2 * H, 2 * W
    out = np.zeros((H2, W2), dtype=np.float32)

    # gan diem goc
    out[0::2, 0::2] = img

    # noi suy hang ngang
    for r in range(H):
        row = 2 * r

        for c in range(W - 1):
            a_col = max(2 * c - 2, 0)
            b_col = 2 * c
            c_col = 2 * c + 2
            d_col = min(2 * c + 4, W2 - 2)

            a = out[row, a_col]
            b = out[row, b_col]
            c_ = out[row, c_col]
            d = out[row, d_col]

            out[row, 2 * c + 1] = esif_1d(a, b, c_, d, k=k)

        out[row, W2 - 1] = out[row, W2 - 2]

    # noi suy hang doc
    for c in range(W):
        col = 2 * c

        for r in range(H - 1):
            a_row = max(2 * r - 2, 0)
            b_row = 2 * r
            c_row = 2 * r + 2
            d_row = min(2 * r + 4, H2 - 2)

            a = out[a_row, col]
            b = out[b_row, col]
            c_ = out[c_row, col]
            d = out[d_row, col]

            out[2 * r + 1, col] = esif_1d(a, b, c_, d, k=k)

        out[H2 - 1, col] = out[H2 - 2, col]

    # noi suy tam
    for r in range(H - 1):
        for c in range(W - 1):
            center_row = 2 * r + 1
            center_col = 2 * c + 1

            # noi suy ngang
            a_col = max(2 * c - 2, 0)
            b_col = 2 * c
            c_col = 2 * c + 2
            d_col = min(2 * c + 4, W2 - 2)

            a_h = out[center_row, a_col]
            b_h = out[center_row, b_col]
            c_h = out[center_row, c_col]
            d_h = out[center_row, d_col]

            z_horiz = esif_1d(a_h, b_h, c_h, d_h, k=k)

            # noi suy hang dọc
            a_row = max(2 * r - 2, 0)
            b_row = 2 * r
            c_row = 2 * r + 2
            d_row = min(2 * r + 4, H2 - 2)

            a_v = out[a_row, center_col]
            b_v = out[b_row, center_col]
            c_v = out[c_row, center_col]
            d_v = out[d_row, center_col]

            z_vert = esif_1d(a_v, b_v, c_v, d_v, k=k)

            # tam
            out[center_row, center_col] = 0.5 * (z_horiz + z_vert)

    out[H2 - 1, 1::2] = out[H2 - 2, 1::2]
    out[1::2, W2 - 1] = out[1::2, W2 - 2]
    out[H2 - 1, W2 - 1] = out[H2 - 2, W2 - 2]

    return _finalize_grayscale_output(out)


def esif_upscale_color_2x(bgr_img, k=1.0, mode="channel") -> np.ndarray:
    if mode == "channel":
        return esif_upscale_channel_2x(bgr_img, k=k)

    if mode != "luminance":
        raise ValueError("mode must be 'channel' or 'luminance'")

    img = np.asarray(bgr_img, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("esif_upscale_color_2x expects a BGR image with 3 channels")

    guide = cv2.cvtColor(np.asarray(bgr_img), cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = guide.shape
    H2, W2 = 2 * H, 2 * W

    guide_out = np.zeros((H2, W2), dtype=np.float32)
    out = np.zeros((H2, W2, 3), dtype=np.float32)

    guide_out[0::2, 0::2] = guide
    out[0::2, 0::2] = img

    for r in range(H):
        row = 2 * r

        for c in range(W - 1):
            a_col = max(2 * c - 2, 0)
            b_col = 2 * c
            c_col = 2 * c + 2
            d_col = min(2 * c + 4, W2 - 2)

            mu = esif_mu(
                guide_out[row, a_col],
                guide_out[row, b_col],
                guide_out[row, c_col],
                guide_out[row, d_col],
                k=k,
            )

            guide_out[row, 2 * c + 1] = mu * guide_out[row, b_col] + (1.0 - mu) * guide_out[row, c_col]
            out[row, 2 * c + 1] = mu * out[row, b_col] + (1.0 - mu) * out[row, c_col]

        guide_out[row, W2 - 1] = guide_out[row, W2 - 2]
        out[row, W2 - 1] = out[row, W2 - 2]

    for c in range(W):
        col = 2 * c

        for r in range(H - 1):
            a_row = max(2 * r - 2, 0)
            b_row = 2 * r
            c_row = 2 * r + 2
            d_row = min(2 * r + 4, H2 - 2)

            mu = esif_mu(
                guide_out[a_row, col],
                guide_out[b_row, col],
                guide_out[c_row, col],
                guide_out[d_row, col],
                k=k,
            )

            guide_out[2 * r + 1, col] = mu * guide_out[b_row, col] + (1.0 - mu) * guide_out[c_row, col]
            out[2 * r + 1, col] = mu * out[b_row, col] + (1.0 - mu) * out[c_row, col]

        guide_out[H2 - 1, col] = guide_out[H2 - 2, col]
        out[H2 - 1, col] = out[H2 - 2, col]

    for r in range(H - 1):
        for c in range(W - 1):
            center_row = 2 * r + 1
            center_col = 2 * c + 1

            a_col = max(2 * c - 2, 0)
            b_col = 2 * c
            c_col = 2 * c + 2
            d_col = min(2 * c + 4, W2 - 2)

            mu_h = esif_mu(
                guide_out[center_row, a_col],
                guide_out[center_row, b_col],
                guide_out[center_row, c_col],
                guide_out[center_row, d_col],
                k=k,
            )
            z_horiz_guide = mu_h * guide_out[center_row, b_col] + (1.0 - mu_h) * guide_out[center_row, c_col]
            z_horiz = mu_h * out[center_row, b_col] + (1.0 - mu_h) * out[center_row, c_col]

            a_row = max(2 * r - 2, 0)
            b_row = 2 * r
            c_row = 2 * r + 2
            d_row = min(2 * r + 4, H2 - 2)

            mu_v = esif_mu(
                guide_out[a_row, center_col],
                guide_out[b_row, center_col],
                guide_out[c_row, center_col],
                guide_out[d_row, center_col],
                k=k,
            )
            z_vert_guide = mu_v * guide_out[b_row, center_col] + (1.0 - mu_v) * guide_out[c_row, center_col]
            z_vert = mu_v * out[b_row, center_col] + (1.0 - mu_v) * out[c_row, center_col]

            guide_out[center_row, center_col] = 0.5 * (z_horiz_guide + z_vert_guide)
            out[center_row, center_col] = 0.5 * (z_horiz + z_vert)

    guide_out[H2 - 1, 1::2] = guide_out[H2 - 2, 1::2]
    guide_out[1::2, W2 - 1] = guide_out[1::2, W2 - 2]
    guide_out[H2 - 1, W2 - 1] = guide_out[H2 - 2, W2 - 2]

    out[H2 - 1, 1::2] = out[H2 - 2, 1::2]
    out[1::2, W2 - 1] = out[1::2, W2 - 2]
    out[H2 - 1, W2 - 1] = out[H2 - 2, W2 - 2]

    return _finalize_color_output(out)


def esif_upscale_luminance_2x(bgr_img, k=1.0) -> np.ndarray:
    return esif_upscale_color_2x(bgr_img, k=k, mode="luminance")


def esif_upscale_channel_2x(bgr_img, k=1.0) -> np.ndarray:
    b, g, r = cv2.split(bgr_img)
    b_up = esif_upscale_2x(b, k)
    g_up = esif_upscale_2x(g, k)
    r_up = esif_upscale_2x(r, k)
    return cv2.merge([b_up, g_up, r_up])


if __name__ == "__main__":
    img = cv2.imread("test_images/lenna.png", cv2.IMREAD_GRAYSCALE)

    up_k1 = esif_upscale_2x(img, k=1.0)
    up_k3 = esif_upscale_2x(img, k=3.0)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 3, 1)
    plt.title("Original")
    plt.imshow(img, cmap="gray")
    plt.axis("off")
    plt.subplot(1, 3, 2)
    plt.title("ESIF k=1")
    plt.imshow(up_k1, cmap="gray")
    plt.axis("off")
    plt.subplot(1, 3, 3)
    plt.title("ESIF k=3")
    plt.imshow(up_k3, cmap="gray")
    plt.axis("off")
    plt.tight_layout()
    plt.show()
