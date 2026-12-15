"""AGR9027 Task C: ripe strawberry detection and counting (colour based).

PIPELINE (count_ripe_strawberries)
1. Colour segmentation in HSV. Red pixels (hue 0-10 or 170-180, strongly
   saturated and bright) are ripe-fruit candidates. Green (unripe) fruit never
   enters the red mask, so it is excluded automatically.
2. Mask clean-up. A closing bridges thin green calyx/leaf lines that cut across
   a berry, an opening removes speckle, and hole filling absorbs the yellow
   seeds so each fruit becomes one solid blob.
3. Semi-ripe rejection. A semi-ripe berry is red at the tip but orange/yellow
   at the shoulders, so its red blob has orange/yellow pixels attached to it
   (in a ring just outside, or as a band enclosed between two overlapping
   berries). A blob is rejected as semi-ripe when that fringe exceeds
   SEMI_RIPE_FRINGE_FRACTION of its area, or when its median hue is
   orange-red rather than deep red. The fringe brightness test is relative to
   the blob's own brightness, so it still works under uneven lighting.
   Rejected blobs are outlined yellow on the debug image.
4. Instance separation. Overlapping berries merge into one red blob, so each
   ripe blob is split into individual fruit:
   a) Colour clustering: every berry has its own shade of red, so k-means in
      Lab space finds one colour cluster per visible berry. A split is only
      accepted when the clusters differ clearly in colour, each covers a real
      share of the blob, and the boundary between them is a sharp step (a
      fruit edge) rather than a smooth shading ramp (lighting on one berry).
   b) Shape fallback: if colour cannot separate them, a distance-transform
      "waist" test splits blobs shaped like two touching circles.
5. Each counted berry gets a numbered blue circle on the debug image.

detect_strawberries(image) returns the raw detections (ripe circles,
semi-ripe outlines and per-blob colour readings) for the Trilobot script;
count_ripe_strawberries(image) is the simulator interface built on top of it.

Only OpenCV and NumPy are used, so the same file runs in the simulator, the
webcam harness and on the Trilobot's Raspberry Pi.

TUNING ON THE REAL ROBOT
All thresholds sit in the PARAMETERS block below. Run the Trilobot script with
--verbose to print each blob's median hue, brightness and orange fringe, then:
- ripe berries missed (dim light, faded print): lower RED_SAT_MIN / RED_VAL_MIN;
- pink or orange-red semi-ripe berries counted: raise RED_SAT_MIN or lower
  RIPE_MEDIAN_HUE_MAX;
- one berry counted twice: raise COLOUR_SPLIT_MIN_DELTA_E;
- touching berries counted once: lower COLOUR_SPLIT_MIN_DELTA_E.
Re-run evaluate_task_c.py after any change to check the simulator accuracy.
"""

import cv2
import numpy as np

# ----------------------------------------------------------------- PARAMETERS
# Ripe (red) colour range in OpenCV HSV (H 0-180, S and V 0-255).
RED_HUE_MAX = 10            # red = hue 0..RED_HUE_MAX ...
RED_HUE_WRAP_MIN = 170      # ... or hue RED_HUE_WRAP_MIN..180
RED_SAT_MIN = 120
RED_VAL_MIN = 70

# Orange/yellow range used to spot semi-ripe shoulders next to a red blob.
ORANGE_HUE_MAX = 35
ORANGE_SAT_MIN = 100
ORANGE_VAL_MIN = 60
# Orange fringe pixels must also be at least this bright relative to the
# blob's own red (median V). Keeps dark red/green blur pixels out while still
# working in shadow or under uneven lighting.
ORANGE_VAL_RELATIVE = 0.7
SEMI_RIPE_FRINGE_FRACTION = 0.035
# A ripe berry is deep red overall; an orange-red blob (median hue above this)
# is a turning/semi-ripe berry even without a yellow shoulder.
RIPE_MEDIAN_HUE_MAX = 7

# Smallest blob treated as fruit, as a fraction of the image area
# (0.0004 = ~120 px at 640x480, ~30 px at 320x240).
MIN_FRUIT_AREA_FRACTION = 0.0004

# Overlap separation.
MAX_FRUITS_PER_BLOB = 3
COLOUR_SPLIT_MIN_DELTA_E = 5.0      # min Lab distance between berry colours
COLOUR_SPLIT_MIN_SHARE = 0.06       # each berry must cover >= 6% of the blob
COLOUR_SPLIT_MIN_SHARPNESS = 0.15   # boundary step vs smooth shading
WAIST_SPLIT_MIN_DEPTH = 0.15        # shape fallback: waist depth / blob radius

# Debug drawing colours (BGR).
RIPE_COLOUR = (255, 0, 0)
SEMI_RIPE_COLOUR = (0, 255, 255)

_KERNEL3 = np.ones((3, 3), np.uint8)
_KERNEL5 = np.ones((5, 5), np.uint8)
_KMEANS_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)


# ------------------------------------------------------------- segmentation
def colour_masks(hsv):
    """Return (red_mask, orange_mask) as uint8 0/255 images from an HSV image."""
    red_low = cv2.inRange(hsv, (0, RED_SAT_MIN, RED_VAL_MIN), (RED_HUE_MAX, 255, 255))
    red_high = cv2.inRange(hsv, (RED_HUE_WRAP_MIN, RED_SAT_MIN, RED_VAL_MIN), (180, 255, 255))
    red = cv2.bitwise_or(red_low, red_high)
    orange = cv2.inRange(hsv, (RED_HUE_MAX + 1, ORANGE_SAT_MIN, ORANGE_VAL_MIN),
                         (ORANGE_HUE_MAX, 255, 255))
    return red, orange


def fill_holes(mask):
    """Fill every enclosed hole (seeds, highlights) in each blob."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    return filled


def ripe_blobs(red_mask, min_area):
    """Clean the red mask and return (filled_mask, labels, stats, blob ids)."""
    mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, _KERNEL5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL3)
    filled = fill_holes(mask)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
    ids = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    return filled, labels, stats, ids


def blob_distance(blob):
    """Distance transform of a blob, padded so a blob touching the window
    edge (e.g. a close-up berry filling the frame) still gets finite values."""
    padded = cv2.copyMakeBorder(blob, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return dist[1:-1, 1:-1]


# ---------------------------------------------------------- semi-ripe check
def orange_fringe_fraction(blob, all_red_filled, red_mask, orange_mask, value, min_value,
                           inner_radius):
    """Share of bright orange/yellow pixels attached to a red blob.

    Counts (a) orange pixels in a ring just outside the blob, where a
    semi-ripe berry's shoulder normally sits, and (b) orange bands enclosed by
    the blob, which happens when one semi-ripe berry overlaps another. A 5x5
    opening removes seed-sized dots from (b), so seeds on ripe fruit are never
    counted. `value` is the V channel; pixels darker than `min_value` are
    ignored (blurred red/green edges).
    """
    bright_orange = ((orange_mask > 0) & (value >= min_value)).astype(np.uint8) * 255

    size = max(3, int(inner_radius) | 1)
    ring = cv2.dilate(blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    ring = cv2.bitwise_and(ring, cv2.bitwise_not(all_red_filled))
    fringe = cv2.countNonZero(cv2.bitwise_and(ring, bright_orange))

    enclosed = cv2.bitwise_and(cv2.bitwise_and(blob, bright_orange), cv2.bitwise_not(red_mask))
    enclosed = cv2.morphologyEx(enclosed, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    fringe += cv2.countNonZero(enclosed)
    return fringe / max(1, cv2.countNonZero(blob))


def median_red_colour(hsv_roi, blob, red_mask):
    """Median hue (170-180 wrapped to -10..0) and value of the blob's red pixels."""
    pixels = hsv_roi[(blob > 0) & (red_mask > 0)].astype(np.int16)
    if len(pixels) == 0:
        return 0.0, 255.0
    hue = pixels[:, 0]
    hue[hue >= 90] -= 180
    return float(np.median(hue)), float(np.median(pixels[:, 2]))


# ------------------------------------------------------ instance separation
def colour_split(roi_bgr, blob, red_mask):
    """Split one blob into berries by colour clustering.

    Returns a list of masks (one per berry). A single-element list means the
    blob could not be split by colour.
    """
    area = cv2.countNonZero(blob)
    smooth = cv2.medianBlur(roi_bgr, 5)                     # wipes out seeds
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
    inner = cv2.erode(blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    inner = cv2.bitwise_and(inner, red_mask)                # drop rim blend and seeds
    samples = lab[inner > 0]
    if len(samples) < 50:
        return [blob]

    gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gradient = np.sqrt((gx ** 2 + gy ** 2).sum(axis=2))

    best = [blob]
    for k in range(2, MAX_FRUITS_PER_BLOB + 1):
        if len(samples) < 50 * k:
            break
        _, _, centres = cv2.kmeans(samples, k, None, _KMEANS_CRITERIA, 3,
                                   cv2.KMEANS_PP_CENTERS)
        # every pair of berry colours must be clearly different
        separations = [np.linalg.norm(centres[a] - centres[b])
                       for a in range(k) for b in range(a + 1, k)]
        if min(separations) < COLOUR_SPLIT_MIN_DELTA_E:
            break

        distances = np.stack([np.linalg.norm(lab - c, axis=2) for c in centres])
        nearest = np.argmin(distances, axis=0)
        parts = []
        for c in range(k):
            part = np.where((nearest == c) & (inner > 0), 255, 0).astype(np.uint8)
            part = cv2.morphologyEx(part, cv2.MORPH_OPEN, _KERNEL3)
            parts.append(part)
        if min(cv2.countNonZero(p) for p in parts) < COLOUR_SPLIT_MIN_SHARE * area:
            break

        # boundary sharpness: a fruit edge is a step, shading is a ramp
        sharp_ok = True
        for a in range(k):
            for b in range(a + 1, k):
                border = cv2.bitwise_and(cv2.dilate(parts[a], _KERNEL3),
                                         cv2.dilate(parts[b], _KERNEL3))
                if cv2.countNonZero(border) == 0:
                    continue
                step = np.percentile(gradient[border > 0], 75)
                if step / np.linalg.norm(centres[a] - centres[b]) < COLOUR_SPLIT_MIN_SHARPNESS:
                    sharp_ok = False
        if not sharp_ok:
            break
        best = parts
    return best


def waist_split(blob):
    """Shape fallback: split two touching round fruits joined by a waist.

    Returns a list of (x, y, radius) circles, or None when the blob looks like
    a single fruit.
    """
    dist = blob_distance(blob)
    radius = float(dist.max())
    if radius < 3:
        return None
    size = max(3, int(radius) | 1)
    local_max = cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    peaks = ((dist >= local_max - 1e-3) & (dist >= 0.5 * radius)).astype(np.uint8)
    n, labels = cv2.connectedComponents(peaks)
    centres = []
    for i in range(1, n):
        ys, xs = np.nonzero(labels == i)
        j = int(np.argmax(dist[ys, xs]))
        centres.append((int(xs[j]), int(ys[j]), float(dist[ys[j], xs[j]])))
    if len(centres) < 2:
        return None
    centres.sort(key=lambda c: -c[2])
    a, b = centres[0], centres[1]
    steps = int(np.hypot(b[0] - a[0], b[1] - a[1])) + 1
    xs = np.linspace(a[0], b[0], steps).round().astype(int)
    ys = np.linspace(a[1], b[1], steps).round().astype(int)
    depth = (min(a[2], b[2]) - dist[ys, xs].min()) / radius
    if depth < WAIST_SPLIT_MIN_DEPTH:
        return None
    return [a, b]


# ------------------------------------------------------------------ counting
def detect_strawberries(image):
    """Find ripe strawberries in a BGR image.

    Returns a dict with:
      ripe       list of (x, y, radius) circles, one per counted ripe berry
      semi_ripe  list of contours of red blobs rejected as semi-ripe
      blobs      list of per-blob readings (median hue, median V, fringe,
                 berries counted) for calibration on the real robot
    """
    h, w = image.shape[:2]
    min_area = max(20, MIN_FRUIT_AREA_FRACTION * h * w)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red, orange = colour_masks(hsv)
    filled, labels, stats, blob_ids = ripe_blobs(red, min_area)

    result = {"ripe": [], "semi_ripe": [], "blobs": []}
    for i in blob_ids:
        x, y, bw, bh, area = stats[i]
        pad = 4
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
        blob = np.where(labels[y0:y1, x0:x1] == i, 255, 0).astype(np.uint8)
        inner_radius = float(blob_distance(blob).max())

        # widen the window so a semi-ripe shoulder beside the blob is included
        r_pad = int(inner_radius)
        fy0, fy1 = max(0, y0 - r_pad), min(h, y1 + r_pad)
        fx0, fx1 = max(0, x0 - r_pad), min(w, x1 + r_pad)
        blob_wide = np.zeros((fy1 - fy0, fx1 - fx0), np.uint8)
        blob_wide[y0 - fy0:y1 - fy0, x0 - fx0:x1 - fx0] = blob

        hue, red_value = median_red_colour(hsv[y0:y1, x0:x1], blob, red[y0:y1, x0:x1])
        fringe = orange_fringe_fraction(blob_wide, filled[fy0:fy1, fx0:fx1],
                                        red[fy0:fy1, fx0:fx1], orange[fy0:fy1, fx0:fx1],
                                        hsv[fy0:fy1, fx0:fx1, 2],
                                        ORANGE_VAL_RELATIVE * red_value, inner_radius)
        reading = {"x": int(x + bw / 2), "y": int(y + bh / 2), "area": int(area),
                   "hue": hue, "value": red_value, "fringe": round(fringe, 3), "berries": 0}
        result["blobs"].append(reading)

        if fringe > SEMI_RIPE_FRINGE_FRACTION or hue > RIPE_MEDIAN_HUE_MAX:
            contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
                                           offset=(x0, y0))
            result["semi_ripe"].extend(contours)
            continue

        parts = colour_split(image[y0:y1, x0:x1], blob, red[y0:y1, x0:x1])
        if len(parts) > 1:
            circles = []
            for part in parts:
                contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                (cx, cy), r = cv2.minEnclosingCircle(max(contours, key=cv2.contourArea))
                circles.append((cx, cy, r))
        else:
            circles = waist_split(blob)
            if circles is None:
                contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                (cx, cy), r = cv2.minEnclosingCircle(max(contours, key=cv2.contourArea))
                circles = [(cx, cy, r)]

        reading["berries"] = len(circles)
        result["ripe"].extend((int(cx) + x0, int(cy) + y0, max(4, int(r)))
                              for cx, cy, r in circles)
    return result


def draw_detections(image, result):
    """Return a copy of the image with ripe circles and semi-ripe outlines."""
    debug_image = image.copy()
    cv2.drawContours(debug_image, result["semi_ripe"], -1, SEMI_RIPE_COLOUR, 1)
    for number, (cx, cy, r) in enumerate(result["ripe"], start=1):
        cv2.circle(debug_image, (cx, cy), r, RIPE_COLOUR, 2)
        cv2.putText(debug_image, str(number), (cx - 6, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return debug_image


def count_ripe_strawberries(image):
    """Count ripe strawberries in a BGR image (simulator interface).

    Returns (count, debug_image). Blue numbered circles mark counted ripe
    berries; yellow outlines mark red blobs rejected as semi-ripe.
    """
    result = detect_strawberries(image)
    return len(result["ripe"]), draw_detections(image, result)


def process_camera_frame(image):
    """Adapt the counter to the webcam harness display interface."""
    result = detect_strawberries(image)
    summary = (f"Estimated ripe strawberries: {len(result['ripe'])} "
               f"(semi-ripe rejected: {len(result['semi_ripe'])})")
    return draw_detections(image, result), summary
