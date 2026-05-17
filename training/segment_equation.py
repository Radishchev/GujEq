import cv2
import numpy as np

# =========================================================
# CONFIG
# =========================================================

MIN_CONTOUR_AREA = 50

PADDING = 10

# =========================================================
# LOAD IMAGE
# =========================================================

def load_image(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(
            f"Could not load image: {image_path}"
        )

    return image

# =========================================================
# PREPROCESS
# =========================================================

def preprocess_image(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # -----------------------------------------------------
    # BLUR
    # -----------------------------------------------------

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # -----------------------------------------------------
    # THRESHOLD
    # WHITE SYMBOLS ON BLACK
    # -----------------------------------------------------

    _, thresh = cv2.threshold(
        blurred,
        127,
        255,
        cv2.THRESH_BINARY_INV
    )

    return thresh

# =========================================================
# FIND CONTOURS
# =========================================================

def find_symbol_contours(thresh):

    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    symbol_boxes = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < MIN_CONTOUR_AREA:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        symbol_boxes.append((x, y, w, h))

    # -----------------------------------------------------
    # SORT LEFT TO RIGHT
    # -----------------------------------------------------

    symbol_boxes = sorted(
        symbol_boxes,
        key=lambda box: box[0]
    )

    return symbol_boxes

# =========================================================
# EXTRACT SYMBOLS
# =========================================================

def extract_symbols(image, boxes):

    symbols = []

    for i, (x, y, w, h) in enumerate(boxes):

        # -------------------------------------------------
        # PADDING
        # -------------------------------------------------

        x1 = max(x - PADDING, 0)
        y1 = max(y - PADDING, 0)

        x2 = min(x + w + PADDING, image.shape[1])
        y2 = min(y + h + PADDING, image.shape[0])

        cropped = image[y1:y2, x1:x2]

        symbols.append(cropped)

    return symbols

# =========================================================
# DRAW BOXES
# =========================================================

def draw_boxes(image, boxes):

    output = image.copy()

    for (x, y, w, h) in boxes:

        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    return output

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    print("\nEnter equation image path:")

    image_path = input("> ").strip()

    # -----------------------------------------------------
    # LOAD
    # -----------------------------------------------------

    image = load_image(image_path)

    # -----------------------------------------------------
    # PREPROCESS
    # -----------------------------------------------------

    thresh = preprocess_image(image)

    # -----------------------------------------------------
    # FIND CONTOURS
    # -----------------------------------------------------

    boxes = find_symbol_contours(thresh)

    print(f"\nDetected symbols: {len(boxes)}")

    # -----------------------------------------------------
    # DRAW
    # -----------------------------------------------------

    boxed_image = draw_boxes(image, boxes)

    # -----------------------------------------------------
    # EXTRACT
    # -----------------------------------------------------

    symbols = extract_symbols(thresh, boxes)

    # -----------------------------------------------------
    # SHOW CROPPED SYMBOLS
    # -----------------------------------------------------

    for i, symbol in enumerate(symbols):

        cv2.imshow(f"Symbol_{i}", symbol)

    # -----------------------------------------------------
    # SHOW FINAL
    # -----------------------------------------------------

    cv2.imshow("Threshold", thresh)

    cv2.imshow("Segmented Equation", boxed_image)

    cv2.waitKey(0)

    cv2.destroyAllWindows()
