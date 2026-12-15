# This script runs Task C on the real Trilobot. It uses the camera to look at a strawberry picture held or displayed
# in front of the robot, detects the ripe (red) strawberries, excludes unripe (green) and semi-ripe (yellow/orange
# shouldered) fruit, and counts the ripe ones, including berries that overlap.
#
# The detection logic lives in student_control.py (the same file the simulator and webcam harness use), so copy
# BOTH files into the same folder on the Pi:
#     strawberry_counter_trilobot.py
#     student_control.py
#
# Output while running:
# - Terminal: the ripe count, printed whenever the stable count changes.
# - Underlighting: one red LED per ripe strawberry (all six red for 6 or more); all green when no ripe fruit is seen.
# - Button A: saves the annotated camera image (blue numbered circles = counted ripe berries, yellow outlines =
#   semi-ripe berries rejected) to the captures/ folder, for the report.
#
# The count shown is the median of the last few frames, so a single noisy frame (hand shake, glare) does not
# change it.
#
# Usage on the Pi:
#     python3 strawberry_counter_trilobot.py                # live camera
#     python3 strawberry_counter_trilobot.py --show         # also show the annotated video (desktop/VNC only)
#     python3 strawberry_counter_trilobot.py --verbose      # print each blob's colour readings for calibration
#     python3 strawberry_counter_trilobot.py --image test.jpg   # count a saved photo instead of the camera

import argparse
import os
import time
from collections import deque

import cv2
import numpy

from trilobot import *
from student_control import detect_strawberries, draw_detections

# RGB Colors for the underlighting
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLACK = (0, 0, 0)

# Underlights in order around the robot, so the lit LEDs form a bar
LED_ORDER = (LIGHT_FRONT_LEFT, LIGHT_MIDDLE_LEFT, LIGHT_REAR_LEFT,
             LIGHT_REAR_RIGHT, LIGHT_MIDDLE_RIGHT, LIGHT_FRONT_RIGHT)

# 640x480 keeps enough detail to separate overlapping berries (320x240 roughly doubles the overlap error)
FRAME_SIZE = (640, 480)
CAPTURE_FOLDER = "captures"

# create the robot object
tbot = Trilobot()


def show_count_on_leds(ripe_count):
    """Lights one red LED per ripe strawberry (max 6); all green when there are none."""
    if ripe_count == 0:
        tbot.fill_underlighting(GREEN)
        return
    for index, light in enumerate(LED_ORDER):
        colour = RED if index < ripe_count else BLACK
        tbot.set_underlight(light, colour, show=False)
    tbot.show_underlighting()


def report(result, ripe_count, verbose):
    """Prints the stable count, plus per-blob colour readings when verbose."""
    print(f"RIPE STRAWBERRIES: {ripe_count}   (this frame: {len(result['ripe'])} ripe, "
          f"{len(result['semi_ripe'])} semi-ripe rejected)")
    if verbose:
        for blob in result["blobs"]:
            print(f"    blob at ({blob['x']:3d},{blob['y']:3d}) area {blob['area']:5d}  "
                  f"median hue {blob['hue']:5.1f}  median V {blob['value']:5.1f}  "
                  f"orange fringe {blob['fringe']:.3f}  -> ripe berries counted: {blob['berries']}")


def save_snapshot(image, result, ripe_count):
    """Saves the annotated image with the count written on it."""
    os.makedirs(CAPTURE_FOLDER, exist_ok=True)
    annotated = draw_detections(image, result)
    cv2.putText(annotated, f"Ripe strawberries: {ripe_count}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    filename = os.path.join(CAPTURE_FOLDER, f"strawberries_{stamp}.png")
    cv2.imwrite(filename, annotated)
    print("SAVED", filename)
    return annotated


def count_still_image(path, verbose):
    """Counts the ripe strawberries in a saved photo (no camera needed)."""
    image = cv2.imread(path)
    if image is None:
        raise SystemExit(f"Could not read image: {path}")
    result = detect_strawberries(image)
    ripe_count = len(result["ripe"])
    report(result, ripe_count, verbose)
    show_count_on_leds(ripe_count)
    save_snapshot(image, result, ripe_count)
    time.sleep(5)  # leave the LEDs on long enough to see them


def run_camera(smoothing_frames, show, verbose):
    """Live loop: capture, count, smooth, report, light the LEDs."""
    from picamera2 import Picamera2

    # "RGB888" gives pixels in BGR byte order, which is what OpenCV expects
    camera = Picamera2()
    camera.configure(camera.create_preview_configuration(main={"size": FRAME_SIZE, "format": "RGB888"}))
    camera.start()
    time.sleep(2)  # let auto-exposure and white balance settle before counting

    recent_counts = deque(maxlen=smoothing_frames)
    stable_count = None
    button_was_pressed = False
    tbot.set_button_led(BUTTON_A, True)  # button A LED on = ready, press to save a snapshot
    print("COUNTING RIPE STRAWBERRIES - press button A to save a snapshot, Ctrl+C to stop")

    try:
        while True:
            image = camera.capture_array()
            result = detect_strawberries(image)
            recent_counts.append(len(result["ripe"]))
            new_count = int(numpy.median(recent_counts))

            if new_count != stable_count:
                stable_count = new_count
                report(result, stable_count, verbose)
                show_count_on_leds(stable_count)

            button_pressed = tbot.read_button(BUTTON_A)
            if button_pressed and not button_was_pressed:
                save_snapshot(image, result, stable_count)
            button_was_pressed = button_pressed

            if show:
                annotated = draw_detections(image, result)
                cv2.putText(annotated, f"Ripe strawberries: {stable_count}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.imshow("Trilobot - ripe strawberry counter", annotated)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        # Release the camera and GPIO pins so the next run can claim them
        print("FINAL RIPE STRAWBERRY COUNT:", stable_count)
        camera.stop()
        if show:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Count ripe strawberries with the Trilobot camera")
    parser.add_argument("--image", help="count a saved photo instead of using the camera")
    parser.add_argument("--frames", type=int, default=5, help="frames in the median-smoothed count (default 5)")
    parser.add_argument("--show", action="store_true", help="show the annotated video (needs a desktop)")
    parser.add_argument("--verbose", action="store_true", help="print per-blob colour readings")
    args = parser.parse_args()

    try:
        if args.image:
            count_still_image(args.image, args.verbose)
        else:
            run_camera(max(1, args.frames), args.show, args.verbose)
    finally:
        tbot.clear_underlighting()
        tbot.set_button_led(BUTTON_A, False)
        tbot.disable_motors()


if __name__ == "__main__":
    main()
