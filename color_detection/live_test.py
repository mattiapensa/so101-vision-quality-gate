"""Live test of the color detector with a real USB camera (no robot, no simulation).

Usage (from the SII folder, environment active):
    python color_detection/live_test.py              # camera 1 (USB), 1920x1080
    python color_detection/live_test.py --camera 0   # try another camera index
    python color_detection/live_test.py --list       # list cameras that open

Keys (click on the video window first):
    r      freeze the image and draw the search zone with the mouse, then ENTER
           (draw it around the object with some margin; ESC = cancel)
    click  print the HSV values of that pixel in the terminal
    s      save the current frame (clean, no drawings) in color_detection/tests/live/
    q      quit

The search zone drawn here is used only by this script: config.json is NOT modified.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from color_detector import load_config, detect, isolate_cube  # noqa: E402

SAVE_DIR = os.path.join(HERE, "tests", "live")
WIN = "live_test  (r = zone, click = HSV, s = save, q = quit)"


def open_camera(index, width, height):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # DirectShow: the usual backend on Windows
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def list_cameras():
    for i in range(5):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        print(f"camera {i}: " + (f"OK {frame.shape[1]}x{frame.shape[0]}" if ok else "not available"))
        cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=1, help="camera index (0 is often the laptop webcam)")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--list", action="store_true", help="list available cameras and exit")
    args = ap.parse_args()
    if args.list:
        list_cameras()
        return

    cfg = load_config(os.path.join(HERE, "config.json"))
    cap = open_camera(args.camera, args.width, args.height)
    if cap is None:
        print(f"Camera {args.camera} cannot be opened. Try --list.")
        return

    state = {"frame": None}

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and state["frame"] is not None:
            # with WINDOW_NORMAL OpenCV already gives image coordinates
            h, w = state["frame"].shape[:2]
            sx, sy = min(max(x, 0), w - 1), min(max(y, 0), h - 1)
            b, g, r = state["frame"][sy, sx]
            hh, ss, vv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0]
            print(f"pixel ({sx},{sy})  RGB=({r},{g},{b})  HSV: H={hh} S={ss} V={vv}")

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WIN, on_mouse)
    cv2.resizeWindow(WIN, 1280, 720)

    zone = None  # roi as fractions [x0, y0, x1, y1]
    print("Press r to draw the search zone.")
    while True:
        ok, bgr = cap.read()
        if not ok:
            print("No frame from the camera.")
            break
        state["frame"] = bgr
        h, w = bgr.shape[:2]
        vis = bgr.copy()

        if zone is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)   # the detector wants RGB
            res = detect(rgb, "live", cfg)
            x0, y0, x1, y1 = zone
            cv2.rectangle(vis, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (0, 255, 255), 2)
            mask = isolate_cube(rgb, "live", cfg)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, (255, 0, 255), 2)
            ratios = " ".join(f"{k}={v:.2f}" for k, v in res["ratios"].items())
            text = f"{res['status']}  color={res['color']}  cube_px={res['cube_pixels']}  {ratios}"
            cv2.putText(vis, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6)
            cv2.putText(vis, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        else:
            cv2.putText(vis, "press r to draw the search zone", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

        cv2.imshow(WIN, vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            x, y, rw, rh = cv2.selectROI(WIN, bgr, showCrosshair=False)
            if rw > 0 and rh > 0:
                zone = [x / w, y / h, (x + rw) / w, (y + rh) / h]
                # temporary zone for this script only; a drawn zone is close to the
                # object, so the size check is relaxed (object may fill most of it)
                cfg["zones"]["live"] = {"roi": zone, "open_kernel_rel": 0.02, "max_cube_frac": 0.9}
                print("zone =", [round(v, 3) for v in zone])
        if key == ord("s"):
            os.makedirs(SAVE_DIR, exist_ok=True)
            path = os.path.join(SAVE_DIR, time.strftime("live_%Y%m%d_%H%M%S.png"))
            cv2.imwrite(path, bgr)
            print("saved", path)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
