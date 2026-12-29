# Fruit size app: press Run in VS Code, then open the printed address on your iPhone.
# Keep this file in the same folder as rectify.py and measure_chilli.py.
import csv
import os
import socket
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

try:
    import streamlit as st
except ImportError:
    print("Installing Streamlit (first time only, please wait)...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "streamlit"])
    import streamlit as st

from streamlit import runtime


def pc_address():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))  # sends nothing; only finds this PC's Wi-Fi address
        return s.getsockname()[0]
    finally:
        s.close()


if not runtime.exists():  # started with the Run button
    from streamlit.web import cli

    print("\n" + "=" * 50)
    print("On your iPhone (same Wi-Fi), open Safari and type:")
    print(f"    http://{pc_address()}:8501")
    print("To stop the app, click here and press Ctrl+C")
    print("=" * 50 + "\n", flush=True)
    sys.argv = ["streamlit", "run", __file__, "--server.address", "0.0.0.0",
                "--server.port", "8501", "--server.headless", "true",
                "--browser.gatherUsageStats", "false"]
    sys.exit(cli.main())

import cv2
import pandas as pd

import measure_chilli
import rectify

RESULTS = Path(__file__).resolve().parent / "app_results.csv"


@st.cache_data(show_spinner="Measuring, please wait...")
def analyse(photo_bytes, kind):
    """Return (length_cm or None, width_cm, outline picture) before height correction."""
    start = os.getcwd()
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)  # rectify.py saves its picture in the current folder
        try:
            Path("photo.jpg").write_bytes(photo_bytes)
            rectify.main("photo.jpg")
            img = cv2.imread("photo_rectified.png")
        finally:
            os.chdir(start)
    mask, contour = measure_chilli.segment(img, 25, find_cap=kind == "Chilli")
    if kind == "Chilli":
        length, width = measure_chilli.measure(mask, contour, "chilli")
        length = float(length) / rectify.PX_PER_CM
    else:  # stem end faces the camera, so tomato length cannot be seen
        length, width = None, max(cv2.minAreaRect(contour)[1])
    cv2.drawContours(img, [contour], -1, (255, 0, 255), 3)
    return length, float(width) / rectify.PX_PER_CM, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


st.title("Fruit size measurement")
kind = st.radio("Fruit", ["Chilli", "Tomato"], horizontal=True)
sample = st.text_input("Sample name", placeholder="e.g. Chilli A")
fruit = st.number_input("Fruit height above the board (cm)", 0.1, 20.0, value=None)
camera = st.number_input("Camera height above the board (cm)", 10.0, 100.0, value=None)
photo = st.file_uploader("Take or choose a photo", type=["jpg", "jpeg", "png"])

if not photo:
    st.info("Hold the phone straight above the board, with the whole fruit on it.")
elif fruit is None or camera is None:
    st.warning("Type the fruit height and camera height above.")
else:
    try:
        length, width, picture = analyse(photo.getvalue(), kind)
    except (Exception, SystemExit) as error:
        st.error(f"Could not measure this photo: {error}")
        st.stop()
    factor = (camera - fruit / 2) / camera  # height correction
    if length is not None:
        length *= factor
        st.metric("Length", f"{length:.2f} cm")
    st.metric("Maximum width", f"{width * factor:.2f} cm")
    st.image(picture, caption="Check that the pink line follows the fruit edge")

    if st.button("Save result"):
        row = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "sample": sample,
            "fruit": kind,
            "length_cm": "" if length is None else round(length, 2),
            "width_cm": round(width * factor, 2),
            "fruit_height_cm": fruit,
            "camera_height_cm": camera,
        }
        new = not RESULTS.exists()
        try:
            with open(RESULTS, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=row)
                if new:
                    writer.writeheader()
                writer.writerow(row)
            st.success("Saved")
        except PermissionError:
            st.error("Close app_results.csv in Excel, then press Save again.")

if RESULTS.exists():
    st.subheader("Saved results")
    st.dataframe(pd.read_csv(RESULTS), hide_index=True)
    st.download_button("Download results", RESULTS.read_bytes(), "app_results.csv", "text/csv")