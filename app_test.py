# Fruit size app: press Run in VS Code, then open the printed address on your iPhone.
# Keep this file in the same folder as rectify.py, measure_fruit.py and measure_height.py.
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

import pandas as pd

import measure_fruit
import measure_height

RESULTS = Path(__file__).resolve().parent / "app_results_3d.csv"


@st.cache_data(show_spinner="Measuring, please wait (up to a minute)...")
def analyse(photo_bytes, kind, method):
    """method: 'two' (top + tilted), 'top' or 'tilted'. photo_bytes is a tuple of photos."""
    with tempfile.TemporaryDirectory() as folder:
        files = []
        for i, data in enumerate(photo_bytes):
            files.append(Path(folder, f"photo{i}.jpg"))
            files[-1].write_bytes(data)
        if method == "two":
            return measure_height.measure(files[0], files[1], kind)
        if method == "top":
            return measure_height.measure_top(files[0], kind)
        return measure_height.measure_tilted(files[0], kind)


@st.cache_data(show_spinner="Reading the photos...")
def straightness(photo_bytes):
    with tempfile.TemporaryDirectory() as folder:
        photo = Path(folder, "photo.jpg")
        photo.write_bytes(photo_bytes)
        return measure_height.straightness(photo)


def show(result, method, kind):
    a, b, c = st.columns(3)
    for box, label, key in ((a, "↕️ Length", "length"), (b, "↔️ Width", "width"),
                            (c, "⬆️ Height (approx.)", "height")):
        value = result[key]
        box.metric(label, "—" if value is None else f"{value:.1f} cm", border=True)
    if method == "top":
        st.caption("Photo from above: height cannot be seen. " +
                   ("For tomato, only the width is given. " if kind == "Tomato" else "") +
                   "Add a tilted photo to get all three.")
    elif method == "tilted":
        st.caption("One tilted photo: the fruit is assumed to be round, so height is taken "
                   "as equal to width.")
    if kind == "Chilli" and result["height"] is not None:
        st.caption("⚠️ Chilli height is only a rough estimate and has not been validated.")


def save(rows):
    table = pd.DataFrame(rows)
    if RESULTS.exists():
        table = pd.concat([pd.read_csv(RESULTS), table], ignore_index=True)
    try:
        table.to_csv(RESULTS, index=False)
        st.success("Saved. See the list below.")
    except PermissionError:
        st.error("Close app_results_3d.csv in Excel, then press Save again.")


st.set_page_config(page_title="Fruit size", page_icon="🍅")
st.title("🍅 Fruit size measurement 🌶️")
st.write("Measure a chilli or tomato from **one photo**. Two photos give a better result.")

# a new number gives an empty upload box and an empty sample name
round_no = st.session_state.setdefault("round", 0)

with st.expander("📖 How to take photos"):
    st.markdown("""
**Before you start**
- Remove the stalk.
- Lay the fruit on the checkerboard. Tomatoes lie on their side.
- Use **1x zoom**, good light, and keep the whole board in the photo.

| Your photo | What you get |
|---|---|
| From straight above | Chilli: length and width. Tomato: width |
| Tilted, from the long side of the fruit | Length, width and height |
| Both (same fruit, not moved) | Length, width and height, most reliable |

**From above:** hold the board upright, fruit pointing towards a short edge.

**Tilted:** the fruit should lie **sideways across the photo**. Tilt the phone about half way
between flat and straight above.
""")

st.subheader("Step 1: Choose the fruit")
kind = st.radio("Fruit", ["Chilli", "Tomato"], horizontal=True, label_visibility="collapsed",
                format_func=lambda k: ("🌶️ " if k == "Chilli" else "🍅 ") + k)
sample = st.text_input("Sample name (optional)", placeholder=f"e.g. {kind} A",
                       key=f"name{round_no}")

st.subheader("Step 2: Add one or more photos")
photos = st.file_uploader("📷 Photos from above or tilted", type=["jpg", "jpeg", "png"],
                          accept_multiple_files=True, key=f"photos{round_no}")

st.subheader("Step 3: Results")
if not photos:
    st.info("Add a photo to see the measurements.")

views = []                                  # (photo, 'top' or 'tilted')
for photo in photos:
    try:
        down = straightness(photo.getvalue())
    except (Exception, SystemExit) as error:
        st.error(f"**{photo.name}**: the checkerboard could not be read. Check that it is "
                 "visible, sharp and evenly lit, then take the photo again.")
        st.caption(f"Details: {error}")
        continue
    views.append((photo, "top" if down >= 0.94 else "tilted"))

# one top photo and one tilted photo of the same fruit are combined
jobs = [([photo], method) for photo, method in views]
if len(photos) == 2 and sorted(method for _, method in views) == ["tilted", "top"]:
    if not st.checkbox("These photos show two different fruits", key=f"two{round_no}"):
        ordered = sorted(views, key=lambda v: v[1] != "top")
        jobs = [([ordered[0][0], ordered[1][0]], "two")]

rows = []
for number, (files, method) in enumerate(jobs, 1):
    if len(jobs) > 1:
        st.markdown(f"#### Photo {number}: {files[0].name}")
    try:
        result = analyse(tuple(f.getvalue() for f in files), kind.lower(), method)
    except (Exception, SystemExit) as error:
        st.error("Sorry, this could not be measured. Check that the whole board and fruit "
                 "are visible and the photo is sharp, then try again.")
        st.caption(f"Details: {error}")
        continue
    show(result, method, kind)
    with st.expander("🔍 Check what was measured", expanded=len(jobs) == 1):
        st.write("The pink line should follow the edge of the fruit. "
                 "If it does not, take the photo again.")
        if method == "two":
            x, y = st.columns(2)
            x.image(result["top_picture"], caption="Top")
            y.image(result["side_picture"], caption="Tilted")
        else:
            st.image(result["picture"], width=350)
    name = sample if len(jobs) == 1 or not sample else f"{sample} {number}"
    rows.append({
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample": name,
        "fruit": kind,
        "length_cm": None if result["length"] is None else round(result["length"], 2),
        "width_cm": round(result["width"], 2),
        "height_cm": None if result["height"] is None else round(result["height"], 2),
        "camera_height_cm": round(result["camera"], 1),
        "method": {"two": "two photos", "top": "one photo, above",
                   "tilted": "one photo, tilted"}[method],
    })

if rows and st.button("💾 Save result", type="primary", width="stretch"):
    save(rows)

if st.button("🔄 Measure another fruit", width="stretch"):
    st.session_state["round"] += 1
    st.rerun()

if RESULTS.exists():
    st.divider()
    st.subheader("📋 Saved results")
    table = pd.read_csv(RESULTS).rename(columns={
        "time": "Time", "sample": "Sample", "fruit": "Fruit", "length_cm": "Length (cm)",
        "width_cm": "Width (cm)", "height_cm": "Height (cm)",
        "camera_height_cm": "Camera height (cm)", "method": "Photos used"})
    st.dataframe(table, hide_index=True)
    st.download_button("⬇️ Download results", RESULTS.read_bytes(), "app_results_3d.csv",
                       "text/csv")
st.caption(f"Measuring code version: {getattr(measure_fruit, 'VERSION', 'OLD - replace measure_fruit.py')}")
