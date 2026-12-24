"""Browse sorted photos and see which ones go to a person. Run with: streamlit run app.py"""
import json

import numpy as np
import streamlit as st

from catalog import CLASSES, ROOT, load_model, load_split, predict

st.set_page_config(page_title="Product photo sorter")


@st.cache_data(show_spinner="Sorting 10,000 photos")
def sorted_photos():
    images, labels = load_split("t10k")
    return images, labels, predict(load_model(), images)


images, labels, p = sorted_photos()
saved = json.loads((ROOT / "results" / "scores.json").read_text())
st.title("Sort product photos")
st.write("The model sorts photos it is sure about. The rest wait for a person.")
cut = st.slider("How sure must the model be?", 0.30, 0.99, round(saved["confidence_cutoff"], 2), 0.01)
sure = p.max(1) >= cut
guess = p.argmax(1)
left, right = st.columns(2)
left.metric("Sorted automatically", f"{sure.mean():.1%}")
right.metric("Of those, correct", f"{(guess[sure] == labels[sure]).mean():.1%}")
view = st.radio("Show", ["Waiting for a person", "Sorted automatically", "Sorted automatically but wrong"], horizontal=True)
pick = {"Waiting for a person": ~sure, "Sorted automatically": sure,
        "Sorted automatically but wrong": sure & (guess != labels)}[view]
if not pick.any():
    st.info("No photos here at this setting.")
columns = st.columns(6)
for i, photo in enumerate(np.flatnonzero(pick)[:24]):
    columns[i % 6].image(255 - images[photo], width=90,
                         caption=f"{CLASSES[guess[photo]]}, {p[photo].max():.0%}. Really: {CLASSES[labels[photo]]}")
