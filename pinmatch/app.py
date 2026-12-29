"""PinMatch demo.

    streamlit run pinmatch/app.py
"""

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pinmatch import retrieval as rt  # noqa: E402
from pinmatch.config import CACHE_DIR  # noqa: E402
from pinmatch.embed import COVERS, cover_names, encode_images, load_clip  # noqa: E402

# The dataset doesn't separate these, so the weights are a design choice, not learned.
WEIGHTS = {"view": 1.0, "like": 3.0, "save": 5.0}
PER_ROW, SHOWN = 4, 12

st.set_page_config(page_title="PinMatch AI", layout="wide")


@st.cache_resource
def load():
    vectors = np.load(CACHE_DIR / "clip.npy")
    item_ids = np.load(CACHE_DIR / "item_ids.npy")
    usable = np.flatnonzero(np.abs(vectors).sum(axis=1) > 0)
    archive = zipfile.ZipFile(COVERS)
    return vectors, item_ids, usable, rt.build_index(vectors[usable]), archive, cover_names(archive)


vectors, item_ids, usable, index, archive, names = load()
clip = st.cache_resource(load_clip)


@st.cache_data(max_entries=500)
def cover(item):
    image = Image.open(io.BytesIO(archive.read(names[int(item_ids[item])]))).convert("RGB")
    image.thumbnail((400, 400))
    return image


def search(queries, k, hide):
    """Nearest items, taking turns between queries so every interest gets a share."""
    queries = np.atleast_2d(queries).astype(np.float32)
    found = usable[index.search(queries, min(k + len(hide), len(usable)))[1]]
    chosen = []
    for item in found.T.ravel().tolist():  # everyone's 1st choice, then everyone's 2nd...
        if item not in hide and item not in chosen:
            chosen.append(item)
    return chosen[:k]


def react(item, action):
    st.session_state.history[item] = action


def show_feed(items, key):
    for start in range(0, len(items), PER_ROW):
        for column, item in zip(st.columns(PER_ROW), items[start : start + PER_ROW]):
            with column:
                st.image(cover(item), width="stretch")
                like, save = st.columns(2)
                like.button("Like", key=f"{key}-like-{item}", on_click=react, args=(item, "like"), width="stretch")
                save.button("Save", key=f"{key}-save-{item}", on_click=react, args=(item, "save"), width="stretch")


state = st.session_state
if "history" not in state:
    state.history, state.seed = {}, 0

st.title("PinMatch AI")
st.write("Like or save a few images and the feed moves towards your taste.")
feed_tab, upload_tab = st.tabs(["Your feed", "Search by image"])

with st.sidebar:
    st.subheader(f"Your history ({len(state.history)})")
    interests = st.slider("Interests to keep separate", 1, 5, 3)
    if st.button("Start over"):
        state.history, state.seed = {}, state.seed + 1
        st.rerun()
    for item, action in reversed(list(state.history.items())):
        st.image(cover(item), caption=action, width=110)

with feed_tab:
    if state.history:
        items = list(state.history)
        weights = np.array([WEIGHTS[a] for a in state.history.values()], dtype=np.float32)
        tastes = rt.interest_vectors(vectors[items], weights / weights.sum(), interests)
        show_feed(search(tastes, SHOWN, set(items)), "feed")
    else:
        picks = np.random.default_rng(state.seed).choice(usable, SHOWN, replace=False)
        show_feed([int(i) for i in picks], "feed")

with upload_tab:
    upload = st.file_uploader("Upload an image to find similar ones", type=["jpg", "jpeg", "png", "webp"])
    if upload:
        image = Image.open(upload).convert("RGB")
        st.image(image, width=200)
        show_feed(search(encode_images(*clip(), [image])[0], SHOWN, set()), "upload")
