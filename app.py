"""Your app.    Run: streamlit run app.py"""
import hmac
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import api
from model import CLASSES, load_model, predict

MODEL_FILE = Path("model.pt")
TEST_FOLDER = Path("data/test")
EXPERIMENTS = Path("experiments.csv")
SURE_ENOUGH = 0.60          # below this probability, the app says "not sure"
# Sorting rules used in most French towns: change them for your city.
BINS = {
    "cardboard": ("Yellow bin", "Flatten the box first."),
    "glass": ("Glass container", "Bottles and jars only, without the lid. No drinking glasses."),
    "metal": ("Yellow bin", "Empty the can. No need to wash it."),
    "paper": ("Yellow bin", "Keep it dry. Dirty tissues go in general waste."),
    "plastic": ("Yellow bin", "Empty the packaging and leave the cap on."),
}

st.set_page_config(page_title="Smart Bin")


@st.cache_resource(show_spinner="Loading the model")
def get_model(changed_at):          # reloaded only when model.pt changes
    return load_model(MODEL_FILE)


def try_page(model):
    # TO_DO 6: which bin to use, a "not sure" answer, the second guess.
    st.header("Which bin?")
    st.caption("Take one object at a time, close up, on a plain background.")
    source = st.radio("Photo", ["Upload", "Camera"], horizontal=True)
    if source == "Upload":
        file = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"])
    else:
        file = st.camera_input("Take a photo")
    if file is None:
        return
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")        # phone photos: put them upright
    probabilities = predict(model, [image])[0].tolist()
    ranking = sorted(range(len(CLASSES)), key=lambda i: probabilities[i], reverse=True)
    best, second = ranking[0], ranking[1]
    bin_name, advice = BINS[CLASSES[best]]
    left, right = st.columns(2)
    left.image(image)
    with right:
        st.metric(f"{probabilities[best]:.0%} sure", CLASSES[best].capitalize())
        if probabilities[best] >= SURE_ENOUGH:
            st.success(f"**{bin_name}.** {advice}")
        else:
            st.warning(f"Not sure: {CLASSES[best]} or {CLASSES[second]}? Try again closer, or with more light.")
        st.bar_chart(pd.Series(probabilities, index=CLASSES), horizontal=True)


def about_page():
    st.header("How we built it")
    st.write("**Team:**Omar Belhaj, Master's students at Dauphine.")
    st.write("**Our model:** EfficientNet-B0, pretrained on ImageNet, with a new last layer for our 5 classes. "
             "It gave our best leaderboard score: 70.4%.")
    st.write("**Our steps on the leaderboard:** MobileNet, last layer only: 62.8%. MobileNet, whole network: 69.2%. "
             "ResNet-18: 67.8%. EfficientNet-B0: 70.4%.")
    st.write("**Our ideas:** random flips, rotations, crops and colours, so the model cannot learn the photos by heart. "
             "Small learning rate for the old layers, and a rate that decreases slowly to make the end of the training more stable.")
    st.write("**What surprised us:** ResNet-18 reached 73% on our validation images but only 67.8% on the leaderboard. "
             "With 100 validation images, one lucky epoch can mislead us.")
    st.write("**In the app:** it says which bin to use, and answers 'not sure' when the model is below 60%.")
    if EXPERIMENTS.exists():
        st.subheader("What we tried")
        st.dataframe(pd.read_csv(EXPERIMENTS), hide_index=True)
        st.caption("Measured on 100 validation images: 2 or 3 points of difference may be luck.")

# ------------------------------------------------------------------ submission page: complete, nothing to change
def predict_test_set(model):
    files = sorted(TEST_FOLDER.glob("*.jpg"))
    names, bar = [], st.progress(0.0, "Looking at the test images")
    for i in range(0, len(files), 32):
        images = [Image.open(f).convert("RGB") for f in files[i:i + 32]]
        names += [CLASSES[k] for k in predict(model, images).argmax(dim=1).tolist()]
        bar.progress(len(names) / len(files), f"{len(names)} of {len(files)} images")
    bar.empty()
    return pd.DataFrame({"id": [f.stem for f in files], "prediction": names})


def show_error(e):
    st.error("\n\n".join([str(e), *[f"- {d}" for d in e.details]]))


def submit_page(model, version):
    st.header("Send our predictions")
    pin = api.get_secret("APP_PIN")
    if not pin:
        st.warning("Choose an APP_PIN in your .env file (or in the Secrets box online): it keeps visitors off this page.")
        return
    if not st.session_state.get("unlocked"):
        with st.form("pin"):
            typed = st.text_input("Team PIN", type="password")
            if st.form_submit_button("Enter"):
                if hmac.compare_digest(typed.encode(), pin.encode()):
                    st.session_state.unlocked = True
                    st.rerun()
                time.sleep(1)
                st.error("Wrong PIN.")
        return

    if st.button("Check our token"):
        try:
            team = api.check_team()
            st.success(f"Hello {team['team']}. Submissions are {'open' if team['phase'] == 'open' else 'closed'}, "
                       f"{team['attempts_left']} attempts left.")
        except api.ApiError as e:
            show_error(e)

    if model is None:
        return
    if st.button("1. Predict the test images"):
        st.session_state.table, st.session_state.table_version = predict_test_set(model), version
    table = st.session_state.get("table")
    if table is None:
        return
    if st.session_state.table_version != version:
        st.warning("Your model has changed: predict the test images again.")
        return
    csv_text = table.to_csv(index=False)
    st.write("Images per class:", table["prediction"].value_counts().reindex(CLASSES, fill_value=0).to_frame("images").T)
    st.download_button("Download the CSV", csv_text, "submission.csv", "text/csv")

    already_sent = st.session_state.get("sent") == csv_text
    if st.button("2. Send to the leaderboard (uses 1 attempt)", type="primary", disabled=already_sent):
        try:
            with st.spinner("Sending"):
                st.session_state.result = api.submit(csv_text)
            st.session_state.sent = csv_text
            st.rerun()
        except api.ApiError as e:
            show_error(e)
    if already_sent:
        r = st.session_state.result
        st.success(r["message"])
        for column, name, value in zip(st.columns(4), ["Score", "Best score", "Rank", "Attempts left"],
                                       [f"{r['score']:.1%}", f"{r['best_score']:.1%}", r["rank"], r["attempts_left"]]):
            column.metric(name, value)


# ------------------------------------------------------------------ the app
st.title("Smart Bin")
model, version = None, None
if MODEL_FILE.exists():
    version = MODEL_FILE.stat().st_mtime
    model = get_model(version)
else:
    st.info("No model yet. Complete the TO_DOs, then run: python train.py")

try_tab, about_tab, submit_tab = st.tabs(["Try it", "About", "Submit"])
with try_tab:
    if model is not None:
        try_page(model)
with about_tab:
    about_page()
with submit_tab:
    submit_page(model, version)
