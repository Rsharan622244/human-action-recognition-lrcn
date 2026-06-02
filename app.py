import streamlit as st
import yt_dlp
from predict import predict_video
import glob


st.set_page_config(page_title="Human Action Recognition")

st.title("Human Action Recognition (LRCN)")
st.subheader("Upload a video or provide a YouTube URL to predict the action being performed.")
st.caption("Supports actions: PullUps, TaiChi, Skijet, Billiards")

def download_youtube_video(url):

    ydl_opts = {
        "outtmpl": "youtube_video.%(ext)s"
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    files = glob.glob("youtube_video.*")
    return files[0]

uploaded_file = st.file_uploader(
    "Upload a video",
    type=["mp4", "avi", "mov", "mkv"]
)

if uploaded_file is not None:

    st.subheader("Uploaded Video")

    with open("temp_video.mp4", "wb") as f:
        f.write(uploaded_file.read())

    with st.spinner("Analyzing video..."):
        label, probs = predict_video("temp_video.mp4")

    st.success(f"Prediction: {label}")

    st.subheader("Confidence Scores")

    classes = ["PullUps", "TaiChi", "Skijet", "Billiards"]

    for cls, prob in zip(classes, probs):
        st.progress(float(prob))
        st.write(f"{cls}: {prob*100:.2f}%")
    st.video(uploaded_file)


youtube_url = st.text_input( "Paste a YouTube URL",placeholder="https://www.youtube.com/watch?v=example" )

if youtube_url:

    if st.button("Predict from YouTube"):

        with st.spinner("Downloading video..."):
            video_path = download_youtube_video(youtube_url)

        st.subheader("Downloaded Video")
        

        with st.spinner("Analyzing video..."):
            label, probs = predict_video(video_path)

        st.success(f"Prediction: {label}")

        classes = ["PullUps", "TaiChi", "Skijet", "Billiards"]

        for cls, prob in zip(classes, probs):
            st.write(f"{cls}: {prob * 100:.2f}%")
        st.video(video_path)